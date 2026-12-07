"""Finite categorical mixture flow and posterior-space NFT for discovery.

Noise time is zero at data and one at the independently sampled prior. At
noise time t the reverse jump rate toward a different symbol k is p(k|x,t)/t,
where p predicts the clean endpoint. An Euler step of size h replaces a
symbol with a draw from p with probability h/t. See Gat et al. (2024),
https://arxiv.org/abs/2407.15595. NFT below is a separate categorical method.
"""

import hashlib
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from agenticdd.flow.path import sample_time


VERSION = "categorical-mixture-nft-v1"


def alphabet_sizes(task):
    sizes = getattr(task, "categorical_sizes", None)
    if sizes is None:
        return None
    if not isinstance(sizes, (tuple, list)) or not sizes or any(type(k) is not int or k < 1 for k in sizes):
        raise ValueError("A categorical codec must declare a positive alphabet size for every site")
    if not all(callable(getattr(task, name, None)) for name in ("categorical_tokens", "categorical_raw")):
        raise ValueError("A categorical codec needs categorical_tokens(raw) and categorical_raw(tokens)")
    if task.symmetry == "set" and len(set(sizes)) != 1:
        raise ValueError("Exchangeable categorical sites must have the same alphabet")
    return list(sizes)


def tokens(task, raw_rows, device):
    sizes = task.categorical_sizes
    rows = []
    for raw in raw_rows:
        row = list(task.categorical_tokens(raw))
        if (len(row) != len(sizes) or
            any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v < k for v, k in zip(row, sizes))):
            raise ValueError("Invalid categorical token or token count for declared alphabets")
        rows.append(row)
    if not rows:
        raise ValueError("Categorical fitting and updates require at least one observation")
    return torch.tensor(rows, dtype=torch.long, device=device)


class CategoricalField(nn.Module):
    """Predict endpoint logits with explicit support at every site."""

    def __init__(self, arch):
        super().__init__()
        sizes = torch.tensor(arch["categorical_sizes"], dtype=torch.long)
        self.max_size = int(sizes.max())
        mask = torch.arange(self.max_size)[None] < sizes[:, None]
        self.register_buffer("allowed", mask, persistent=False)
        self.exchangeable = arch["symmetry"] == "set"
        if self.exchangeable:
            from agenticdd.models.set_transformer import FlowSetTransformer

            self.network = FlowSetTransformer(self.max_size, dim_hidden=arch["width"], num_heads=arch["heads"],
                                              num_isab=arch["depth"], cond_dim_in=0, layer_dropout=0.0,
                                              attn_dropout=0.0, ff_dropout=0.0)
        else:
            width = arch["width"]
            packed = int(sizes.sum())
            layers = [nn.Linear(packed + 1, width), nn.SiLU()]
            for _ in range(arch["depth"] - 1):
                layers.extend((nn.Linear(width, width), nn.SiLU()))
            output = nn.Linear(width, packed)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
            self.network = nn.Sequential(*layers, output)

    def forward(self, time, state):
        encoded = F.one_hot(state, self.max_size).float()
        if self.exchangeable:
            return self.network(time, encoded.transpose(1, 2)).transpose(1, 2)
        packed = self.network(torch.cat((encoded[:, self.allowed], time[:, None]), dim=1))
        logits = torch.full_like(encoded, -torch.inf)
        logits[:, self.allowed] = packed
        return logits


def mix_tokens(clean, noise, time, rng):
    choice = torch.rand(clean.shape, generator=rng, device="cpu").to(clean.device)
    return torch.where(choice < time[:, None], noise, clean)


def fit_loss(task, field, targets, batch, rng):
    device = targets.device
    indices = torch.randint(len(targets), (batch,), generator=rng)
    clean = targets[indices.to(device)]
    seeds = torch.randint(0, 2**63 - 1, (batch,), generator=rng).tolist()
    noise = tokens(task, (task.prior(s) for s in seeds), device)
    time = sample_time(batch, "cpu", generator=rng).to(device)
    logits = field(time, mix_tokens(clean, noise, time, rng))
    return F.cross_entropy(logits.transpose(1, 2), clean)


def _draw_rng(seed):
    # The adapter's prior is free to use the same RNG library. Keep posterior
    # jumps and partial corruption independent of its draw for this occurrence.
    domain = f"agenticdd/categorical-draw/v1/{seed}".encode("ascii")
    stream = int.from_bytes(hashlib.sha256(domain).digest()[:8], "big")
    return torch.Generator(device="cpu").manual_seed(stream)


def sample_many(task, field, parent, radius, seeds, steps, zero, device, block_size):
    results = []
    sizes = torch.tensor(task.categorical_sizes, device=device)
    sites = len(sizes)
    center = tokens(task, [task.encode(parent)], device) if parent is not None else None
    for start in range(0, len(seeds), block_size):
        batch_seeds = seeds[start:start + block_size]
        streams = [_draw_rng(seed) for seed in batch_seeds]

        def uniform(shape):
            return torch.stack([torch.rand(shape, dtype=torch.float64, generator=rng) for rng in streams]).to(device)

        state = tokens(task, (task.prior(seed) for seed in batch_seeds), device)
        if center is not None:
            state = torch.where(uniform((sites,)) < radius, state, center)
        if not zero:
            count = len(streams)
            # Fixed matrix dimensions keep the network evaluation independent
            # of how the public CLI batches or resumes a stream of seeds.
            for remaining in range(steps, 0, -1):
                padded = torch.cat((state, state[-1:].expand(block_size - count, -1)))
                time = torch.full((block_size,), radius * (remaining / steps), device=device)
                probability = field(time, padded)[:count].softmax(-1)
                if not torch.isfinite(probability).all():
                    raise FloatingPointError("Nonfinite categorical endpoint probabilities")
                random = uniform((2, sites))
                cdf = probability.double().cumsum(-1)
                proposal = (random[:, 0, :, None] >= cdf).sum(-1).minimum(sizes - 1)
                state = torch.where(random[:, 1] < 1.0 / remaining, proposal, state)
        results.extend(task.categorical_raw(row) for row in state.cpu().tolist())
    return results


def posterior_nft_loss(current, old, reference, observed, labels, sizes, settings):
    """Reflected endpoint Brier loss with a posterior-space reference penalty.

    Each site has equal weight and each legal component has weight 1/K_i
    inside its site. Branch normalizers are separate, detached mean absolute
    errors per occurrence. Padded coordinates have zero weight throughout.
    """
    if not torch.isfinite(labels).all() or not ((labels >= 0) & (labels <= 1)).all():
        raise ValueError("Categorical NFT requires finite sibling labels in [0,1]")
    beta = settings["nft_beta"]
    sizes = torch.as_tensor(sizes, device=current.device)
    allowed = torch.arange(current.shape[-1], device=current.device) < sizes[:, None]
    weights = allowed.double() / sizes[:, None]
    target = F.one_hot(observed, current.shape[-1])
    old, reference = old.detach(), reference.detach()
    displacement = beta * (current - old)

    def site_average(values):
        return (values * weights).sum(-1).mean(-1)

    def branch(endpoint):
        error = endpoint - target
        scale = site_average(error.detach().double().abs()).clamp_min(1e-5)
        return site_average(error.square()) / scale

    labels = labels.detach().double()
    positive = branch(old + displacement)
    reflected = branch(old - displacement)
    policy = (labels * positive + (1 - labels) * reflected).mean() / beta
    penalty = site_average((current - reference).square()).mean()
    return policy + settings["nft_reference_coefficient"] * penalty


def update_loss(task, model, old, base, rows, settings, seed, device):
    observed = tokens(task, (row["raw"] for row in rows), device)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    fresh = torch.randint(0, 2**63 - 1, (len(rows),), generator=rng).tolist()
    noise = tokens(task, (task.prior(k) for k in fresh), device)
    radii = torch.tensor([r["radius"] for r in rows], dtype=torch.float32, device=device)
    if not ((radii > 0) & (radii <= 1)).all() or any(
        r["parent"] is None and r["radius"] != 1.0 for r in rows
    ):
        raise ValueError("Partial categorical NFT corruption requires an archive parent and valid radius")
    centers = noise.clone()
    parent_indices = [i for i, row in enumerate(rows) if row["parent"] is not None]
    if parent_indices:
        centers[parent_indices] = tokens(task, (task.encode(rows[i]["parent"]) for i in parent_indices), device)
    starts = mix_tokens(centers, noise, radii, rng)
    time = sample_time(len(rows), "cpu", generator=rng).to(device)
    state = mix_tokens(observed, starts, time, rng)
    clock = time * radii
    with torch.no_grad():
        collection = old(clock, state).softmax(-1)
        reference = base(clock, state).softmax(-1)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.float64, device=device)
    return posterior_nft_loss(model(clock, state).softmax(-1), collection, reference,
                              observed, labels, task.categorical_sizes, settings)
