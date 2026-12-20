"""Supervised protocol 4 trajectories, using the shipped CFM losses and NFT kernels."""

import base64
import collections
import copy
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from torch import nn

from agenticdd import discrete_policy
from agenticdd.policy import FlowPolicy, _batch, _field, _fit_architecture, _matching
from agenticdd.flow.path import conditional_path, sample_time


def store(root, blob):
    data = base64.b64decode(blob, validate=True)
    name = hashlib.sha256(data).hexdigest()
    directory = Path(root) / "checkpoints"
    directory.mkdir(exist_ok=True, parents=True)
    if not (directory / name).exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, directory / name)
    return name


def load(root, key):
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(c not in "0123456789abcdef" for c in key)
    ):
        raise ValueError("Invalid protocol 4 checkpoint identity")
    data = (Path(root) / "checkpoints" / key).read_bytes()
    if hashlib.sha256(data).hexdigest() != key:
        raise ValueError("Protocol 4 checkpoint digest mismatch")
    return base64.b64encode(data).decode("ascii")


class SequenceField(nn.Module):
    """Fixed coordinate positions with self-attention over ordered sites."""

    def __init__(self, arch):
        super().__init__()
        self.sizes = arch.get("categorical_sizes")
        self.endpoint_skip = arch.get("endpoint_skip")
        count = len(self.sizes) if self.sizes else arch["shape"][1]
        channels = max(self.sizes) if self.sizes else arch["shape"][0]
        width = arch["width"]
        self.input = nn.Linear(channels + 1, width)
        self.position = None
        if arch.get("positional_encoding", True):
            self.position = nn.Parameter(torch.empty(count, width))
            nn.init.normal_(self.position, std=width**-0.5)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                arch["sequence_heads"],
                4 * width,
                dropout=0,
                batch_first=True,
                activation="gelu",
            )
            for _ in range(arch["depth"])
        )
        self.output = nn.Linear(width, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if self.sizes:
            self.register_buffer(
                "allowed",
                torch.arange(channels)[None] < torch.tensor(self.sizes)[:, None],
            )

    def forward(self, t, x):
        if self.sizes:
            data = nn.functional.one_hot(x, max(self.sizes)).float()
        else:
            data = x.transpose(1, 2)
        clock = t[:, None, None].expand(len(x), data.shape[1], 1)
        features = self.input(torch.cat((data, clock), dim=2))
        if self.position is not None:
            features = features + self.position
        for layer in self.blocks:
            features = layer(features)
        out = self.output(features)
        if self.endpoint_skip == "source-posterior-v1":
            # Only the shown symbol has the extra likelihood of surviving the corruption.
            noise_time = t.float().clamp(1e-12, 1)[:, None]
            mass = noise_time / self.allowed.sum(dim=1)
            correction = (1 - noise_time + mass).log() - mass.log()
            out = out + data * correction[:, :, None]
        return (
            out.masked_fill(~self.allowed, -torch.inf)
            if self.sizes
            else out.transpose(1, 2)
        )


def validate_endpoint_skip(settings, *, task=None):
    """Check fit settings with the task, or the stored architecture during loading."""
    if settings["endpoint_skip"] != "source-posterior-v1":
        raise ValueError('endpoint_skip must be "source-posterior-v1" when supplied')
    if settings.get("backend") != "transformer":
        raise ValueError("endpoint_skip requires the transformer backend")
    if task is None:
        if not settings.get("sequence_heads"):
            raise ValueError("endpoint_skip requires a stored sequence transformer")
        sizes = settings.get("categorical_sizes")
    else:
        sizes = discrete_policy.alphabet_sizes(task)
    if not sizes:
        raise ValueError("endpoint_skip requires a categorical task")
    if task is not None and getattr(task, "categorical_source", None) != "independent-uniform":
        raise ValueError('endpoint_skip requires categorical_source = "independent-uniform"')


def make_field(arch, device, seed=0):
    if "endpoint_skip" in arch:
        validate_endpoint_skip(arch)
    if arch.get("sequence_heads"):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return SequenceField(arch).to(device)
    return _field(arch, device, seed)


class Policy(FlowPolicy):
    def _read(self, task, checkpoint):
        model, payload = super()._read(task, checkpoint)
        if "endpoint_skip" in payload["architecture"]:
            validate_endpoint_skip(payload["architecture"], task=task)
        return model, payload

    def _load_checkpoint(self, checkpoint):
        payload = torch.load(
            io.BytesIO(base64.b64decode(checkpoint, validate=True)),
            map_location="cpu",
            weights_only=True,
        )
        arch = payload["architecture"]
        model = make_field(arch, self.device)
        model.load_state_dict(payload.pop("weights"), strict=True)
        model.eval().requires_grad_(False)
        return model, payload


def architecture(task, settings):
    recipe = {k: settings[k] for k in ("updates", "batch_size", "width", "depth", "lr")}
    if task.symmetry == "set":
        recipe["heads"] = settings["heads"]
    # This constructor checks architecture, and doesn't use the training horizon.
    if settings.get("backend") == "transformer":
        recipe["updates"] = 1
    arch = _fit_architecture(task, recipe)
    if settings.get("backend") == "transformer":
        arch.update(
            backend="transformer",
            sequence_heads=settings["heads"],
            positional_encoding=task.symmetry != "set",
        )
    if settings["model"] == "sequence_attention":
        arch["sequence_heads"] = settings["heads"]
    if "endpoint_skip" in settings:
        validate_endpoint_skip(settings, task=task)
        arch["endpoint_skip"] = settings["endpoint_skip"]
    return arch


def pack(arch, model, ema, optimizer):
    # The active policy uses averaged weights. Warm-start training restores the
    # matching unaveraged trajectory, Adam moments and averaged weights.
    output = io.BytesIO()
    torch.save(
        dict(
            version=discrete_policy.VERSION
            if "categorical_sizes" in arch
            else FlowPolicy.version,
            architecture=arch,
            weights=ema.state_dict(),
            training_weights=model.state_dict(),
            optimizer=optimizer.state_dict(),
            phase="supervised",
        ),
        output,
    )
    return base64.b64encode(output.getvalue()).decode("ascii")


def targets(task, raw, device):
    if discrete_policy.alphabet_sizes(task):
        return discrete_policy.tokens(task, raw, device)
    return _batch(raw, task, device, torch.float32)


def loss(task, model, data, batch, rng, device):
    if discrete_policy.alphabet_sizes(task):
        return discrete_policy.fit_loss(task, model, data, batch, rng)
    indices = torch.randint(len(data), (batch,), generator=rng).to(device)
    selected = data[indices]
    seeds = torch.randint(0, 2**63 - 1, (batch,), generator=rng).tolist()
    prior = _batch((task.prior(s) for s in seeds), task, device, torch.float32)
    if task.symmetry == "set":
        selected = _matching(prior, selected)
    ts = sample_time(batch, "cpu", generator=rng).to(device)
    path = conditional_path(selected, prior, ts)
    return (model(ts, path.x_t) - path.velocity).square().mean()


def train(state, task, settings, rows, held, previous, remaining, seed):
    if "endpoint_skip" in settings and state["contract"].get("discovery_protocol") != 6:
        raise ValueError("endpoint_skip requires protocol 6")
    device = torch.device(state["device"])
    arch = architecture(task, settings)
    policy = Policy(device)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    field = make_field(arch, device, seed)
    ema = copy.deepcopy(field).eval().requires_grad_(False)
    payload = None
    if previous:
        old, payload = policy._read(task, load(state["root"], previous))
        if arch != payload["architecture"]:
            raise ValueError("A changed architecture requires an initial fit")
        field.load_state_dict(payload.get("training_weights", old.state_dict()))
        ema.load_state_dict(old.state_dict())
    optimizer = policy._optimizer(field, settings["lr"], "supervised", payload)
    data = targets(task, (task.encode(r["object"]) for r in rows), device)
    minimum = settings["updates"]
    block = min(settings["block_updates"], minimum)
    patience = settings.get("patience")
    records = []
    best = None
    best_loss = anchor = math.inf
    best_step = stale = completed = 0
    warmup = max(1, math.ceil(minimum * 0.05))
    rates = collections.deque(maxlen=1)
    first_rate = None
    validation_seed = state["seed"] + 17003
    start = time.monotonic()
    timed = None
    if state["contract"].get("discovery_protocol") == 5:
        from agenticdd.sampling.fit import TimedSelection, synchronized_now

        timed = TimedSelection(
            state, task, settings, held, device, refit=previous is not None
        )
    v6 = state["contract"].get("discovery_protocol") == 6
    if v6:
        from agenticdd.marvin.numeric_fit import Checkpoints, Passes, fit_loss
        from agenticdd.sampling.fit import HeldOutPaths

        batches = Passes(len(data), rng)
        paths = HeldOutPaths(task, held, validation_seed, device)
        retained = Checkpoints()
        total_loss = block_count = 0
    while remaining() > 0:
        completed += 1
        fraction = min(1.0, (completed - warmup) / max(1, minimum - warmup))
        scale = (
            completed / warmup
            if completed <= warmup
            else 0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2
        )
        lr = settings["lr"] * scale
        first_rate = lr if first_rate is None else first_rate
        rates.append(lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if timed is not None:
            step_start = synchronized_now(device)
        if v6:
            selected = data[batches.take(settings["batch_size"]).to(device)]
            objective = fit_loss(task, field, selected, rng, device)
            total_loss += float(objective.detach())
            block_count += 1
        else:
            objective = loss(task, field, data, settings["batch_size"], rng, device)
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite supervised loss")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            # Short bias-corrected warm start, then a 100-step moving average.
            decay = min(0.99, (completed - 1) / (completed + 1))
            for averaged, current in zip(ema.parameters(), field.parameters()):
                averaged.lerp_(current, 1 - decay)
        if timed is not None:
            timed.active += synchronized_now(device) - step_start
        if completed % block and completed != minimum:
            continue
        if timed is not None:
            if timed.validate(completed, lr, arch, field, ema, optimizer):
                break
            continue
        if v6:
            score, se = paths.evaluate(ema)
            records.append(
                dict(
                    step=completed,
                    loss=score,
                    train_loss=total_loss / block_count,
                    se=se,
                    lr=lr,
                )
            )
            total_loss = block_count = 0
            retained.record(
                score, se, completed, lambda: pack(arch, field, ema, optimizer)
            )
            if completed >= minimum:
                break
            continue
        blob = pack(arch, field, ema, optimizer)
        score = policy.validation_loss(
            task, blob, [r["object"] for r in held], validation_seed
        )
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite held-out loss")
        records.append(dict(step=completed, loss=score, lr=lr))
        if completed < minimum:
            continue
        if score < best_loss:
            best_loss, best_step = score, completed
            best = store(state["root"], blob)
        if score < anchor * (1 - settings["relative_tolerance"]):
            anchor, stale = score, 0
        else:
            stale += 1
        if stale >= patience:
            break
    plateau = patience is not None and stale >= patience and best is not None
    result = dict(
        complete=plateau,
        plateau=plateau,
        reason="heldout_plateau" if plateau else "fit_budget",
        checkpoint=best,
        updates=completed,
        examples_processed=completed * settings["batch_size"],
        selected_update=best_step,
        validation=records,
        best_loss=best_loss if best else None,
        parameters=sum(p.numel() for p in field.parameters()),
        architecture=arch,
        learning_rates=[first_rate, *rates],
        seconds=time.monotonic() - start,
        probe=state["results"].get("learnability"),
    )
    if v6:
        complete = completed >= minimum and bool(retained.minima)
        candidates = retained.publish(state["root"]) if complete else []
        best = candidates[0]["checkpoint"] if candidates else None
        result.update(
            complete=complete,
            reason="passes_complete" if complete else "fit_budget",
            start_checkpoint=previous,
            training_objective="categorical_endpoint_cross_entropy"
            if "categorical_sizes" in arch
            else "conditional_velocity_mean_squared_error",
            best_loss=retained.loss if retained.minima else None,
            selected_update=candidates[0]["updates"] if complete else 0,
            checkpoint=best if complete else None,
            loss_checkpoint=best if complete else None,
            completed_passes=(completed * settings["batch_size"]) // len(rows),
            selection_candidates=candidates if complete else [],
            optimizer_device=str(device),
            validation_roots=len(set(paths.roots)),
            cuda_updates=completed if device.type == "cuda" else 0,
        )
    if timed is not None:
        result.update(timed.receipt())
        trained_device = next(field.parameters()).device
        result.update(
            optimizer_device=str(trained_device),
            cuda_updates=completed if trained_device.type == "cuda" else 0,
            training_tensor_shape=list(data.shape),
            active_seconds_per_update=timed.active / completed if completed else None,
        )
        if trained_device.type == "cuda":
            properties = torch.cuda.get_device_properties(trained_device)
            result.update(gpu_name=properties.name, gpu_uuid=str(properties.uuid))
    return result
