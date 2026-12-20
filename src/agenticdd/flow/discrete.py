"""Categorical source, launch, interpolation and reverse jumps."""

import math
from fractions import Fraction
from numbers import Integral

import torch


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


def corruption_options(settings):
    """Keep the implicit Bernoulli law out of existing launch receipts."""
    if "corruption" not in settings:
        return {}
    law = settings["corruption"]
    if law not in ("bernoulli", "exact-count"):
        raise ValueError("corruption must be 'bernoulli' or 'exact-count'")
    return {"corruption": law}


def exact_count(sites, radius):
    # Round the requested radius before any conversion to the network dtype.
    if type(radius) not in (int, float) or not 0 < radius <= 1:
        raise ValueError("Exact-count corruption requires a radius in (0,1]")
    return max(1, math.floor(Fraction(str(radius)) * sites + Fraction(1, 2)))


def effective_recipe(settings, sites=None, *, measured_count=None):
    """Canonical identity for comparison only. Receipts retain requested radii."""
    result = dict(settings)
    if result.get("corruption") == "bernoulli":
        result.pop("corruption")
    if result.get("corruption") == "exact-count":
        if result.get("radius") is not None:
            radius = result.pop("radius")
            result["corruption_count"] = measured_count if measured_count is not None else exact_count(sites, radius)
        if "radius_grid" in result:
            result["corruption_counts"] = [exact_count(sites, r) for r in result.pop("radius_grid")]
    return result


def corruption_details(task, settings, radius):
    details = corruption_options(settings)
    if details:
        details.update(radius=radius, effective_radius=radius)
        if details["corruption"] == "exact-count":
            sites = len(task.categorical_sizes)
            count = exact_count(sites, radius)
            details.update(corruption_count=count, effective_radius=count / sites)
    return details


def _uniform(streams, shape, device):
    # Sampling owns a double-precision stream per occurrence. Training uses
    # a single batched generator, in the default precision.
    return torch.stack([torch.rand(shape, dtype=torch.float64, generator=rng) for rng in streams]).to(device)


class DiscretePath:
    name = "uniform-mixture-v1"

    def draw_source(self, task, seeds, device):
        return tokens(task, (task.prior(s) for s in seeds), device)

    def corrupt(self, centers, source, radii, rng, *, counts=None):
        if counts is not None:
            # Select sites, including those whose fresh source symbol coincides
            # with the parent. There is one permutation per occurrence.
            streams = [rng] * len(source) if isinstance(rng, torch.Generator) else rng
            mask = torch.zeros(source.shape, dtype=torch.bool, device="cpu")
            for row, count, stream in zip(mask, counts, streams, strict=True):
                row[torch.randperm(len(row), generator=stream, device="cpu")[:count]] = True
            return torch.where(mask.to(source.device), source, centers)
        if isinstance(rng, torch.Generator):
            return self.interpolate(centers, source, radii, rng)
        choice = _uniform(rng, (source.shape[1],), source.device)
        return torch.where(choice < radii, source, centers)

    def interpolate(self, clean, start, time, rng):
        choice = torch.rand(clean.shape, generator=rng, device="cpu").to(clean.device)
        return torch.where(choice < time[:, None], start, clean)

    def jump(self, state, probability, remaining, sizes, streams):
        random = _uniform(streams, (2, len(sizes)), state.device)
        cdf = probability.double().cumsum(-1)
        proposal = (random[:, 0, :, None] >= cdf).sum(-1).minimum(sizes - 1)
        return torch.where(random[:, 1] < 1.0 / remaining, proposal, state)


_DEFAULT = DiscretePath()


def get_path():
    return _DEFAULT
