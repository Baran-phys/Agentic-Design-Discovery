"""Consume complete shuffled passes through the elite set, with fresh flow paths."""

import torch
from torch.nn import functional as F

from agenticdd.flow.path import conditional_path, sample_time
from agenticdd import discrete_policy
from agenticdd.core.field import targets
from agenticdd.policy import _matching


class Passes:
    def __init__(self, count, rng):
        self.count, self.rng = count, rng
        self.indices = torch.empty(0, dtype=torch.long)

    def take(self, n):
        parts = []
        while n:
            if not len(self.indices):
                self.indices = torch.randperm(self.count, generator=self.rng)
            take = min(n, len(self.indices))
            parts.append(self.indices[:take])
            self.indices = self.indices[take:]
            n -= take
        return torch.cat(parts)


def fit_loss(task, model, selected, rng, device):
    n = len(selected)
    seeds = torch.randint(0, 2**63 - 1, (n,), generator=rng).tolist()
    discrete = discrete_policy.get_path() if discrete_policy.alphabet_sizes(task) else None
    noise = (discrete.draw_source(task, seeds, device) if discrete is not None
             else targets(task, (task.prior(s) for s in seeds), device))
    t = sample_time(n, "cpu", generator=rng).to(device)
    if discrete is not None:
        mixed = discrete.interpolate(selected, noise, t, rng)
        return F.cross_entropy(model(t, mixed).transpose(1, 2), selected)
    if task.symmetry == "set":
        selected = _matching(noise, selected)
    path = conditional_path(selected, noise, t)
    return (model(t, path.x_t) - path.velocity).square().mean()


class Checkpoints:
    """Hold only loss minima while the optimiser completes its required passes."""

    def __init__(self):
        self.loss = float("inf")
        self.minima = []

    def record(self, loss, se, step, pack):
        if loss > self.loss:
            return
        if loss < self.loss:
            self.minima.clear()
            self.loss = loss
        self.minima.append(
            (dict(updates=step, validation_loss=loss, validation_se=se), pack())
        )

    def publish(self, root):
        from agenticdd.core.field import store

        return [
            {**record, "checkpoint": store(root, blob)} for record, blob in self.minima
        ]
