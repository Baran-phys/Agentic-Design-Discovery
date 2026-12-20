"""One replaceable categorical path governs all six numerical entry points."""

import pytest
import torch

from agenticdd import discrete_policy
from agenticdd.core import field
from agenticdd.marvin import numeric_fit
from agenticdd.sampling.fit import HeldOutPaths
from test_discrete_campaign_golden import OBJECTS
from test_discrete_golden import ARCH, NFT, Toy, single_thread, written


class AlternatePath:
    def __init__(self):
        self.calls = []

    def draw_source(self, task, seeds, device):
        self.calls.append("source")
        return torch.zeros((len(seeds), len(task.categorical_sizes)), dtype=torch.long, device=device)

    def corrupt(self, centers, source, radii, rng, **kwargs):
        self.calls.append("corrupt")
        return source

    def interpolate(self, clean, start, time, rng):
        self.calls.append("interpolate")
        return start

    def jump(self, state, probability, remaining, sizes, streams):
        self.calls.append("jump")
        return (state + 1) % sizes


@pytest.mark.parametrize("entry", ["legacy", "campaign", "held", "validation", "update", "sample"])
@torch.no_grad()
def test_one_path_substitution_changes_every_entry_point(monkeypatch, entry):
    task, model = Toy(), written(0.0)
    data = torch.tensor(OBJECTS)

    def run():
        rng = torch.Generator().manual_seed(21)
        if entry == "legacy":
            return float(discrete_policy.fit_loss(task, model, data, 5, rng))
        if entry == "campaign":
            return float(numeric_fit.fit_loss(task, model, data, rng, "cpu"))
        if entry == "held":
            rows = [dict(object=obj, root=i // 2) for i, obj in enumerate(OBJECTS)]
            return HeldOutPaths(task, rows, 777, "cpu").evaluate(model)[0]
        if entry == "validation":
            optimizer = field.Policy._optimizer(model, 1e-3, "supervised")
            checkpoint = field.pack(ARCH, model, model, optimizer)
            return field.Policy("cpu").validation_loss(task, checkpoint, OBJECTS, 19)
        if entry == "update":
            rows = [dict(raw=[obj], parent=OBJECTS[1], radius=0.5, label=i / 6)
                    for i, obj in enumerate(OBJECTS)]
            return float(discrete_policy.update_loss(task, model, written(0.5), written(1.0), rows, NFT, 5, "cpu"))
        return discrete_policy.sample_many(task, model, OBJECTS[1], 0.5, [20, 21], 3, False, "cpu", 2)

    original = run()
    alternative = AlternatePath()
    monkeypatch.setattr(discrete_policy, "get_path", lambda: alternative, raising=False)
    assert run() != original
    expected = ["source"]
    if entry in ("update", "sample"):
        expected.append("corrupt")
    expected.extend(["jump"] * 3 if entry == "sample" else ["interpolate"])
    assert alternative.calls == expected


def test_default_path_is_shared_and_preserves_interpolation_draws():
    factory = getattr(discrete_policy, "get_path", None)
    assert callable(factory)
    path = factory()
    assert path is factory()
    assert path.name == "uniform-mixture-v1"
    clean = torch.tensor(OBJECTS)
    times = torch.linspace(0, 1, len(clean))
    source = path.draw_source(Toy(), range(len(clean)), "cpu")
    assert source.tolist() == [Toy().prior(i)[0] for i in range(len(clean))]
    expected = torch.Generator().manual_seed(98)
    mask = torch.rand(clean.shape, generator=expected) < times[:, None]
    actual = torch.Generator().manual_seed(98)
    assert torch.equal(path.interpolate(clean, source, times, actual), torch.where(mask, source, clean))
    assert torch.equal(actual.get_state(), expected.get_state())
