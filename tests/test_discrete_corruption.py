"""The chosen mask law and the noise clock agree in sampling and FlowTTD."""

from collections import Counter
from itertools import combinations

import pytest
import torch

from agenticdd import discrete_policy
from agenticdd.core import field
from test_discrete_golden import ARCH, NFT, Toy, single_thread, written


class FiveSites(Toy):
    categorical_sizes = (2,) * 5

    def prior(self, seed):
        # The selected set can be read directly from the corrupted state.
        return [[1] * 5]


class Clock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, time, state):
        self.calls.append((time.clone(), state.clone()))
        return torch.zeros((*state.shape, 2), device=state.device)


def draw(model, radius, seeds, zero=True, block=7, task=None):
    task = task or FiveSites()
    return discrete_policy.sample_many(task, model, (0,) * len(task.categorical_sizes),
                                       radius, seeds, 4, zero, "cpu", block, corruption="exact-count")


@pytest.mark.parametrize("radius,count", [(0.001, 1), (0.299, 1), (0.3, 2), (0.5, 3), (0.7, 4), (1, 5)])
def test_exact_count_for_each_occurrence_and_rebatching(radius, count):
    seeds = [*range(512), 10, 0]
    rows = draw(None, radius, seeds)
    assert all(sum(raw[0]) == count for raw in rows)
    assert rows == draw(None, radius, seeds, block=31)
    assert rows[-2:] == [rows[10], rows[0]]


def test_each_subset_is_sampled_uniformly_without_replacement():
    rows = draw(None, 0.4, range(10000), block=200)
    subsets = Counter(tuple(i for i, x in enumerate(raw[0]) if x) for raw in rows)
    assert set(subsets) == set(combinations(range(5), 2))
    assert all(abs(n - 1000) < 150 for n in subsets.values())


def test_selected_sites_may_redraw_the_parent_including_a_singleton():
    class Mixed(Toy):
        categorical_sizes = (1, 2, 3)

        def prior(self, seed):
            return [[0, 0, 2]]

    rows = draw(None, 0.1, range(128), task=Mixed())
    assert {tuple(row[0]) for row in rows} == {(0, 0, 0), (0, 0, 2)}


def test_sampler_uses_counts_and_effective_clocks():
    # 0.7 * 5 is a half-integer. Rounding after a float32 conversion loses this tie.
    model = Clock()
    radii = [1e-50, 0.3, 0.5, 0.7, 1]
    for count, radius in enumerate(radii, 1):
        model.calls.clear()
        draw(model, radius, range(64), zero=False, block=64)
        assert (model.calls[0][1].sum(-1) == count).all()
        assert len(model.calls) == 4
        for (clock, _), remaining in zip(model.calls, range(4, 0, -1)):
            torch.testing.assert_close(clock, torch.full((64,), count / 5 * remaining / 4))


def test_update_uses_the_same_counts_and_clocks_with_fresh_draws(monkeypatch):
    model = Clock()
    radii = [1e-50, 0.3, 0.5, 0.7, 1]
    expected = torch.arange(1, 6)
    rows = [dict(parent=(0,) * 5, raw=[[0] * 5], radius=r, label=0.5, corruption="exact-count")
            for r in radii] * 32
    states = []
    for fraction, seed in [(1.0, 9), (1.0, 10), (0.25, 9)]:
        monkeypatch.setattr(discrete_policy, "sample_time", lambda n, *a, **k: torch.full((n,), fraction))
        model.calls.clear()
        loss = discrete_policy.update_loss(FiveSites(), model, model, model, rows, NFT, seed, "cpu")
        assert torch.isfinite(loss)
        assert len(model.calls) == 3
        for clock, state in model.calls:
            torch.testing.assert_close(clock, expected.repeat(32) / 5 * fraction)
            if fraction == 1:
                assert torch.equal(state.sum(-1), expected.repeat(32))
        states.append(state)
    assert not torch.equal(states[0], states[1])
    assert (states[2] <= states[0]).all() and (states[2] < states[0]).any()


@pytest.mark.parametrize("radius", [0.0, 1.00000001])
def test_exact_count_checks_the_requested_radius_before_rounding(radius):
    model = Clock()
    rows = [dict(parent=(0,) * 5, raw=[[0] * 5], radius=radius, label=0.5, corruption="exact-count")]
    with pytest.raises(ValueError, match="radius"):
        discrete_policy.update_loss(FiveSites(), model, model, model, rows, NFT, 11, "cpu")


def test_update_refuses_unrecognized_or_inconsistent_launch_laws():
    model = Clock()
    rows = [dict(parent=(0,) * 5, raw=[[0] * 5], radius=0.1, label=0.5)]
    for law in ("unknown", "exact-count", None):
        with pytest.raises(ValueError, match="corruption"):
            discrete_policy.update_loss(FiveSites(), model, model, model,
                                        [*rows, dict(rows[0], corruption=law)], NFT, 11, "cpu")


@pytest.mark.parametrize("skip", [False, True])
def test_explicit_bernoulli_is_the_original_sampler_and_loss(skip):
    arch = dict(ARCH)
    if skip:
        arch["endpoint_skip"] = "source-posterior-v1"
    model = field.make_field(arch, "cpu", seed=1).eval()
    args = (Toy(), model, (1, 0, 2), 0.25, list(range(33)), 5, False, "cpu", 8)
    assert discrete_policy.sample_many(*args, corruption="bernoulli") == discrete_policy.sample_many(*args)
    rows = [dict(raw=[[1, 0, 0]], parent=(1, 2, 0), radius=r, label=0.75) for r in (0.1, 0.4, 1)]
    old, base = written(0.5), written(1.0)

    def loss():
        return discrete_policy.update_loss(Toy(), model, old, base, rows, NFT, 11, "cpu")

    original = loss()
    for row in rows:
        row["corruption"] = "bernoulli"
    assert torch.equal(loss(), original)
    for row in rows:
        row["corruption"] = "exact-count"
    exact = loss()
    exact.backward()
    assert torch.isfinite(exact) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("n,r,count", [(45, 0.7, 32), (50, 0.29, 15)])
def test_decimal_ties_and_neighbors_use_the_same_two_clocks(n, r, count, monkeypatch):
    import math
    class Sites(FiveSites):
        categorical_sizes = (2,) * n

        def prior(self, seed):
            return [[1] * n]

    monkeypatch.setattr(discrete_policy, "sample_time", lambda n, *a, **k: torch.ones(n))
    for radius, expected in [(r, count), (math.nextafter(r, 0), count-1), (math.nextafter(r, 1), count)]:
        model = Clock()
        draw(model, radius, [12, 14], False, 2, Sites())
        rows = [dict(parent=(0,) * n, raw=[[0]*n], radius=radius, label=.5, corruption="exact-count")] * 2
        discrete_policy.update_loss(Sites(), model, model, model, rows, NFT, 11, "cpu")
        for clock, state in [model.calls[0], *model.calls[4:]]:
            assert state.sum(-1).tolist() == [expected] * 2
            torch.testing.assert_close(clock, torch.full((2,), expected / n))
