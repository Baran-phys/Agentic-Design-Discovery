"""Finite two-site oracle for the categorical sampler and posterior-space NFT."""

import itertools

import numpy as np
import pytest
import torch

from agenticdd import learning
from agenticdd.policy import FlowPolicy

STATES = list(itertools.product(range(2), range(3)))
FIT = dict(updates=4, batch_size=24, width=16, depth=2, lr=0.01)
NFT = dict(lr=0.025, nft_beta=1.0, nft_reference_coefficient=0.05)


class TwoSite:
    shape = (1, 2)
    symmetry = "ordered"
    version = "two-site-toy-v1"
    categorical_sizes = (2, 3)

    def prior(self, seed):
        import random

        return self.encode(random.Random(seed).choice(STATES))

    def encode(self, obj):
        return [list(obj)]

    def categorical_tokens(self, raw):
        return raw[0]

    def categorical_raw(self, tokens):
        return [list(tokens)]


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_discrete_mixture_path_replaces_whole_tokens_at_the_requested_noise_time():
    from agenticdd.discrete_policy import mix_tokens

    clean = torch.tensor([[1, 2]]).expand(4096, -1)
    prior = torch.zeros_like(clean)
    rng = torch.Generator().manual_seed(920)
    for t in (0.0, 0.3, 1.0):
        sampled = mix_tokens(clean, prior, torch.full((len(clean),), t), rng)
        assert sampled.dtype == torch.long
        for site in range(2):
            assert (sampled[:, site] == 0).float().mean().item() == pytest.approx(t, abs=0.025)
        assert (sampled == 0).all(-1).float().mean().item() == pytest.approx(t**2, abs=0.025)


def test_categorical_sampling_fits_endpoints_and_replays_batched_and_partial_draws():
    task = TwoSite()
    policy = FlowPolicy()
    settings = dict(FIT, updates=100)
    checkpoint = policy.fit(task, [(1, 2)] * 8, settings, 31)
    field, payload = policy._read(task, checkpoint)
    assert payload["version"] == "categorical-mixture-nft-v1"
    assert payload["architecture"]["categorical_sizes"] == [2, 3]
    assert FlowPolicy.for_task(task).version == payload["version"]
    assert field(torch.ones(1), torch.tensor([[0, 0]])).shape == (1, 2, 3)
    seeds = list(range(65))
    draws = policy.sample_many(task, checkpoint, None, 1.0, seeds, "categorical", 4, {})
    assert sum(raw == [[1, 2]] for raw in draws) >= 60
    assert policy.sample_many(task, checkpoint, None, 1.0, seeds, "categorical", 4, {}, zero=True) == [
        task.prior(seed) for seed in seeds
    ]
    half = policy.sample_many(task, checkpoint, (1, 2), 0.5, seeds, "categorical", 3, {}, zero=True)
    assert any(raw != [[1, 2]] for raw in half) and any(raw == [[1, 2]] for raw in half)
    replay = FlowPolicy()
    assert draws[:19] == [replay.sample(task, checkpoint, None, 1.0, s, "categorical", 4, {}) for s in seeds[:19]]
    assert policy.fit(task, STATES, FIT, 4, checkpoint) == replay.fit(task, STATES, FIT, 4, checkpoint)
    with pytest.raises(ValueError, match="categorical"):
        replay.sample(task, checkpoint, None, 1.0, 3, "midpoint", 4, {})
    other = TwoSite()
    other.categorical_sizes = (3, 2)
    with pytest.raises(ValueError, match="representation|alphabet|codec"):
        replay.sample(other, checkpoint, None, 1.0, 3, "categorical", 4, {})
    broken = TwoSite()
    broken.categorical_tokens = lambda raw: [0, 3]
    with pytest.raises(ValueError, match="token|alphabet"):
        replay.fit(broken, STATES, FIT, 4)


def test_categorical_nft_detaches_collecting_policy_and_has_no_padding_gradient():
    from agenticdd.discrete_policy import posterior_nft_loss

    def gradient(padding):
        # Same legal probabilities and categories under two physical storage layouts.
        current = torch.tensor([[[0.6, 0.4] + [0.0] * (1 + padding),
                                 [0.2, 0.3, 0.5] + [0.0] * padding]], requires_grad=True)
        old = current.detach().clone().requires_grad_()
        reference = old.detach().clone().requires_grad_()
        loss = posterior_nft_loss(current, old, reference, torch.tensor([[1, 2]]),
                                  torch.tensor([1.0]), (2, 3), NFT)
        loss.backward()
        assert old.grad is None and reference.grad is None
        assert current.grad[0, 0, 1] < 0 and current.grad[0, 1, 2] < 0
        assert current.grad[0, 0, 2:].count_nonzero() == 0 and current.grad[0, 1, 3:].count_nonzero() == 0
        return loss.detach(), current.grad[:, :, :3]

    thin, wide = gradient(0), gradient(4)
    torch.testing.assert_close(thin[0], wide[0])
    torch.testing.assert_close(thin[1], wide[1])


def score_probabilities(policy, task, checkpoint):
    """Enumerate all six prior states and all legal destinations after one Euler step."""
    field, _ = policy._read(task, checkpoint)
    probs = field(torch.ones(len(STATES)), torch.tensor(STATES)).softmax(-1).double()
    histogram = [0.] * 4
    for a, b in STATES:
        histogram[a + b] += float((probs[:, 0, a] * probs[:, 1, b]).mean())
    return histogram


def exact_expected_score(policy, task, checkpoint):
    return sum(score * mass for score, mass in enumerate(score_probabilities(policy, task, checkpoint)))


def run_toy(fit_seed):
    task = TwoSite()
    policy = FlowPolicy.for_task(task)
    start = policy.fit(task, STATES, FIT, fit_seed)
    initial = exact_expected_score(policy, task, start)
    assert max(a + b for a, b in STATES) == 3 and [s for s in STATES if sum(s) == 3] == [(1, 2)]
    results = {"frozen": {"probabilities": score_probabilities(policy, task, start), "updates": 0}}
    for shuffled in (False, True):
        active = start
        updates = 0
        for iteration in range(30):
            seeds = range(1700 + 48 * iteration, 1700 + 48 * (iteration + 1))
            proposals = policy.sample_many(task, active, None, 1.0, seeds, "categorical", 1, {})
            scores = [sum(raw[0]) for raw in proposals]
            if len(set(scores)) == 1:
                continue
            labels = learning.labels(scores)
            if shuffled:
                labels = np.random.default_rng(9980 + iteration).permutation(labels).tolist()
            rows = [dict(raw=raw, parent=None, radius=1.0, label=label, reward=score)
                    for raw, label, score in zip(proposals, labels, scores)]
            if iteration == 0 and not shuffled:
                assert policy.update(task, active, start, rows, NFT, 19, zero_grad=True) == active
                reversed_labels = [dict(row, label=1.0 - row["label"]) for row in rows]
                opposite = policy.update(task, active, start, reversed_labels, NFT, 19)
                assert exact_expected_score(policy, task, opposite) < initial
                resumed = FlowPolicy.for_task(task).update(task, active, start, rows, NFT, 19)
                assert policy.update(task, active, start, rows, NFT, 19) == resumed
            active = policy.update(task, active, start, rows, NFT, 19 + iteration)
            updates += 1
        results["shuffled" if shuffled else "true"] = {
            "probabilities": score_probabilities(policy, task, active), "updates": updates}
    assert exact_expected_score(policy, task, start) == initial
    return results


@pytest.mark.parametrize("fit_seed", [36, 37, 38])
def test_reward_updates_increase_exact_expected_score_toward_enumerated_optimum(fit_seed):
    results = run_toy(fit_seed)
    scores = {name: sum(i * p for i, p in enumerate(row["probabilities"])) for name, row in results.items()}
    for row in results.values():
        assert sum(row["probabilities"]) == pytest.approx(1., abs=1e-6)
    assert scores["true"] > 2.5
    assert scores["true"] > max(scores["frozen"], scores["shuffled"]) + 0.5


def test_two_step_sampling_matches_the_enumerated_state_dependent_transition_law():
    from agenticdd.discrete_policy import sample_many

    # Endpoints at the second site depend on the *current first site*, so
    # incorrectly jumping at every step changes the joint law of this panel.
    def field(time, state):
        probability = torch.zeros(len(state), 2, 3)
        probability[:, 0, :2] = torch.tensor([0.75, 0.25])
        for a in range(2):
            rows = state[:, 0] == a
            probability[rows, 1] = torch.tensor([0.1, 0.2, 0.7] if a else [0.6, 0.3, 0.1])
        return probability.log()

    task = TwoSite()
    task.prior = lambda seed: [[1, 2]]
    probabilities = {(1, 2): 1.0}
    for chance in (0.5, 1.0):
        following = {s: 0.0 for s in STATES}
        for (a, b), mass in probabilities.items():
            conditional = ([0.75, 0.25], [0.1, 0.2, 0.7] if a else [0.6, 0.3, 0.1])
            for i, j in STATES:
                pi = chance * conditional[0][i] + (1 - chance) * (i == a)
                pj = chance * conditional[1][j] + (1 - chance) * (j == b)
                following[i, j] += mass * pi * pj
        probabilities = following
    draws = sample_many(task, field, None, 1.0, list(range(8192)), 2, False, "cpu", 16)
    frequencies = np.bincount([r[0][0] * 3 + r[0][1] for r in draws], minlength=6) / len(draws)
    np.testing.assert_allclose(frequencies, [probabilities[s] for s in STATES], atol=0.018)


def test_exchangeable_categorical_posterior_commutes_with_site_permutations():
    task = TwoSite()
    task.symmetry = "set"
    task.categorical_sizes = (3, 3)
    policy = FlowPolicy.for_task(task)
    fit = dict(FIT, heads=2)
    checkpoint = policy.fit(task, STATES, fit, 72)
    field, _ = policy._read(task, checkpoint)
    state = torch.tensor([[2, 1], [1, 0], [0, 1]])
    time = torch.tensor([0.3, 0.6, 0.9])
    posterior = field(time, state).softmax(-1)
    permuted = field(time, state.flip([1])).softmax(-1)
    torch.testing.assert_close(permuted, posterior.flip([1]), rtol=2e-6, atol=1e-6)
    task.categorical_sizes = (2, 3)
    with pytest.raises(ValueError, match="Exchangeable"):
        FlowPolicy.for_task(task)
