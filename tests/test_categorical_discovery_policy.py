"""Finite two-site oracle for the categorical sampler and posterior-space NFT."""

import itertools
import math

import numpy as np
import pytest
import torch

from agenticdd import learning
from agenticdd.core import field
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
    return reward_updates(task, policy, start)


def reward_updates(task, policy, start):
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
                resumed = type(policy).for_task(task).update(task, active, start, rows, NFT, 19)
                assert policy.update(task, active, start, rows, NFT, 19) == resumed
            active = policy.update(task, active, start, rows, NFT, 19 + iteration)
            updates += 1
        results["shuffled" if shuffled else "true"] = {
            "probabilities": score_probabilities(policy, task, active), "updates": updates}
    assert exact_expected_score(policy, task, start) == initial
    return results


@pytest.mark.parametrize("fit_seed", [36, 37, 38])
def test_reward_updates_increase_exact_expected_score_toward_enumerated_optimum(fit_seed):
    assert_reward_gain(run_toy(fit_seed))


def assert_reward_gain(results):
    scores = {name: sum(i * p for i, p in enumerate(row["probabilities"])) for name, row in results.items()}
    for row in results.values():
        assert sum(row["probabilities"]) == pytest.approx(1., abs=1e-6)
    assert scores["true"] > 2.5, scores
    assert scores["true"] > max(scores["frozen"], scores["shuffled"]) + 0.5, scores


def fit_transformer(tmp_path, fit_seed, skip):
    task = TwoSite()
    task.categorical_source = "independent-uniform"
    settings = dict(FIT, backend="transformer", model="sequence_attention", heads=2,
                    block_updates=FIT["updates"])
    if skip:
        settings["endpoint_skip"] = "source-posterior-v1"
    state = dict(device="cpu", root=tmp_path, seed=fit_seed, results={}, contract={"discovery_protocol": 6})
    rows = [dict(object=s) for s in STATES]
    held = [dict(object=task.prior(i)[0], root=i) for i in range(len(STATES))]
    result = field.train(state, task, settings, rows, held, None, lambda: 1.0, fit_seed)
    policy = field.Policy.for_task(task)
    start = field.load(tmp_path, result["checkpoint"])
    model, payload = policy._read(task, start)
    assert type(model) is field.SequenceField
    assert payload["architecture"].get("endpoint_skip") == settings.get("endpoint_skip")
    if skip:
        arch = payload["architecture"].copy()
        del arch["endpoint_skip"]
        plain = field.make_field(arch, "cpu").eval().requires_grad_(False)
        plain.load_state_dict(model.state_dict())
        t = 0.5
        times = torch.full((len(STATES),), t)
        states = torch.tensor(STATES)
        expected = plain(times, states)
        for site, size in enumerate(task.categorical_sizes):
            correction = math.log(1 - t + t / size) - math.log(t / size)
            expected[torch.arange(len(states)), site, states[:, site]] += correction
        torch.testing.assert_close(model(times, states), expected)
    return task, policy, start


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("fit_seed", [36, 37, 38])
def test_transformer_reward_updates_raise_exact_expected_score(tmp_path, fit_seed, skip):
    assert_reward_gain(reward_updates(*fit_transformer(tmp_path, fit_seed, skip)))


def local_reward_updates(task, policy, start, radius):
    # Equal weight on every parent except the two extrema. A uniform archive of
    # all six states would give uniform starts at every radius.
    parents = [s for s in STATES if 0 < sum(s) < 3]
    siblings = 48 // len(parents)
    starts = torch.tensor([
        sum(math.prod((1 - radius) * (a == b) + radius / size
                      for a, b, size in zip(parent, state, task.categorical_sizes))
            for parent in parents) / len(parents)
        for state in STATES
    ], dtype=torch.float64)

    def probabilities(checkpoint):
        # Sum over all six corrupted starts and six one-step destinations.
        model, _ = policy._read(task, checkpoint)
        times = torch.full((len(STATES),), radius)
        probs = model(times, torch.tensor(STATES)).softmax(-1).double()
        histogram = [0.] * 4
        for a, b in STATES:
            histogram[a + b] += float((starts * probs[:, 0, a] * probs[:, 1, b]).sum())
        return histogram

    results = {"frozen": {"probabilities": probabilities(start), "updates": 0}}
    for arm in ("true", "shuffled"):
        active = start
        updates = 0
        for iteration in range(30):
            rows = []
            rng = np.random.default_rng(9980 + iteration)
            for group, parent in enumerate(parents):
                first = 1700 + 48 * iteration + siblings * group
                draws = policy.sample_many(task, active, parent, radius, range(first, first + siblings),
                                           "categorical", 1, {})
                scores = [sum(raw[0]) for raw in draws]
                if len(set(scores)) == 1:
                    continue
                labels = learning.labels(scores)
                if arm == "shuffled":
                    labels = rng.permutation(labels).tolist()
                rows.extend(dict(raw=raw, parent=parent, radius=radius, label=label, reward=score)
                            for raw, label, score in zip(draws, labels, scores))
            if rows:
                active = policy.update(task, active, start, rows, NFT, 19 + iteration)
                updates += 1
        results[arm] = {"probabilities": probabilities(active), "updates": updates}
    assert probabilities(start) == results["frozen"]["probabilities"]
    return results


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("fit_seed", [36, 37, 38])
@pytest.mark.parametrize("radius", [0.25, 0.5])
def test_transformer_local_reward_updates_raise_exact_expected_score(tmp_path, fit_seed, skip, radius):
    results = local_reward_updates(*fit_transformer(tmp_path, fit_seed, skip), radius)
    assert_reward_gain(results)


@pytest.mark.parametrize("skip", [False, True])
def test_transformer_two_step_sampling_matches_enumerated_law(tmp_path, skip):
    task, policy, start = fit_transformer(tmp_path, 36, skip)
    model, _ = policy._read(task, start)
    # Condition on the same initial state as the test below without replacing the prior.
    seeds = list(itertools.islice((i for i in range(60000) if task.prior(i) == [[1, 2]]), 8192))
    assert len(seeds) == 8192
    mass = {(1, 2): 1.0}
    for time, chance in [(1.0, 0.5), (0.5, 1.0)]:
        probabilities = model(torch.full((6,), time), torch.tensor(STATES)).softmax(-1).tolist()
        following = {s: 0.0 for s in STATES}
        for (a, b), (first, second) in zip(STATES, probabilities):
            for i, j in STATES:
                pi = chance * first[i] + (1 - chance) * (i == a)
                pj = chance * second[j] + (1 - chance) * (j == b)
                following[i, j] += mass.get((a, b), 0.0) * pi * pj
        mass = following
    draws = policy.sample_many(task, start, None, 1.0, seeds, "categorical", 2, {})
    frequencies = np.bincount([r[0][0] * 3 + r[0][1] for r in draws], minlength=6) / len(draws)
    np.testing.assert_allclose(frequencies, [mass[s] for s in STATES], atol=0.018)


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
