"""Public host regressions from a saturation audit."""
from functools import partial

import pytest

from agenticdd import cycle
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification, start, step


@pytest.mark.parametrize("registered_utility", [False, True])
def test_known_baseline_hit_cannot_stop_a_novelty_campaign(tmp_path, registered_utility):
    class Sequence(IntegerProblem):
        def random_start(self, seed):
            return 11 if not self.repairs else 98  # repaired training key 12, then novel 99

    task, policy = Sequence(), IntegerPolicy()
    options = ({"terminal_utility": {"kind": "new_classes", "arm": "nft", "marginal_gain_threshold": 0}}
               if registered_utility else {"discovery_reward": "qualifying_new_class"})
    contract = specification(quality_bar=1, capture_score=1, baseline_trials=4, cheap_trials=2, **options)
    cycle.create(tmp_path, contract, example_data(), task=task, policy=policy, development=True)
    advance = partial(cycle.advance, tmp_path, task=task, policy=policy)
    result = step(tmp_path, advance, "baseline")
    assert result["baseline"]["first_quality_trial"] == 1
    assert result["baseline"]["first_novel_quality_trial"] == 2
    assert result["phase"] == "baseline_sufficient"
    assert len(task.repairs) == 2


def test_known_only_novelty_baseline_keeps_fit_available(tmp_path):
    class Known(IntegerProblem):
        def random_start(self, seed):
            return -11

    advance, task, _ = start(tmp_path, task=Known(), quality_bar=1, capture_score=1, baseline_trials=3, cheap_trials=2,
                             discovery_reward="qualifying_new_class")
    result = step(tmp_path, advance, "baseline")
    assert result["phase"] == "fit" and len(task.repairs) == 3
    assert result["baseline"]["first_novel_quality_trial"] is None


def test_ceiling_records_source_quality_and_blocks_live_search(tmp_path):
    advance, _, _ = start(tmp_path, capture_score=1, capture_trials=8)
    step(tmp_path, advance, "baseline")
    step(tmp_path, advance, "fit", FIT)
    result = step(tmp_path, advance, "capture", CAPTURE)
    assert result["phase"] == "capture_saturated"
    assert not result["capture"]["passes"]["nft"]
    panel = result["capture"]["arms"]["nft"]
    assert panel["source_quality"] == "pass" and panel["incremental_contribution"] == "saturated"
    assert not {"search", "capture", "stop"}.intersection(result["available_actions"])
    with pytest.raises(ValueError):
        step(tmp_path, advance, "capture", CAPTURE)
    with pytest.raises(ValueError):
        step(tmp_path, advance, "search", SEARCH)


@pytest.mark.parametrize("reward_mode", ["verified_score", "qualifying_new_class"])
def test_tied_siblings_skip_optimizer_and_settle_only_witnessed_cost(tmp_path, reward_mode):
    class ConstantGroup(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            if parent is not None:
                return parent
            return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)

    policy = ConstantGroup()
    options = {} if reward_mode == "verified_score" else {"discovery_reward": reward_mode}
    advance, _, _ = start(tmp_path, policy=policy, **options)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        before = step(tmp_path, advance, action, settings)
    after = step(tmp_path, advance, "search", dict(SEARCH, iterations=1))
    # Includes two groups of four draws per arm, two steps plus one verification/repair.
    assert not policy.updates
    assert after["spent"] - before["spent"] == 4 * 8 * 3
    for name, arm in after["arms"].items():
        assert arm["updates"] == 0 and arm["checkpoint"] == before["arms"][name]["checkpoint"]
        assert arm["last_collection"]["mixed_groups"] == 0
        assert arm["last_collection"]["update_status"] == ("frozen" if name == "frozen" else "skipped_all_tied")
        assert len(cycle.action_page(tmp_path, name, 0, 100)["rows"]) == 8


def test_empty_source_above_threshold_is_inconclusive(tmp_path):
    advance, _, _ = start(tmp_path, capture_score=200, quality_bar=210, capture_trials=8)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        after = step(tmp_path, advance, action, settings)
    assert after["phase"] == "capture_inconclusive"
    assert after["capture"]["arms"]["nft"]["source_quality"] == "inconclusive"


def test_first_witness_utility_takes_precedence_over_novelty_shaping(tmp_path):
    class Known(IntegerProblem):
        def random_start(self, seed):
            return 11

    task, policy = Known(), IntegerPolicy()
    contract = specification(quality_bar=1, capture_score=1, baseline_trials=4, cheap_trials=2,
                             discovery_reward="qualifying_new_class",
                             terminal_utility=dict(kind="first_witness", arm="nft", marginal_gain_threshold=0))
    cycle.create(tmp_path, contract, example_data(), task=task, policy=policy, development=True)
    after = cycle.advance(tmp_path, "baseline", {}, expected_revision=0, task=task, policy=policy)
    assert after["phase"] == "baseline_sufficient" and after["spent"] == 5
    assert after["baseline"]["first_novel_quality_trial"] is None


def test_novelty_baseline_excludes_inadmissible_class_under_scalar_shaping(tmp_path):
    task, policy = IntegerProblem(), IntegerPolicy()  # random start zero repairs to one
    contract = specification(quality_bar=1, capture_score=1, constraints={"minimum": 2},
                             baseline_trials=3, cheap_trials=1,
                             terminal_utility=dict(kind="new_classes", arm="nft", marginal_gain_threshold=0))
    cycle.create(tmp_path, contract, example_data(), task=task, policy=policy, development=True)
    after = cycle.advance(tmp_path, "baseline", {}, expected_revision=0, task=task, policy=policy)
    assert after["phase"] == "fit"
    assert after["baseline"]["first_novel_quality_trial"] is None
