"""Contract-conditioned, repeated-look capture against a fixed training corpus."""

import pytest

from agenticdd import capture_statistics as stats
from agenticdd.fit_adviser import _shortfall


def rows(scores, prefix="", *, valid=True):
    return [dict(valid=valid, key=f"{prefix}{i}", score=s) for i, s in enumerate(scores)]


def contract(kind="best_score", n=200, **spec):
    return dict(
        discovery_protocol=2,
        terminal_utility=dict(kind=kind),
        capture_trials=n,
        source_tolerance=0.05,
        quality_bar=8,
        capture_policy=spec,
    )


def decide(c, train, generated, **kwargs):
    p = stats.plan(c, train, 1, 1)
    return stats.evaluate(p, train, generated, **kwargs)


def test_contract_kind_defaults_legacy_and_exact_quantiles():
    c = contract(n=8)
    c.pop("capture_policy")
    assert stats.enabled(c)
    assert not stats.enabled({"terminal_utility": {"kind": "best_score"}})
    train = rows([0, "1/3", "2/3", 2])
    plan = stats.plan(c, train, 1, 1)
    assert [r["score"] for r in plan["thresholds"]] == ["1/3", "2/3", 2]
    assert [r["training_hits"] for r in plan["thresholds"]] == [3, 2, 1]
    assert plan["alpha_per_policy"] == 0.025
    assert stats.plan(c, train, 2, 2)["alpha_per_policy"] == pytest.approx(0.05 / 12)
    assert not plan["can_pass_at_declared_trials"]


def test_reversal_and_uniform_improvement():
    c = contract()
    train = rows([100] * 4, "train")
    assert decide(c, train, rows([5] * 200))["disposition"] == "fail"
    assert decide(c, train, rows([101] * 200))["disposition"] == "pass"


def test_touching_a_new_maximum_does_not_override_nondegradation_at_locked_cutoffs():
    train = rows([0, 0, 2, 2], "train")
    result = decide(contract(n=1000), train, rows([0, 0, 0, 4] * 250))
    assert result["disposition"] == "fail"
    assert result["new_sample_best"]
    assert [t["score"] for t in result["tail_checks"]] == [0, 2]


def test_copying_uses_equivalence_keys_and_all_draws_enter_validity_denominator():
    train = rows([10] * 200)
    copy = decide(contract(), train, rows([10] * 200))
    assert copy["copy_check"]["count"] == 200 and copy["disposition"] == "fail"
    invalid = rows([10] * 180, "different") + rows([500] * 20, "bad", valid=False)
    result = decide(contract(min_valid_rate=0.99), train, invalid)
    assert result["validity_check"]["count"] == 180
    assert result["validity_check"]["trials"] == result["copy_check"]["trials"] == 200
    assert not result["passed"] and not result["new_sample_best"]


def test_exact_order_preserves_large_rationals_and_insufficient_n():
    c = contract(n=1)
    train = rows([10**200, 10**200 + 1], "train")
    plan = stats.plan(c, train, 1, 1)
    assert [r["score"] for r in plan["thresholds"]] == [10**200, 10**200 + 1]
    assert plan["minimum_possible_trials"] > 1
    assert decide(c, train, rows([10**200 + 2]))["disposition"] == "inconclusive"


def test_class_floor_counts_qualifying_distinct_verified_non_source_classes():
    train = rows([0, 1, 7, 9], "train")
    gen = [dict(key="new", score=12, valid=True)] * 200
    result = decide(contract("new_classes"), train, gen)
    assert [t["score"] for t in result["tail_checks"]] == [8, 9]
    assert result["distinct_classes"] == 1
    assert result["disposition"] == "fail"
    gen[0] = dict(key="second", score=8, valid=True)
    assert decide(contract("new_classes"), train, gen)["passed"]
    assert not decide(contract("new_classes"), train, gen, known_keys={"second"})["passed"]


def test_whole_distribution_accepts_uniform_improvement_rejects_lower_tail_loss():
    c = contract(n=2000, mode="whole_distribution", margin=0.10)
    train = rows([0, 1, 2, 3], "train")
    assert decide(c, train, rows([10] * 2000))["passed"]
    result = decide(c, train, rows([-1, 1, 2, 3] * 500))
    assert result["disposition"] == "fail"
    assert result["distribution_check"]["empirical_loss"] == 0.25


def test_fixed_look_threshold_count_planning_and_copy_boundary():
    c = contract(n=200)
    train = rows([100] * 4)
    p = stats.plan(c, train, 1, 1)
    assert p["minimum_possible_trials"] == 72
    for n in (71, 72):
        r = decide(contract(n=n), train, rows([101] * n, "new"))
        assert r["passed"] is (n == 72)
    assert 0 < p["thresholds"][0]["pass_probability_at_training_rate"] <= 1
    assert (
        stats.plan(contract(n=100, max_copy_rate=0), train, 1, 1)["minimum_possible_trials"] is None
    )


def test_smac_uses_distributional_deficit_instead_of_single_cutoff():
    assert _shortfall({"distribution_by_arm": {"nft": {"shortfall": 17}}}, "nft", 0.02) == 17


@pytest.mark.parametrize(
    "spec",
    [
        {"mode": "unknown"},
        {"quantiles": [0.25]},
        {"min_valid_rate": True},
        {"alpha": 0},
        {"alpha": 1},
        {"margin": float("inf")},
        {"min_distinct_classes": 0},
    ],
)
def test_bad_statistical_registration(spec):
    with pytest.raises(ValueError):
        stats.validate_spec(spec)


def test_plan_binds_actual_class_scores_across_arms_with_equal_checkpoint_and_keys():
    state = dict(
        contract=contract(),
        fits=1,
        data={"train": rows([0], "source")},
        arms={
            name: dict(
                checkpoint="same",
                trained_keys=["x"],
                fit_lineage=[{"added_keys": ["x"], "added_scores": [score]}],
                promoted={"x": dict(score=score, key="x"), "unused": dict(score=200, key="unused")},
            )
            for name, score in (("nft", 2), ("shuffled", 20))
        },
    )
    plans = stats.campaign_plans(state)
    assert plans["nft"]["num_policies"] == 2
    assert plans["nft"]["training_rows"] == 2
    assert plans["nft"]["reference_hash"] != plans["shuffled"]["reference_hash"]
    with pytest.raises(ValueError, match="reference"):
        stats.evaluate(
            plans["nft"], stats.training_rows(state, state["arms"]["shuffled"]), rows([0] * 200)
        )


def test_registered_stream_and_error_spend_change_on_same_fit_after_a_failed_paid_look():
    from copy import deepcopy
    from test_discovery_cycle import IntegerPolicy, IntegerProblem, CAPTURE, specification
    from agenticdd import stages
    from agenticdd.contract import ARMS

    class TiedPolicy(IntegerPolicy):
        def sample(self, *args, **kwargs):
            return 29  # Both arms have the same valid, novel score of 30.

    c = specification(capture_policy={}, source_tolerance=0.1, capture_trials=100)
    train = [dict(key="12", valid=True, score=12, object=12)]
    state = dict(
        contract=c,
        fits=1,
        capture=[],
        data=dict(train=train, reference=train),
        baseline={"rows": train},
        arms={a: dict(checkpoint="fit", cost=0) for a in ARMS},
        pending={"capture_entropy": "ab" * 32, "revision": 0},
        history=[],
    )
    replay = deepcopy(state)

    def capture(state):
        stages.capture(state, IntegerProblem(), TiedPolicy(), {"fit": "fit"}, CAPTURE)
        return state["capture"][-1]

    result = capture(state)
    assert state["phase"] == "search"
    assert result["capture_entropy"] == "ab" * 32
    assert result["distribution_by_arm"]["nft"]["registration"]["look"] == 1
    assert capture(replay) == result
    assert result["by_policy"]["fit"]["rows"][0]["seed"] == result["zero_rows"][0]["seed"]

    replay["history"] = [
        dict(action="capture", outcome="search"),
        dict(action="capture", outcome="failed"),
    ]
    replay["pending"] = {"capture_entropy": "cd" * 32, "revision": 4}
    next_result = capture(replay)
    registration = next_result["distribution_by_arm"]["nft"]["registration"]
    assert registration["fit_round"] == 1 and registration["look"] == 3
    assert registration["alpha_per_policy"] == pytest.approx(0.05 / 12)
    assert {r["seed"] for r in result["zero_rows"]}.isdisjoint(
        r["seed"] for r in next_result["zero_rows"]
    )


def test_passing_counts_control_binomial_error_at_each_registered_boundary():
    from math import comb

    # Enumerate tail masses independently of SciPy at a rational null boundary.
    c = contract(n=24, margin=0.1, min_valid_rate=0.4, max_copy_rate=0.5)
    train = rows([0, 0, 1, 1], "train")
    plan = stats.plan(c, train, 1, 1)
    threshold = plan["thresholds"][-1]
    assert threshold["required_rate"] == 0.4
    first = threshold["minimum_hits_to_pass"]

    def null_mass(k):
        return comb(24, k) * 0.4**k * 0.6 ** (24 - k)

    assert sum(null_mass(k) for k in range(first, 25)) <= plan["alpha_per_policy"]
    assert sum(null_mass(k) for k in range(first - 1, 25)) > plan["alpha_per_policy"]
    for hits in range(25):
        result = stats.evaluate(plan, train, rows([1] * hits + [0] * (24 - hits)))
        assert (result["tail_checks"][-1]["disposition"] == "pass") == (hits >= first)


def test_perfect_sample_at_exact_binomial_boundary_matches_quote():
    c = contract(n=11, alpha=2 * 0.75**11, min_valid_rate=0.75, max_copy_rate=1, margin=1)
    train = rows([10], "training")
    plan = stats.plan(c, train, 1, 1)
    assert plan["minimum_possible_trials"] == 11
    result = stats.evaluate(plan, train, rows([10] * 11, "generated"))
    assert result["validity_check"]["disposition"] == "pass"
    assert result["passed"]
