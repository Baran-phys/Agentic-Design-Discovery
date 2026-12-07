"""Prospective reward histograms, confidence bounds and within-panel settlement."""

import pytest

from agenticdd import capture_statistics as stats


def contract(kind="best_score", **overrides):
    spec = (
        dict(best_of_k=8, score_bounds=[-1, 4], histogram_edges=[0, 1, 3])
        if kind == "best_score"
        else {}
    )
    spec.update(interim_every=256, margin=0.15, min_valid_rate=0.9, max_copy_rate=0.2)
    spec.update(overrides)
    return dict(
        discovery_protocol=3,
        capture_policy=spec,
        capture_trials=2048,
        source_tolerance=0.05,
        quality_bar=2,
        terminal_utility=dict(kind=kind),
        invalid_reward=-1,
    )


def rows(values, prefix):
    return [
        dict(valid=True, key=f"{prefix}-{i}", score=x) for i, x in enumerate(values)
    ]


def test_record_match_and_crossing_improvement_are_separate_routes():
    train = rows([0, 0, 2, 2], "train")
    plan = stats.plan(contract(), train, 1, 1)
    for values, expected in (([0, 0, 2, 2], "histogram"), ([0, 0, 0, 4], "best_of_k")):
        result = stats.evaluate(plan, train, rows(values * 256, "fresh"))
        assert result["disposition"] == "pass"
        rec = result["record_check"]
        assert rec[expected]["disposition"] == "pass"
        assert rec["histogram"]["passed"] is (expected == "histogram")
        assert rec["best_of_k"]["training_expected"] == pytest.approx(2 * (1 - 0.5**8))
        actual = 2 * (1 - 0.5**8) if expected == "histogram" else 4 * (1 - 0.75**8)
        assert rec["best_of_k"]["estimated"] == pytest.approx(actual)
        assert rec["best_of_k"]["lower"] <= actual <= rec["best_of_k"]["upper"]
        assert (
            result["registration"]["trials"] == 2048
            and result["validity_check"]["trials"] == 1024
        )


def test_futility_partial_look_and_invalid_outcomes_and_copy():
    train = rows([2, 2, 4, 4], "train")
    plan = stats.plan(contract(), train, 1, 1)
    bad = rows([0] * 256, "other")
    result = stats.evaluate(plan, train, bad)
    assert result["disposition"] == "fail"
    assert (
        result["record_check"]["best_of_k"]["upper"]
        < result["record_check"]["best_of_k"]["training_expected"]
    )
    with pytest.raises(ValueError, match="registered"):
        stats.evaluate(plan, train, bad[:-1])
    copied = [dict(train[i % 4]) for i in range(1024)]
    assert stats.evaluate(plan, train, copied)["copy_check"]["disposition"] == "fail"
    invalid = [dict(r, valid=False, score=4) for r in copied]
    result = stats.evaluate(plan, train, invalid)
    assert result["record_check"]["best_of_k"]["estimated"] == pytest.approx(-1)
    assert result["validity_check"]["disposition"] == "fail"
    unsupported = stats.evaluate(plan, train, [*bad[:-1], dict(bad[-1], score=5)])
    assert not unsupported["passed"]
    assert (
        unsupported["record_check"]["reason"]
        == "observed_score_outside_registered_support"
    )


def test_sequential_new_classes_does_not_fail_early_from_observed_count():
    train = rows([0, 1, 2, 3], "train")
    plan = stats.plan(contract("new_classes", min_distinct_classes=6), train, 1, 1)
    gen = [dict(valid=True, key="new", score=3)] * 256
    result = stats.evaluate(plan, train, gen)
    assert result["disposition"] == "inconclusive"
    assert stats.evaluate(plan, train, gen * 8)["disposition"] == "fail"


def test_registration_rejects_unbound_record_inputs_and_preserves_exact_score_order():
    c = contract()
    c["capture_policy"].pop("best_of_k")
    with pytest.raises(ValueError):
        stats.plan(c, rows([0], "T"), 1, 1)
    large = 10**100
    c = contract(
        score_bounds=[large - 1, large + 3], histogram_edges=[large + 1, large + 2]
    )
    c["invalid_reward"] = large - 1
    train = rows([large] * 4, "T")
    plan = stats.plan(c, train, 1, 1)
    decision = stats.evaluate(plan, train, rows([large + 3] * 1024, "N"))
    assert decision["record_check"]["best_of_k"]["disposition"] == "pass"
    assert decision["record_check"]["histogram"]["empirical_tv"] == 1


def test_shared_campaign_and_interim_error_budget():
    c = contract()
    train = rows([2], "x")
    total = 0
    for look in range(1, 11):
        plan = stats.plan(c, train, look, 2, look=look)
        assert plan["interim_count"] == 8
        total += 2 * 8 * plan["alpha_at_interim"]
    assert total < 0.05


def test_partial_stage_stops_verification_and_replays_every_retained_occurrence():
    from copy import deepcopy
    from test_discovery_cycle import (
        IntegerPolicy,
        IntegerProblem,
        CAPTURE,
        specification,
    )
    from agenticdd import stages
    from agenticdd.contract import ARMS

    c = specification(**contract(score_bounds=[-1, 40], histogram_edges=[0, 5, 25]))
    # No sealed rows or validation rows belong to the immutable fitted reference.
    train = rows([30], "train")
    train[0].update(object=30)
    state = dict(
        contract=c,
        fits=1,
        capture=[],
        data=dict(train=train, reference=[]),
        baseline={"rows": train},
        arms={
            a: dict(
                checkpoint="fit",
                cost=0,
                fit_lineage=[{"fitted_scores": [["train-0", 30]]}],
            )
            for a in ARMS
        },
        pending={"capture_entropy": "ab" * 32, "revision": 0},
        history=[],
    )
    replay = deepcopy(state)

    def run(s):
        task, policy = IntegerProblem(), IntegerPolicy(capture_draw=0)
        stages.capture(s, task, policy, {"fit": "fit"}, CAPTURE)
        panel = s["capture"][-1]
        assert panel["capture_trials"] < panel["registered_capture_trials"] == 2048
        assert panel["stopping_reason"] == "futility"
        assert len(policy.samples) == len(task.repairs) == 2 * panel["capture_trials"]
        assert s["arms"]["nft"]["cost"] == 2 * panel["capture_trials"] * 3
        assert s["phase"] == "capture_failed"
        assert (
            len(panel["by_policy"]["fit"]["rows"])
            == len(panel["zero_rows"])
            == panel["capture_trials"]
        )
        return panel

    assert run(state) == run(replay)


def test_degenerate_maximum_and_unresolved_numerical_tail_are_distinguished():
    train = rows([0, 4], "train")
    c = contract(best_of_k=2048, margin=0.1)
    plan = stats.plan(c, train, 1, 1)
    result = stats.evaluate(plan, train, rows([4] * 1024, "fresh"))
    # Estimated and reference best round to the upper endpoint. A confidence
    # bound at that endpoint cannot refute improvement over a suboptimal corpus.
    assert result["record_check"]["best_of_k"]["disposition"] != "fail"
    assert (
        stats.evaluate(
            stats.plan(c, rows([4], "t"), 1, 1),
            rows([4], "t"),
            rows([4] * 1024, "fresh"),
        )["record_check"]["best_of_k"]["disposition"]
        == "fail"
    )


def test_reject_batch_size_that_cannot_be_used_in_live_search():
    with pytest.raises(ValueError, match="batch size"):
        stats.plan(contract(best_of_k=1), rows([0], "T"), 1, 1)


def test_public_target_cannot_be_lost_when_a_declared_score_bound_is_wrong():
    from test_discovery_cycle import (
        IntegerPolicy,
        IntegerProblem,
        CAPTURE,
        specification,
    )
    from agenticdd import stages

    c = specification(**contract())
    c["terminal_utility"].update(target=3, arm="nft", stop_scope="any_public_hit")
    state = dict(
        contract=c,
        fits=1,
        pending={"capture_entropy": "cd" * 32, "revision": 4},
        history=[],
        arms={
            "nft": dict(
                checkpoint="fit", fit_lineage=[{"fitted_scores": [["prior-0", 1]]}]
            )
        },
    )
    plans = stats.campaign_plans(state, CAPTURE)
    _, samples, decisions, reason = stages._capture_sample(
        state,
        IntegerProblem(),
        IntegerPolicy(capture_draw=5),
        {"fit": "fit"},
        CAPTURE,
        plans,
    )
    assert reason == "public_target_candidate"
    assert samples["fit"][0]["score"] == 6
    verdict = next(iter(decisions.values()))
    assert not verdict["passed"]
    assert (
        verdict["record_check"]["reason"] == "observed_score_outside_registered_support"
    )
