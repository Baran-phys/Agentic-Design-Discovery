"""Impossible fixed capture panels cannot consume fit or verification units."""

import pytest

from agenticdd import capture_statistics as stats, cycle
from test_discovery_b_integration import create_case
from test_discovery_cycle import CAPTURE, FIT, IntegerPolicy, step


def prepared(root, n, draw=0, **spec):
    policy = IntegerPolicy(capture_draw=draw)
    _, advance, task = create_case(
        root,
        "best_score",
        10000,
        discovery_protocol=2,
        capture_policy=spec,
        policy=policy,
        capture_trials=n,
        source_tolerance=0.05,
        baseline_trials=2,
        cheap_trials=1,
    )
    step(root, advance, "baseline")
    fitted = step(root, advance, "fit", FIT)
    return policy, advance, task, fitted


def prohibit(*args, **kwargs):
    pytest.fail("An impossible capture must never dispatch numerical work")


def test_initial_impossible_capture_quotes_zero_and_settles_without_draws(tmp_path, monkeypatch):
    pol, advance, task, fitted = prepared(tmp_path, 4)
    cfg = dict(task=task, policy=pol, expected_revision=fitted["revision"])
    quoted = cycle.preview(tmp_path, "capture", CAPTURE, **cfg)
    assert quoted["reservation_upper_bound"] == 0
    assert quoted["capture_panel_infeasible"]["required_arms"] == ["nft"]
    assert cycle.inspect(tmp_path) == fitted
    monkeypatch.setattr(pol, "sample", prohibit)
    stopped = step(tmp_path, advance, "capture", CAPTURE)
    assert stopped["stop_reason"]["reason"] == "capture_panel_infeasible"
    assert stopped["phase"] == "stopped" and stopped["remaining"] == fitted["remaining"]
    assert stopped["revision"] == fitted["revision"] + 1
    state = cycle.state(tmp_path)
    assert state["capture"] == [] and state["pending"] is None
    assert state["history"][-1]["charged"] == state["history"][-1]["reserved"] == 0
    with pytest.raises(ValueError):
        advance("capture", CAPTURE, expected_revision=fitted["revision"])


def test_infeasible_after_closed_gate_does_not_invoke_smac_or_charge_refit(tmp_path, monkeypatch):
    from agenticdd import fit_adviser

    _, advance, _, _ = prepared(tmp_path, 40, margin=0.95)
    failed = step(tmp_path, advance, "capture", CAPTURE)
    assert failed["phase"] in ("capture_failed", "capture_inconclusive")
    monkeypatch.setattr(fit_adviser, "suggest", prohibit)
    result = cycle.suggest_refit(tmp_path, failed["revision"])
    assert result["phase"] == "stopped" and result["spent"] == failed["spent"]
    assert result["stop_reason"]["reason"] == "capture_panel_infeasible"
    assert result["stop_reason"]["basis"] == "optimistic_post_refit"
    assert result["revision"] == failed["revision"] + 1
    assert cycle.state(tmp_path).get("budget_review") is None


def test_search_can_keep_its_qualified_policy_if_alternative_is_impossible(tmp_path, monkeypatch):
    pol, advance, task, _ = prepared(tmp_path, 40, draw=30, margin=0.95)
    passed = step(tmp_path, advance, "capture", CAPTURE)
    assert passed["phase"] == "search"
    monkeypatch.setattr(cycle, "_sampler_tunable", lambda s: True)
    passed = cycle.inspect(tmp_path)
    different = dict(CAPTURE, steps=CAPTURE["steps"] + 1)
    preview = cycle.preview(
        tmp_path, "capture", different, task=task, policy=pol, expected_revision=passed["revision"]
    )
    assert preview["reservation_upper_bound"] == 0 and cycle.inspect(tmp_path) == passed
    monkeypatch.setattr(pol, "sample", prohibit)
    retained = step(tmp_path, advance, "capture", different)
    assert retained["phase"] == "search" and retained["spent"] == passed["spent"]
    state = cycle.state(tmp_path)
    assert state["sampler"] == CAPTURE
    from agenticdd.development import historical_constraints

    assert historical_constraints(state) == ({}, {})
    assert stats.next_look(state) == 2


def test_refit_feasibility_uses_next_training_corpus_and_required_frozen_governor():
    train = [dict(key=str(k), score=0) for k in range(4)]
    promoted = {str(k): dict(key=str(k), score=k) for k in range(20, 25)}
    c = dict(
        discovery_protocol=2,
        capture_policy={"min_valid_rate": 0, "max_copy_rate": 1},
        terminal_utility=dict(kind="best_score", arm="nft", target=100),
        capture_trials=10,
        source_tolerance=0.1,
        quality_bar=100,
    )
    s = dict(
        contract=c,
        data={"train": train},
        fits=2,
        iterations=1,
        history=[{"action": "capture"}],
        arms={
            "nft": {"trained_keys": [], "promoted": promoted},
            "frozen": {"trained_keys": [], "promoted": {}},
        },
    )
    assert stats.refit_infeasibility(s) is None
    c["terminal_utility"]["arm"] = "frozen"
    reason = stats.refit_infeasibility(s)
    assert reason["required_arms"] == ["frozen", "nft"]
    assert list(reason["infeasible_plans"]) == ["frozen"]


def test_whole_distribution_quote_and_verdict_agree_at_binary64_boundary():
    c = dict(
        discovery_protocol=2,
        capture_policy={
            "mode": "whole_distribution",
            "alpha": 0.05,
            "min_valid_rate": 0,
            "max_copy_rate": 1,
            "margin": 0.7401035936503991,
        },
        capture_trials=4,
        source_tolerance=0.05,
        quality_bar=1,
    )
    train = [dict(key="x", score=1)]
    plan = stats.plan(c, train, 1, 1)
    assert plan["minimum_possible_trials"] == 4 and plan["can_pass_at_declared_trials"]
    assert stats.evaluate(plan, train, [dict(key="new", score=2, valid=True)] * 4)["passed"]


def test_low_power_feasible_panel_can_run_at_its_registered_size(tmp_path):
    pol, advance, task, fitted = prepared(tmp_path, 72, draw=30)
    preview = cycle.preview(
        tmp_path, "capture", CAPTURE, task=task, policy=pol, expected_revision=fitted["revision"]
    )
    plan = preview["capture_plans"]["nft"]
    assert plan["can_pass_at_declared_trials"] and preview["reservation_upper_bound"] > 0
    assert min(t["pass_probability_at_training_rate"] for t in plan["thresholds"]) < 0.25
    result = step(tmp_path, advance, "capture", CAPTURE)
    assert result["phase"] == "search" and result["spent"] > fitted["spent"]
    assert len(pol.samples) == 2 * 72
