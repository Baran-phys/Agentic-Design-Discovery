"""Numerical gates and real checkpoint trajectories for the protocol 4 host."""

import math
import os
from pathlib import Path
import random

import pytest
import torch

from agenticdd.core import flow


class BinarySites:
    symmetry = "ordered"
    shape = (1, 15)
    categorical_sizes = [2] * 15
    version = "binary-v1"
    encode = staticmethod(lambda obj: [list(obj)])
    categorical_raw = encode
    categorical_tokens = staticmethod(lambda raw: list(raw[0]))
    prior = staticmethod(lambda seed: [random.Random(seed).choices([0, 1], k=15)])


class Vector:
    version = "vector-v1"
    symmetry = "ordered"
    shape = (1, 15)
    encode = staticmethod(BinarySites.encode)
    prior = staticmethod(BinarySites.prior)


def row(obj):
    return dict(object=obj, key=str(obj), valid=True, score=sum(obj))


def distinct_rows(start, length):
    return [row([int(b) for b in format(i, "015b")]) for i in range(start, start + length)]


def setup(tmp_path):
    p = dict(
        width=128,
        depth=3,
        batch_min=64,
        batch_fraction_max=0.1,
        fit_updates=5000,
        fit_passes=50,
        refit_updates=1000,
        refit_passes=10,
        steps=16,
        screen_draws=32,
        activity_fraction=0.5,
        panel_draws=512,
        informative_fraction=0.30,
        children=8,
        groups=16,
        live_iterations=1000,
        refit_interval=250,
        trial_iterations=50,
        trusted_trials=8,
        validation_block_min=64,
        validation_patience_min=3,
        validation_relative_tolerance_max=0.002,
    )
    data = distinct_rows(0, 2000)
    return dict(
        profile=p,
        results={
            "acquire": {"training": data, "holdout": distinct_rows(18000, 4)},
            "learnability": {"complete": True, "rank_correlation": 0.5},
        },
        contract={"design_type": {"name": "binary"}, "target": 4},
        device="cpu",
        root=str(tmp_path),
        history=[],
        revision=3,
        seed=13,
        mode="qualification",
        codec="native",
        live_iterations=0,
        capture_attempts=0,
        eligible_rows=[],
        reward_bounds=[-1, 15],
        invalid_reward=-1,
    )


@pytest.mark.parametrize(
    "action,key,bad",
    [
        ("fit", "width", 127),
        ("fit", "depth", 2),
        ("fit", "batch_size", 63),
        ("fit", "batch_size", 201),
        ("fit", "updates", 8),
        ("refit", "updates", 999),
        ("screen", "steps", 15),
        ("screen", "draws", 31),
        ("capture", "draws", 511),
        ("group_probe", "children", 7),
        ("group_probe", "groups", 15),
        ("trial", "iterations", 49),
    ],
)
def test_named_floor_rejects_before_execution(tmp_path, action, key, bad):
    state = setup(tmp_path)
    cfg = flow.defaults(action, state, BinarySites())
    with pytest.raises(ValueError, match=key):
        flow.validate(action, state, BinarySites(), {**cfg, key: bad})


def test_large_corpus_passes_floor_dominates_update_floor(tmp_path):
    state = setup(tmp_path)
    state["results"]["acquire"]["training"] = distinct_rows(0, 10000)
    cfg = flow.defaults("fit", state, BinarySites())
    assert cfg["updates"] >= math.ceil(50 * 10000 / 64)
    with pytest.raises(ValueError, match="passes"):
        flow.validate("fit", state, BinarySites(), {**cfg, "updates": 5000})


@pytest.mark.parametrize("task", [BinarySites(), Vector()])
def test_actual_fit_returns_eligible_checkpoint_and_independent_loss(tmp_path, task):
    torch.set_num_threads(1)
    state = setup(tmp_path)
    state["profile"].update(
        width=8,
        depth=1,
        batch_min=4,
        batch_fraction_max=0.5,
        fit_updates=4,
        fit_passes=1,
        validation_block_min=2,
        validation_patience_min=1,
        validation_relative_tolerance_max=0.99,
    )
    state["results"]["acquire"]["training"] = state["results"]["acquire"]["training"][:12]
    cfg = flow.defaults("fit", state, task)
    cfg.update(block_updates=2, patience=1, relative_tolerance=0.99)
    result = flow.execute("fit", state, task, cfg, None, lambda: 60)
    assert result["plateau"] and result["updates"] >= 4
    assert result["selected_update"] >= 4 and len(result["validation"]) >= 2
    assert result["probe"] == state["results"]["learnability"]
    assert result["parameters"] > 0
    assert result["learning_rates"][0] != result["learning_rates"][-1]
    assert (Path(state["root"]) / "checkpoints" / result["checkpoint"]).is_file()


def test_expired_fit_budget_cannot_open_capture(tmp_path):
    state = setup(tmp_path)
    result = flow.execute(
        "fit", state, BinarySites(), flow.defaults("fit", state, BinarySites()), None, lambda: 0
    )
    assert not result["complete"] and not result.get("plateau")


def test_capture_reuses_frozen_corpus_and_disjoint_error_across_refits(tmp_path):
    state = setup(tmp_path)
    train = state["results"]["acquire"]["training"]
    plan = flow.capture_plan(state, train, 2048)
    state["capture_attempts"] += 1
    second = flow.capture_plan(state, train, 2048)
    assert second["alpha_at_interim"] < plan["alpha_at_interim"]
    assert second["reference_hash"] == plan["reference_hash"]
    assert plan["mode"] == "histogram_or_best_of_k"


def test_frozen_corpus_is_published_atomically_and_can_be_retried(tmp_path, monkeypatch):
    state = setup(tmp_path)
    rows = state["results"]["acquire"]["training"][:2]

    def interrupt_publish(source, destination):
        assert Path(source).is_file()
        assert not Path(destination).exists()
        raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt_publish)
        with pytest.raises(OSError, match="interrupted publication"):
            flow._store_corpus(state, rows)

    directory = tmp_path / "fit-corpora"
    assert list(directory.iterdir()) == []
    ref = flow._store_corpus(state, rows)
    assert (directory / ref).is_file()
    assert flow._store_corpus(state, rows) == ref


def real_fit(state, task):
    torch.set_num_threads(1)
    state["profile"].update(
        width=8,
        depth=1,
        batch_min=4,
        batch_fraction_max=0.5,
        fit_updates=4,
        fit_passes=1,
        steps=1,
        screen_draws=4,
        children=2,
        groups=2,
        trial_iterations=2,
        validation_block_min=2,
        validation_patience_min=1,
        validation_relative_tolerance_max=0.99,
    )
    state["results"]["acquire"]["training"] = state["results"]["acquire"]["training"][:12]
    cfg = flow.defaults("fit", state, task)
    cfg.update(block_updates=2, patience=1, relative_tolerance=0.99)
    state["results"]["fit"] = flow.execute("fit", state, task, cfg, None, lambda: 60)


def test_paired_screen_reports_real_legs_and_resolution_uncertainty(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    calls = []

    def observe(raw, seed, **kw):
        calls.append((seed, kw["recipe"], kw["origin"]))
        return row(raw[0])

    cfg = flow.defaults("screen", state, task)
    cfg["resolution_draws"] = 32
    report = flow.execute("screen", state, task, cfg, observe, lambda: 60)
    assert report["draws"] == 4 and report["resolution"]["draws"] <= 32
    assert {r for _, r, _ in calls} >= {"learned", "zero", "resolution", "doubled"}
    assert report["learned_best_of_k"] > 0
    assert report["resolution_pass"] == (
        report["resolution"]["upper"] <= report["resolution"]["tolerance"]
    )
    assert not report["resolution_pass"]  # paired n=32 cannot resolve TV within 0.06


def test_sequential_capture_uses_new_pairs_and_copies_keep_gate_closed(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["results"]["screen"] = dict(
        complete=True,
        plausible=True,
        resolution_pass=True,
        sampler={"sampler": "categorical", "steps": 1, "constraints": {}},
    )
    cfg = flow.defaults("capture", state, task)
    draws = []

    def copying_observer(raw, seed, **kw):
        draws.append((kw["recipe"], kw["origin"]["seed"], seed))
        return state["results"]["acquire"]["training"][0]

    result = flow.execute("capture", state, task, cfg, copying_observer, lambda: 60)
    assert not result["passed"] and result["draws"] < cfg["draws"]
    learned = [(s, r) for arm, s, r in draws if arm == "learned"]
    assert learned == [(s, r) for arm, s, r in draws if arm == "zero"]
    assert result["decision"]["copy_check"]["disposition"] == "fail"


def test_real_live_and_trial_update_use_isolated_checkpoints(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["results"]["screen"] = dict(
        sampler={"sampler": "categorical", "steps": 1, "constraints": {}}
    )
    state["results"]["capture"] = {"passed": True}

    def observe(raw, seed, **kw):
        return row(raw[0])

    cfg = flow.defaults("trial", state, task)
    cfg.update(groups=4, children=4)
    report = flow.execute("trial", state, task, cfg, observe, lambda: 60)
    assert report["complete"] and report["iterations"] == 2 and report["updates"] > 0
    assert report["checkpoint"] != state["results"]["fit"]["checkpoint"]
    assert not report["trusted"] and state["live_iterations"] == 0
    assert report["metrics"][-1]["informative_groups"] > 0
    assert report["metrics"][-1]["relative_weight_change"] > 0
    state["results"]["trial"] = report
    cfg = flow.defaults("live", state, task)
    cfg.update(iterations=1, groups=4, children=4)
    live = flow.execute("live", state, task, cfg, observe, lambda: 60)
    assert live["start_checkpoint"] == state["results"]["fit"]["checkpoint"]
    assert live["iterations"] == 1


def test_smac_proposal_contains_legal_paid_recipe(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    proposal = flow.advise("fit", state, task)
    assert proposal["optimizer"] == "SMAC3" and proposal["observations"] == 0
    flow.validate("fit", state, task, proposal["settings"])


def test_screen_retries_double_precision_without_refitting(tmp_path):
    state = setup(tmp_path)
    real_fit(state, BinarySites())
    state["results"]["screen"] = dict(
        fit_checkpoint=state["results"]["fit"]["checkpoint"],
        plausible=True,
        resolution_pass=False,
        resolution={"draws": 4096},
    )
    assert flow.defaults("screen", state, BinarySites())["resolution_draws"] >= 8192


def test_cannot_declare_plateau_after_an_arbitrary_short_weak_block(tmp_path):
    state = setup(tmp_path)
    cfg = flow.defaults("fit", state, BinarySites())
    for key, bad in (("relative_tolerance", 0.99), ("patience", 1), ("block_updates", 1)):
        with pytest.raises(ValueError, match=key):
            flow.validate("fit", state, BinarySites(), {**cfg, key: bad})


def test_large_site_spaces_scale_model_capacity(tmp_path):
    state = setup(tmp_path)

    class LargeTask(Vector):
        shape = (1, 1024)

    cfg = flow.defaults("fit", state, LargeTask())
    assert cfg["width"] > 128


def test_model_groups_do_not_learn_from_sealed_control_rows(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["results"]["screen"] = dict(
        sampler={"sampler": "categorical", "steps": 1, "constraints": {}}
    )
    state["results"]["capture"] = {"passed": True}

    def observe(raw, seed, **kw):
        return {**row(raw[0]), "sealed": True}

    cfg = flow.defaults("group_probe", state, task)
    result = flow.execute("group_probe", state, task, cfg, observe, lambda: 60)
    assert not result["passed"] and result["withheld_groups"] == cfg["groups"]


def test_interrupted_second_iteration_preserves_first_actual_update(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["results"]["screen"] = dict(
        sampler={"sampler": "categorical", "steps": 1, "constraints": {}}
    )
    state["results"]["capture"] = {"passed": True}
    calls = []

    def observe(raw, seed, **kw):
        calls.append(seed)
        if len(calls) > 34:
            raise TimeoutError("physical time expired mid group")
        return row(raw[0])

    cfg = flow.defaults("live", state, task)
    cfg.update(iterations=2, children=4, groups=4)
    result = flow.execute("live", state, task, cfg, observe, lambda: 60)
    assert not result["complete"] and result["iterations"] == 1 and result["updates"] == 1
    assert (
        result["checkpoint"] != result["start_checkpoint"] and result["interrupted_iteration"] == 1
    )


def test_smac_uses_completed_trial_values_to_rank_real_alternatives(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["results"]["screen"] = dict(
        sampler={"sampler": "categorical", "steps": 1, "constraints": {}}
    )
    first = flow.advise("trial", state, task)
    for i in range(12):
        state["history"].append(
            dict(
                action="trial",
                settings={"lr": 0.00001 * 1.65**i, "radius": 0.1 + 0.075 * i},
                result=dict(scope=first["scope"], complete=True, updates=48, trial_value=1.0 * i),
            )
        )
    a = flow.advise("trial", state, task)
    for r in state["history"]:
        r["result"]["trial_value"] *= -1
    b = flow.advise("trial", state, task)
    assert a["observations"] == 12 and b["trusted"]
    assert (a["settings"]["lr"], a["settings"]["radius"]) != (
        b["settings"]["lr"],
        b["settings"]["radius"],
    )


def test_unbounded_histogram_can_pass_without_best_of_k_claim(tmp_path):
    state = setup(tmp_path)
    state["reward_bounds"] = None
    train = [dict(key=str(i), score=i % 5) for i in range(500)]
    draws = [dict(key="new" + str(i), score=i % 5, valid=True) for i in range(4096)]
    plan = flow.capture_plan(state, train, len(draws))
    outcome = flow.evaluate_plan(plan, train, draws)
    assert outcome["passed"] and outcome["record_check"]["best_of_k"] is None
    assert outcome["record_check"]["histogram"]["empirical_tv"] < 0.002
    # Out-of-reference high scores are in an explicit outer bin.
    far = [dict(r, score=10**30) for r in draws]
    outcome = flow.evaluate_plan(plan, train, far)
    assert not outcome["passed"] and outcome["record_check"]["histogram"]["empirical_tv"] > 0.7


def test_new_class_capture_preserves_diversity_guard_on_perfect_histogram(tmp_path):
    state = setup(tmp_path)
    state["contract"]["score"] = {"kind": "new_classes"}
    state["contract"]["target"] = 2
    train = [dict(key=str(i), score=i % 5) for i in range(500)]
    draws = [dict(key="onlyone", score=i % 5, valid=True) for i in range(4096)]
    plan = flow.capture_plan(state, train, len(draws))
    outcome = flow.evaluate_plan(plan, train, draws)
    assert outcome["record_check"]["histogram"]["passed"]
    assert outcome["distinct_classes"] == 1 and not outcome["passed"]


def test_preview_and_reserved_capture_use_same_retry_allowance(tmp_path):
    state = setup(tmp_path)
    train = state["results"]["acquire"]["training"]
    preview = flow.capture_plan(state, train, 2048)
    state["capture_attempts"] += 1
    state["pending"] = {"action": "capture", "revision": 0}
    assert flow.capture_plan(state, train, 2048)["alpha_at_interim"] == preview["alpha_at_interim"]


def test_preflight_rejects_powerless_panel_before_spend(tmp_path):
    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["capture_attempts"] = 10**12
    state["reward_bounds"] = None
    with pytest.raises(ValueError, match="power"):
        flow.validate("capture", state, task, {"draws": 512})


def test_corpus_concentrated_at_support_endpoint_uses_exact_histogram_cut(tmp_path):
    state = setup(tmp_path)
    state["reward_bounds"] = [-1, 4]
    training = [dict(row([1, 1, 1, 1]), key=str(i)) for i in range(16)]
    plan = flow.capture_plan(state, training, 2048)
    assert plan["histogram_edges"] == ["3/2"]
