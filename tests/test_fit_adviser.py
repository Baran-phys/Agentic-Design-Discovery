from copy import deepcopy

import pytest

smac = pytest.importorskip("smac")
from agenticdd import fit_adviser


def _fit_state():
    captures, lineage = [], []
    for i, (updates, lr, hits) in enumerate([(8, .001, 0), (16, .002, 2), (32, .004, 3)], 1):
        settings = dict(updates=updates, lr=lr, depth=2, width=64, heads=4, batch_size=16)
        checkpoint = f"fit-{i}"
        lineage.append(dict(checkpoint=checkpoint, source="train", settings=settings))
        captures.append(dict(fit_round=i, settings=dict(sampler="midpoint", steps=32),
                             arm_checkpoints={"frozen": checkpoint}, capture_trials=64,
                             by_policy={checkpoint: dict(rate=hits / 64)}, source_rate=.125,
                             baseline_rate=0., zero_rate=2 / 64))
    return dict(iterations=0, contract=dict(seed=52, source_tolerance=.05,
                              terminal_utility=dict(arm="frozen", target=166)),
                arms={"frozen": dict(fit_lineage=lineage)}, capture=captures)


def test_suggest_tells_real_smac_graded_failed_captures_and_preserves_receipts(monkeypatch):
    seen = []
    tell = smac.AlgorithmConfigurationFacade.tell
    def observe(self, trial, value, **kw):
        seen.append((trial.seed, value.cost))
        return tell(self, trial, value, **kw)
    monkeypatch.setattr(smac.AlgorithmConfigurationFacade, "tell", observe)
    state = _fit_state()
    before = deepcopy(state)
    proposal = fit_adviser.suggest(state, 40)
    assert [cost for _, cost in seen] == [5, 3, 2]
    assert state == before
    assert proposal == fit_adviser.suggest(deepcopy(state), 40)
    prior = state["arms"]["frozen"]["fit_lineage"][-1]["settings"]
    assert 1 <= proposal["updates"] <= 40 and 0 < proposal["lr"] <= 1
    assert proposal != prior
    assert {k: v for k, v in proposal.items() if k not in ("lr", "updates")} == {
        k: v for k, v in prior.items() if k not in ("lr", "updates")}


def test_suggest_accepts_single_affordable_update_and_changes_previous_recipe():
    state = _fit_state()
    prior = state["arms"]["frozen"]["fit_lineage"][-1]["settings"]
    prior["updates"] = 1
    result = fit_adviser.suggest(state, 1)
    assert result["updates"] == 1 and result["lr"] != prior["lr"]
    with pytest.raises(ValueError):
        fit_adviser.suggest(state, 0)


def test_other_sampler_and_unmatched_checkpoint_are_not_told(monkeypatch):
    state = _fit_state()
    state["capture"][0]["settings"]["steps"] = 1
    state["capture"][1]["arm_checkpoints"]["frozen"] = "post-nft"
    seen = []
    tell = smac.AlgorithmConfigurationFacade.tell
    def observe(self, trial, value, **kw):
        seen.append(value.cost)
        return tell(self, trial, value, **kw)
    monkeypatch.setattr(smac.AlgorithmConfigurationFacade, "tell", observe)
    fit_adviser.suggest(state, 100)
    assert len(seen) == 1


def test_reversing_failed_trial_outcomes_changes_the_smac_challenger():
    state = _fit_state()
    proposal = fit_adviser.suggest(state, 40)
    for i, panel in enumerate(state["capture"]):
        panel["by_policy"][panel["arm_checkpoints"]["frozen"]]["rate"] = (3 - i) / 64
    assert fit_adviser.suggest(state, 40) != proposal


def test_small_positive_learning_rate_stays_within_registered_relative_scale():
    state = _fit_state()
    for entry in state["arms"]["frozen"]["fit_lineage"]:
        entry["settings"]["lr"] *= 1e-27
    rate = fit_adviser.suggest(state, 1)["lr"]
    assert 1e-31 <= rate <= 1e-29


def test_multiple_identical_failures_still_propose_new_recipes_at_the_one_update_cap():
    state = _fit_state()
    lineage = state["arms"]["frozen"]["fit_lineage"]
    previous_rates = set()
    for _ in range(6):
        recipe = fit_adviser.suggest(state, 1)
        assert recipe["updates"] == 1 and recipe["lr"] not in previous_rates
        previous_rates.add(recipe["lr"])
        checkpoint = f"fit-{len(lineage)+1}"
        lineage.append(dict(checkpoint=checkpoint, source="train", settings=recipe))
        panel = deepcopy(state["capture"][-1])
        panel.update(fit_round=len(lineage), arm_checkpoints={"frozen": checkpoint},
                     by_policy={checkpoint: dict(rate=0.)})
        state["capture"].append(panel)


def test_post_live_frozen_governor_uses_actual_nft_fit_and_capture_outcomes(monkeypatch):
    state = _fit_state()
    state["iterations"] = 1
    state["arms"]["nft"] = deepcopy(state["arms"]["frozen"])
    for i, fit in enumerate(state["arms"]["nft"]["fit_lineage"], 1):
        fit["settings"]["batch_size"] = 8
        fit["checkpoint"] = f"nft-{i}"
        panel = state["capture"][i - 1]
        panel["arm_checkpoints"]["nft"] = fit["checkpoint"]
        panel["by_policy"][fit["checkpoint"]] = dict(rate=1 / 64)
    seen = []
    tell = smac.AlgorithmConfigurationFacade.tell
    def observe(self, trial, value, **kw):
        seen.append(value.cost)
        return tell(self, trial, value, **kw)
    monkeypatch.setattr(smac.AlgorithmConfigurationFacade, "tell", observe)
    result = fit_adviser.suggest(state, 40)
    assert result["batch_size"] == 8 and seen == [4, 4, 4]


@pytest.mark.parametrize("source,tolerance,zero,baseline", [
    (0., .05, 0., 0.), (.5, .25, 0., 0.), (.125, .05, .03125, 0.),
    (1., 0., 15/16, 0.), (.5, .25, 1., 0.), (.5, .1, .2, 1/3),
])
def test_shortfall_agrees_with_host_gate_for_every_hit_count(source, tolerance, zero, baseline):
    from agenticdd.stages import capture_decision
    for n in (3, 10, 64):
        feasible = [k for k in range(n + 1)
                    if capture_decision(source, k / n, max(zero, baseline), tolerance)["passed"]]
        required = min(feasible, default=n + 1)
        for hits in range(n + 1):
            panel = dict(capture_trials=n, arm_checkpoints={"nft":"fit"},
                         by_policy={"fit":{"rate": hits/n}}, source_rate=source,
                         zero_rate=zero, baseline_rate=baseline)
            assert fit_adviser._shortfall(panel, "nft", tolerance) == required - hits


def test_repeated_smac_collision_uses_bounded_fresh_exploration(monkeypatch):
    from types import SimpleNamespace
    state = _fit_state()
    state["arms"]["frozen"]["fit_lineage"][0]["settings"]["updates"] = 1
    calls = []
    def repeat(self):
        calls.append(True)
        if len(calls) > 24:
            pytest.fail("The adviser requested the same effective fit indefinitely")
        return SimpleNamespace(config=dict(updates=1, log10_lr=-3.0))
    monkeypatch.setattr(smac.AlgorithmConfigurationFacade, "ask", repeat)
    proposal = fit_adviser.suggest(state, 1)
    assert 0 < len(calls) <= 24
    assert proposal["updates"] == 1 and proposal["lr"] != .001
