"""Distributional capture measures the corpus used by the last supervised fit."""

import pytest

from agenticdd import capture_statistics, stages
from test_discovery_cycle import FIT, IntegerPolicy, IntegerProblem, specification


class Store:
    def get(self, checkpoint):
        return checkpoint

    def put(self, checkpoint):
        return checkpoint


def row(key, score):
    return dict(valid=True, key=key, score=score, object=score, witness={"score": score})


def test_later_promotion_does_not_change_fitted_scores_weights_or_copy_classes():
    task = IntegerProblem()
    policy = IntegerPolicy()
    # Two equal rows carried double weight in the original fit.
    original = [row("low", 1), row("low", 1), row("high", 9)]
    state = dict(
        contract=specification(discovery_protocol=2),
        data={"train": original},
        fits=0,
        iterations=0,
        arms={},
        setup_cost=0,
    )
    stages.fit(state, task, policy, Store(), FIT, False)
    stages.fit(state, task, policy, Store(), FIT, True)
    state["iterations"] = 1
    arm = state["arms"]["nft"]
    # A different representative of a class already in the original corpus
    # will give that class a third row and a distinct score at refit.
    arm["promoted"]["low"] = row("low", 4)
    stages.fit(state, task, policy, Store(), FIT, True)
    assert (1, 1, 9, 4) in policy.fits
    arm["promoted"]["low"] = row("low", 99)
    arm["promoted"]["unused"] = row("unused", 120)
    fitted = capture_statistics.training_rows(state, arm)
    assert [(r["key"], r["score"]) for r in fitted] == [
        ("low", 1),
        ("low", 1),
        ("high", 9),
        ("low", 4),
    ]
    assert capture_statistics.training_rows(state, state["arms"]["frozen"]) == original
    assert [
        r["score"] for r in capture_statistics.training_rows(state, state["arms"]["shuffled"])
    ] == [1, 1, 9]
    stages.fit(state, task, policy, Store(), FIT, True)
    assert [r["score"] for r in capture_statistics.training_rows(state, arm)] == [1, 1, 9, 99, 120]


def test_older_v2_fitted_promotions_use_identifiable_reference_or_fail_closed():
    original = [row("original", 1)]
    old_promotion = row("same-class", 2)
    arm = dict(
        checkpoint="fit",
        trained_keys=["same-class"],
        promoted={"same-class": old_promotion},
        fit_lineage=[
            {"source": "train+own_archive", "checkpoint": "fit", "added_keys": ["same-class"]}
        ],
    )
    state = dict(
        contract=specification(discovery_protocol=2),
        fits=2,
        data={"train": original},
        arms={"nft": arm},
        history=[dict(action="refit", outcome="capture")],
        capture=[],
    )
    # Nothing could have changed the promotion after this committed refit.
    assert capture_statistics.training_rows(state, arm)[-1]["score"] == 2
    state["history"].append(dict(action="search", outcome="search"))
    with pytest.raises(ValueError, match="fitted promotion"):
        capture_statistics.training_rows(state, arm)
    state["history"].insert(1, dict(action="capture", outcome="search"))
    state["capture"] = [
        dict(
            fit_round=2,
            arm_checkpoints={"nft": "fit"},
            distribution_by_arm={
                "nft": {
                    "registration": {
                        "reference_hash": capture_statistics.reference_hash(
                            original + [old_promotion]
                        )
                    }
                }
            },
        )
    ]
    assert capture_statistics.training_rows(state, arm)[-1]["score"] == 2
    arm["promoted"]["same-class"] = row("same-class", 3)
    with pytest.raises(ValueError, match="fitted promotion"):
        capture_statistics.training_rows(state, arm)
    assert capture_statistics.training_rows(state, dict(trained_keys=[])) == original


def test_v2_capture_displays_and_novelty_gate_are_independent_of_sealed_rows(tmp_path, monkeypatch):
    from agenticdd import cycle
    from test_discovery_b_integration import create_case
    from test_discovery_cycle import CAPTURE, example_data, step

    class TwoNovelClasses(IntegerPolicy):
        def sample(
            self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False
        ):
            return 0 if zero else (19 if seed % 2 else 30)

    monkeypatch.setattr(cycle.secrets, "token_hex", lambda n: "ab" * n)
    data = example_data()
    panels = []
    for name in ("sealed-one", "sealed-two"):
        if name == "sealed-two":
            data["reference"] = [{"root": "r1", "object": 31}, {"root": "r2", "object": 199}]
        root = tmp_path / name
        _, advance, _ = create_case(
            root,
            "new_classes",
            100,
            policy=TwoNovelClasses(),
            data=data,
            discovery_protocol=2,
            capture_score=17,
            quality_bar=18,
            capture_trials=100,
            source_tolerance=0.20,
            baseline_trials=2,
            cheap_trials=1,
        )
        for action, cfg in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
            step(root, advance, action, cfg)
        panels.append(cycle.evidence(root)["capture"][0])
    for panel in panels:
        d = panel["distribution_by_arm"]["nft"]
        assert d["distinct_classes"] == 2 and d["passed"]
        assert d["diagnostics"]["metric_space"] == "verified_reward"
        assert panel["source_rate"] == 0.5
    for field in ("zero_diagnostics", "baseline_diagnostics", "by_policy", "distribution_by_arm"):
        assert panels[0][field] == panels[1][field]


def test_smac_only_reuses_losses_against_the_current_fitted_corpus(monkeypatch):
    import smac
    from test_fit_adviser import _fit_state
    from agenticdd import fit_adviser

    state = _fit_state()
    for i, panel in enumerate(state["capture"]):
        panel["distribution_by_arm"] = {
            "frozen": {
                "shortfall": i,
                "registration": {"reference_hash": "old" if i == 0 else "current"},
            }
        }
    told = []
    original = smac.AlgorithmConfigurationFacade.tell

    def observe(optimizer, trial, value, **kw):
        told.append(value.cost)
        return original(optimizer, trial, value, **kw)

    monkeypatch.setattr(smac.AlgorithmConfigurationFacade, "tell", observe)
    fit_adviser.suggest(state, 40)
    assert told == [1, 2]
