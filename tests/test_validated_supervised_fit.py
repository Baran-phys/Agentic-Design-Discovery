"""Public-source validation governs paid capture for protocol 3."""

import math
import pytest


def source_state():
    def row(root, key):
        return dict(
            root=root, key=key, object=key, score=len(key), valid=True, witness=key
        )

    return dict(
        contract=dict(
            discovery_protocol=3,
            seed=2,
            costs={"fit_update": 4},
            fit_validation={
                "fraction": 0.4,
                "block_updates": 4,
                "patience": 2,
                "relative_tolerance": 0.001,
                "validation_unit": 3,
            },
        ),
        data=dict(
            train=[
                row(r, k)
                for r, k in (
                    ("x", "a"),
                    ("x", "b"),
                    ("y", "a"),
                    ("z", "c"),
                    ("w", "d"),
                    ("p", "e"),
                    ("q", "f"),
                )
            ],
            reference=[row("sealed", "private")],
        ),
        fits=0,
        iterations=0,
        arms={},
    )


def test_validation_keeps_root_and_equivalence_components_together():
    from agenticdd import training_validation as tv

    s = source_state()
    tv.bind(s)
    held = tv.heldout_rows(s)
    train = tv.source_rows(s)
    assert held and train
    assert {r["root"] for r in held}.isdisjoint(r["root"] for r in train)
    assert {r["key"] for r in held}.isdisjoint(r["key"] for r in train)
    assert sorted(r["root"] for r in held + train) == sorted(
        r["root"] for r in s["data"]["train"]
    )
    assert "private" not in {r["key"] for r in held + train}
    s2 = source_state()
    s2["data"]["train"].reverse()
    tv.bind(s2)
    assert s["training_validation"] == s2["training_validation"]
    s2["data"]["train"] = s2["data"]["train"][:1]
    with pytest.raises(ValueError, match="independent"):
        tv.bind(s2)


class ScriptPolicy:
    def __init__(self, losses):
        self.losses = losses
        self.training = []
        self.validation = []

    def fit(self, task, objects, settings, seed, previous=None):
        self.training.append((list(objects), settings["updates"], seed))
        return str(int(previous or 0) + settings["updates"])

    def validation_loss(self, task, checkpoint, objects, seed):
        self.validation.append((list(objects), seed))
        return self.losses[int(checkpoint)]


class Store(dict):
    def put(self, value):
        self[value] = value
        return value


def test_plateau_restores_best_weights_and_moments_and_charges_only_performed_work():
    from agenticdd import training_validation as tv

    s = source_state()
    tv.bind(s)
    store = Store()
    policy = ScriptPolicy({4: 2.0, 8: 1.0, 12: 1.2, 16: 1.3, 20: 9.0})
    budget = tv.quote(s, 20)
    fit = tv.train_blocks(
        s, None, policy, store, {"updates": 20}, tv.source_rows(s), "nft"
    )
    assert (
        fit["qualified"] and fit["checkpoint"] == "8" and fit["last_checkpoint"] == "16"
    )
    assert fit["updates"] == 16 and [x["loss"] for x in fit["trace"]] == [
        2.0,
        1.0,
        1.2,
        1.3,
    ]
    assert len({seed for _, seed in policy.validation}) == 1
    assert len({seed for _, _, seed in policy.training}) == len(policy.training)
    assert (
        budget
        >= fit["cost"]
        == 16 * 4 + 4 * 3 * math.ceil(len(tv.heldout_rows(s)) / tv.VALIDATION_BATCH)
    )
    assert {obj for objs, _ in policy.validation for obj in objs}.isdisjoint(
        obj for objs, _, _ in policy.training for obj in objs
    )
    with pytest.raises(ValueError, match="minimum"):
        tv.check_recipe(s, {"updates": 1})


def test_exhausted_block_requires_continuation_until_plateau():
    from agenticdd import training_validation as tv

    s = source_state()
    tv.bind(s)
    store = Store()
    policy = ScriptPolicy({4: 2.0, 8: 1.0, 12: 0.8, 16: 0.9, 20: 0.85})
    result = tv.train_blocks(
        s, None, policy, store, {"updates": 8}, tv.source_rows(s), "nft"
    )
    assert not result["qualified"] and result["checkpoint"] == "8"
    nxt = tv.train_blocks(
        s,
        None,
        policy,
        store,
        {"updates": 12},
        tv.source_rows(s),
        "nft",
        progress=result,
    )
    assert nxt["qualified"] and nxt["checkpoint"] == "12"
    assert nxt["updates"] == 12 and nxt["total_updates"] == 20


@pytest.mark.parametrize("categorical", [True, False])
def test_real_heldout_path_is_replayable_and_leaves_optimizer_untouched(categorical):
    from agenticdd.policy import FlowPolicy
    from agenticdd import problems
    from test_categorical_discovery_policy import TwoSite

    if categorical:
        task, train, held = TwoSite(), [(0, 1), (1, 2)], [(1, 0), (0, 2)]
    else:
        task = problems.get_task(
            {"name": "sign-determinant", "order": 2, "equivalence": "labelled"}
        )
        train = [{"matrix": [[1, -1], [1, 1]]}]
        held = [{"matrix": [[-1, 1], [1, 1]]}]
    policy = FlowPolicy.for_task(task)
    cfg = dict(updates=2, batch_size=4, width=8, depth=1, lr=0.002)
    ck = policy.fit(task, train, cfg, 31)
    loss = policy.validation_loss(task, ck, held, 19)
    assert math.isfinite(loss) and loss >= 0
    assert FlowPolicy.for_task(task).validation_loss(task, ck, held, 19) == loss
    assert policy.fit(task, train, cfg, 22, previous=ck) == FlowPolicy.for_task(
        task
    ).fit(task, train, cfg, 22, previous=ck)


def test_stage_enforces_continuation_and_keeps_fitted_reference_and_public_traces():
    from agenticdd import stages, training_validation as tv

    s = source_state()
    s.update(setup_cost=0, baseline={"rows": []}, certificates=[], capture=[])
    tv.bind(s)
    store = Store()
    backend = ScriptPolicy({4: 2.0, 8: 1.0, 12: 0.8, 16: 0.9, 20: 0.85})
    recipe = {"updates": 8}
    first_cost = stages.fit(s, None, backend, store, recipe, False)
    assert s["phase"] == "refit" and s["validation_extension"]["initial"]
    assert s["last_fit_validation"]["nft"]["updates"] == 8 and first_cost == 38
    assert len(backend.training) == 2  # one physical fit is shared at initialization
    stages.fit(s, None, backend, store, recipe, True)
    assert s["phase"] == "refit"
    stages.fit(s, None, backend, store, recipe, True)
    assert s["phase"] == "capture" and not s.get("validation_extension")
    assert set(a["checkpoint"] for a in s["arms"].values()) == {"12"}
    original = tv.source_rows(s)
    assert s["arms"]["nft"]["fit_lineage"][-1]["fitted_scores"] == [
        [r["key"], r["score"]] for r in original
    ]
    assert set(s["arms"]["nft"]["archive"]) == {r["key"] for r in original}


def test_recovery_adviser_has_substantive_minimum():
    from agenticdd import fit_adviser
    from test_fit_adviser import _fit_state

    state = _fit_state()
    state["contract"]["terminal_utility"]["arm"] = "nft"
    state["arms"]["nft"] = state["arms"].pop("frozen")
    for panel in state["capture"]:
        panel["arm_checkpoints"]["nft"] = panel["arm_checkpoints"].pop("frozen")
    state["contract"].update(
        discovery_protocol=3, fit_validation={"block_updates": 4, "patience": 2}
    )
    with pytest.raises(ValueError, match="minimum"):
        fit_adviser.suggest(state, 7)
    assert fit_adviser.suggest(state, 8)["updates"] == 8


def test_budget_review_can_precede_first_capture(monkeypatch):
    from agenticdd import capture_recovery as recovery

    state = source_state()
    state["contract"]["budget"] = 100
    state.update(
        spent=80,
        phase="refit",
        revision=3,
        capture=[],
        contract_hash="c",
        data_hash="d",
        last_fit_validation={"nft": {"best_loss": 0.3}},
    )
    monkeypatch.setattr(recovery.cycle, "_save", lambda db, s: None)
    result = recovery.hold_for_review(None, state, 30)
    info = result["budget_review"]
    assert info["minimum_additional_units"] == 10
    assert (
        info["last_capture"] is None
        and info["last_fit_validation"] == state["last_fit_validation"]
    )
    assert (
        state["phase"] == "awaiting_budget_review" and info["resume_phase"] == "refit"
    )
