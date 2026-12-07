"""Timed supervised trajectories and held-out selection on independent optimizer runs."""

import math
import time

import pytest
import torch

from agenticdd.core import field, flow
from test_core_flow import BinarySites, Vector, setup


def test_time_floor_uses_the_signed_arm_clock_and_only_the_initial_fit():
    from agenticdd.sampling.fit import active_floor

    state = {
        "contract": {"budget": {"wall_seconds": 4800}},
        "profile": {"fit_active_min_seconds": 300, "fit_active_share_min": 0.1},
    }
    assert active_floor(state, refit=False) == 480
    state["contract"]["budget"]["wall_seconds"] = 1200
    assert active_floor(state, refit=False) == 300
    assert active_floor(state, refit=True) == 0


def test_run_cluster_se_accounts_for_unequal_root_sizes():
    from agenticdd.sampling.fit import clustered_loss

    mean, se = clustered_loss([1, 1, 1, 3], [4, 4, 4, 5])
    assert (mean, se) == pytest.approx((1.5, 0.75))
    # Treating these four observations independently would give SE=0.5.
    with pytest.raises(ValueError, match="two.*run"):
        clustered_loss([1, 2], [4, 4])


def test_checkpoint_uses_best_validation_se_and_complete_paired_gains():
    from agenticdd.sampling.fit import eligible_checkpoints, select_checkpoint

    def candidate(key, updates, val, se):
        return dict(
            checkpoint=key, updates=updates, validation_loss=val, validation_se=se
        )

    a, b, c, d = (
        candidate("a", 9, 0.5, 0.1),
        candidate("b", 6, 0.6, 0.001),
        candidate("c", 2, 0.61, 10),
        candidate("d", 3, 0.6, 1),
    )
    candidates = eligible_checkpoints([a, b, c, d])
    assert [r["checkpoint"] for r in candidates] == ["a", "b", "d"]
    assert select_checkpoint(candidates, {"a": 0.2, "b": 1.0, "d": 1.0}) == d
    assert select_checkpoint(candidates, {"a": 0.2, "b": 0.2, "d": 0.2}) == a
    with pytest.raises(ValueError, match="candidate"):
        select_checkpoint(candidates, {"a": 0.2, "b": 1.0})
    with pytest.raises(ValueError, match="finite"):
        select_checkpoint(candidates, {"a": math.nan, "b": 1.0, "d": 1.0})


def timed_state(tmp_path):
    state = setup(tmp_path)
    state["contract"].update(discovery_protocol=5, budget={"wall_seconds": 4800})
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
        fit_active_min_seconds=0.8,
        fit_active_share_min=0.0,
    )
    source = state["results"]["acquire"]
    source["training"] = source["training"][:12]
    for i, row in enumerate(source["holdout"]):
        row["root"] = i // 2
    return state


@pytest.mark.parametrize(
    "task,model",
    [
        (BinarySites(), "ordered"),
        (BinarySites(), "sequence_attention"),
        (Vector(), "ordered"),
    ],
)
def test_fit_measures_only_optimizer_work_and_retains_short_and_long_weights(
    tmp_path, monkeypatch, task, model
):
    from agenticdd.sampling import fit

    torch.set_num_threads(1)
    state = timed_state(tmp_path)
    clock = [0.0]
    old_loss = field.loss
    old_validation = fit.HeldOutPaths.evaluate

    def train_loss(*args):
        clock[0] += 0.1
        return old_loss(*args)

    def heldout(*args):
        clock[0] += 12.0
        return old_validation(*args)

    monkeypatch.setattr(fit, "synchronized_now", lambda device: clock[0])
    monkeypatch.setattr(field, "loss", train_loss)
    monkeypatch.setattr(fit.HeldOutPaths, "evaluate", heldout)
    cfg = {**flow.defaults("fit", state, task), "model": model}
    deadline = time.monotonic() + 10
    result = flow.execute(
        "fit", state, task, cfg, None, lambda: deadline - time.monotonic()
    )

    assert result["complete"] and result["plateau"]
    assert result["active_optimizer_seconds"] == pytest.approx(result["updates"] * 0.1)
    assert result["short_checkpoint"]["updates"] == cfg["updates"]
    assert result["short_checkpoint"]["active_seconds"] < 0.8
    assert set(r["target_active_seconds"] for r in result["timed_checkpoints"]) >= {
        0.8,
        0.9,
        1.0,
    }
    assert result["selection_candidates"]
    for row in result["selection_candidates"]:
        assert row["active_seconds"] >= 0.8 and row["validation_se"] >= 0
        assert field.load(tmp_path, row["checkpoint"])
    assert result["validation_roots"] == 2 and result["device"] == "cpu"
    assert result["peak_cuda_bytes"] == 0


def test_expired_before_time_floor_preserves_partial_work_without_selection(
    tmp_path, monkeypatch
):

    state, task = timed_state(tmp_path), BinarySites()
    state["profile"]["fit_active_min_seconds"] = 300
    calls = [0]
    old = field.loss

    def train_loss(*args):
        calls[0] += 1
        return old(*args)

    monkeypatch.setattr(field, "loss", train_loss)
    result = flow.execute(
        "fit",
        state,
        task,
        flow.defaults("fit", state, task),
        None,
        lambda: float(calls[0] < 6),
    )
    assert result["updates"] == 6 and not result["complete"]
    assert result["selection_candidates"] == [] and result["checkpoint"] is None
    assert result["short_checkpoint"]["updates"] == 4


def test_replayed_heldout_path_losses_agree_with_shipped_cfm_objective(tmp_path):
    from agenticdd.sampling.fit import HeldOutPaths

    torch.set_num_threads(1)
    for task in (BinarySites(), Vector()):
        state = timed_state(tmp_path)
        held = state["results"]["acquire"]["holdout"]
        cfg = flow.defaults("fit", state, task)
        arch = field.architecture(task, cfg)
        model = field.make_field(arch, "cpu", 137)
        optimizer = field.Policy._optimizer(model, cfg["lr"], "supervised")
        blob = field.pack(arch, model, model, optimizer)
        actual, _ = HeldOutPaths(task, held, 777, "cpu").evaluate(model)
        reference = field.Policy("cpu").validation_loss(
            task, blob, [r["object"] for r in held], 777
        )
        assert actual == pytest.approx(reference, rel=1e-6)


def test_fit_records_device_from_trained_tensors_and_cuda_update_count(tmp_path):
    torch.set_num_threads(1)
    state, task = timed_state(tmp_path), BinarySites()
    state["profile"]["fit_active_min_seconds"] = 0.001
    result = flow.execute(
        "fit", state, task, flow.defaults("fit", state, task), None, lambda: 10.0
    )
    assert result["complete"] and result["updates"] > 0
    assert result["optimizer_device"] == "cpu"
    assert result["cuda_updates"] == 0
    assert result["active_seconds_per_update"] > 0
    assert result["training_tensor_shape"][0] == 12
