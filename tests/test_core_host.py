"""Public protocol 4 host, admission and immutable state regression tests."""

import json

import pytest

from agenticdd.__main__ import main


def brief(order=5):
    return {
        "discovery_protocol": 4,
        "design_type": {
            "name": "sign-determinant",
            "order": order,
            "equivalence": "signed-rows",
        },
        "verifier": {"name": "integer-sign-determinant-v1"},
        "score": {"direction": "maximize", "bounds": [-1, 100000], "invalid": -1},
        "constraints": {"sign_entries": True},
        "target": 48,
        "budget": {"wall_seconds": 3600, "cpu_count": 1, "gpu_count": 0},
    }


def create(tmp_path, capsys, *, extra=(), order=5):
    config, root = tmp_path / "brief.json", tmp_path / "campaign"
    config.write_text(json.dumps(brief(order)))
    main(["create", str(root), "--contract", str(config), "--development", *extra])
    return root, json.loads(capsys.readouterr().out)


def test_create_without_spending_and_preview_without_mutation(tmp_path, capsys):
    root, result = create(tmp_path, capsys, extra=["--no-llm", "--qualification"])
    assert result["revision"] == 0
    assert result["draws"] == 0
    assert result["mode"] == "qualification"
    assert result["actions"] == ["enumerate"]
    with pytest.raises(ValueError, match="stage"):
        main(["discovery", "step", str(root), "live", "--revision", "0"])
    main(["discovery", "inspect", str(root)])
    state = json.loads(capsys.readouterr().out)
    assert (state["revision"], state["draws"]) == (0, 0)
    assert state["floors"]["fit_updates"]["bound"] == 5000


def test_marvin_attaches_before_source_and_no_implicit_fallback(tmp_path, capsys):
    root, result = create(tmp_path, capsys, extra=["--model", "external-qa"], order=7)
    assert result["draws"] == 0 and result["driver"] == "marvin"
    main(["request", str(root)])
    packet = json.loads(capsys.readouterr().out)
    assert "advance_discovery" in json.dumps(packet)
    assert (root / "host/session.json").is_file()


def test_signed_fields_and_profile_are_independent(tmp_path):
    from agenticdd.core.profile import mathematical_payload, validate_contract

    c = brief()
    assert set(mathematical_payload(c)) == {
        "design_type",
        "verifier",
        "score",
        "constraints",
        "target",
        "budget",
    }
    assert validate_contract(c) == c
    with pytest.raises(ValueError):
        validate_contract(dict(c, capture_trials=8))
    with pytest.raises(ValueError):
        validate_contract(dict(c, budget=dict(c["budget"], wall_seconds=-1)))


def test_confirmation_exception_and_escalation_survive_revisions():
    from agenticdd.core.runtime import check_capture_purchase

    state = {
        "results": {
            "screen": {"inactive": True, "plausible": True, "resolution_pass": True}
        },
        "strategy": "recipe-a",
        "blocked": [],
        "exceptions": [],
        "driver": "marvin",
    }
    with pytest.raises(ValueError, match="activity"):
        check_capture_purchase(state, {})
    check_capture_purchase(
        state, {"exception_reason": "No evidence rules out a matching reward law"}
    )
    state["exceptions"].append("recipe-a")
    with pytest.raises(ValueError, match="exception"):
        check_capture_purchase(state, {"exception_reason": "try again"})
    state["blocked"].append("recipe-a")
    with pytest.raises(ValueError, match="escalation"):
        check_capture_purchase(state, {"exception_reason": "try again"})


def test_yields_use_past_cutoff_and_distinct_objects(tmp_path):
    import sqlite3
    from agenticdd.core import ledger

    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    for i, score in enumerate([1, 2, 3, 4, 4, 8, 0, 0]):
        row = dict(
            key=str(score),
            score=score,
            valid=True,
            object={"v": score},
            stage="acquire",
            recipe="OnePlusOne",
            sealed=False,
            origin={},
            raw_valid=True,
        )
        ledger.append(db, row, batch_start=True)
    stats = ledger.yields(db, [0, 10], 8)[0]
    assert stats["draws"] == 8
    assert stats["top_entries"] == 5
    assert stats["best_of_k"] == 8
    assert stats["complete_blocks"] == 1
    assert stats["yield_cs"][0] <= 5 / 8 <= stats["yield_cs"][1]


def test_two_bad_panels_block_third_but_pass_wins():
    from agenticdd.core.runtime import settle_capture

    s = dict(
        strategy="base", blocked=[], failures={}, phase="capture", capture_attempts=0
    )
    for distance in [0.59, 0.72]:
        settle_capture(s, dict(passed=False, distance=distance, margin=0.12))
    assert "base" in s["blocked"] and s["phase"] == "escalate"
    s["strategy"] = "changed"
    settle_capture(s, dict(passed=True, distance=0.7, margin=0.12))
    assert s["phase"] == "group_probe"


def test_replay_recomputes_raw_origin_and_does_not_trust_stored_changes(
    tmp_path, capsys
):
    import sqlite3
    from agenticdd.core import runtime

    config = brief(2)
    config["target"] = 2
    root = tmp_path / "replay"
    runtime.create(root, config, development=True, driver="deterministic")
    runtime.advance(root, "enumerate", {}, 0)
    cert = runtime.verify(root, 0)
    assert cert["stage"] == "enumerate" and cert["raw_valid"]
    with sqlite3.connect(root / runtime.DATABASE) as db:
        ident, packet = db.execute(
            "select id, packet from certificates limit 1"
        ).fetchone()
        damaged = json.loads(packet)
        damaged["raw_valid"] = False
        db.execute(
            "update certificates set packet=? where id=?", (json.dumps(damaged), ident)
        )
    with pytest.raises(ValueError, match="replay"):
        runtime.verify(root, 0)


def test_partial_live_iterations_are_counted_before_budget_review():
    from agenticdd.core.runtime import _transition

    s = {"live_iterations": 100, "results": {}}
    _transition(
        s,
        "live",
        {},
        {"complete": False, "iterations": 7, "reason": "time_budget"},
        "live",
    )
    assert s["live_iterations"] == 107 and s["phase"] == "budget_review"


def test_unbounded_score_reports_yield_without_a_best_of_k_confidence_bound():
    import sqlite3
    from agenticdd.core import ledger
    from agenticdd.core.profile import validate_contract

    c = brief()
    del c["score"]["bounds"]
    validate_contract(c)
    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    for i in range(8):
        ledger.append(
            db,
            dict(
                stage="pilot",
                recipe="chance",
                valid=True,
                key=str(i),
                object=i,
                sealed=False,
                score=i,
            ),
            batch_start=(i == 0),
        )
    stream = ledger.yields(db, None, 8)[0]
    assert stream["best_of_k"] == 7 and stream["best_of_k_cs"] is None
    assert stream["yield_cs"] is not None


def test_repeated_screen_can_increase_precision_without_retraining():
    from agenticdd.core.runtime import _transition

    s = {"phase": "screen", "results": {}}
    _transition(
        s,
        "screen",
        {},
        dict(complete=True, plausible=True, resolution_pass=False),
        "screen",
    )
    assert s["phase"] == "screen"


def test_invalid_waiver_cannot_reduce_floor(tmp_path, capsys):
    from agenticdd.core import runtime

    root, r = create(tmp_path, capsys, extra=["--no-llm"])
    with pytest.raises(ValueError):
        runtime.waive(
            root,
            dict(
                campaign=r["campaign"],
                profile_digest=r["profile_digest"],
                floor="fit_updates",
                bound=8,
                reason="cheaper",
                scope="campaign",
            ),
            "forged",
            0,
        )
    assert runtime.inspect(root)["floors"]["fit_updates"]["bound"] == 5000


def test_operator_waiver_is_scoped_signed_and_visible(tmp_path, capsys, monkeypatch):
    import subprocess
    from agenticdd.contract import encoded
    from agenticdd.core import runtime

    root, r = create(tmp_path, capsys, extra=["--no-llm"])
    key = tmp_path / "operator"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True
    )
    trusted = tmp_path / "trusted"
    trusted.write_text("operator " + key.with_suffix(".pub").read_text())
    monkeypatch.setenv("AGENTICDD_OPERATOR_ALLOWED_SIGNERS", str(trusted))
    packet = dict(
        campaign=r["campaign"],
        profile_digest=r["profile_digest"],
        floor="fit_updates",
        bound=42,
        reason="enumerable oracle only",
        scope="campaign",
    )
    file = tmp_path / "waiver"
    file.write_bytes(encoded(packet))
    subprocess.run(
        [
            "ssh-keygen",
            "-Y",
            "sign",
            "-n",
            "agenticdd-operator-waiver-v4",
            "-f",
            str(key),
            str(file),
        ],
        check=True,
    )
    sig = file.with_suffix(".sig").read_text()
    out = runtime.waive(root, packet, sig, 0)
    assert out["floors"]["fit_updates"]["bound"] == 42
    assert out["floors"]["fit_updates"]["registered_bound"] == 5000
    with pytest.raises(ValueError):
        runtime.waive(root, dict(packet, bound=1), sig, 1)


def test_periodic_refit_never_reuses_previous_clearance():
    from agenticdd.core.runtime import _transition, actions

    s = dict(
        phase="live",
        profile={"refit_interval": 250, "live_iterations": 1000},
        mode="qualification",
        live_iterations=249,
        pending=None,
    )
    _transition(s, "live", {}, dict(complete=True, iterations=1), "live")
    assert s["phase"] == "refit" and "live" not in actions(s)


def test_zero_spend_gate_rejects_repeated_codec_revision(tmp_path, capsys):
    from agenticdd.core import runtime

    root, r = create(tmp_path, capsys, extra=["--no-llm"], order=7)
    with pytest.raises(ValueError, match="different"):
        runtime.preview(root, "codec", {"name": "native"}, 0)
    assert runtime.inspect(root)["draws"] == 0


def test_resume_before_stage_completion_keeps_partial_cpu_unknown(tmp_path, capsys):
    from agenticdd.core import runtime
    import sqlite3
    import time

    root, r = create(tmp_path, capsys, extra=["--no-llm"])
    with sqlite3.connect(root / runtime.DATABASE) as db:
        state = runtime._read(db)
        state["pending"] = dict(started=time.time() - 0.1, action="enumerate")
        runtime._save(db, state)
    out = runtime.recover(root, 0)
    assert out["phase"] == "interrupted" and not out["actions"]
    assert out["measured_seconds"]["cpu_complete"] is False


def test_public_target_receipt_binds_novelty_and_origin(tmp_path):
    from agenticdd.core import runtime

    root = tmp_path / "target"
    c = brief(2)
    c["target"] = 2
    runtime.create(root, c, development=True, driver="deterministic")
    result = runtime.advance(root, "enumerate", {}, 0)
    assert result["phase"] == "target_reached"
    cert = runtime.verify(root, 0)
    assert cert["novelty"]["in_prior"] is False
    assert cert["novelty"]["in_fitted_corpus"] is False
    assert result["best_by_stage"]["enumerate"]["score"] == 2
    assert result["results"]["enumerate"]["request_harder_target"]


def test_free_yields_include_training_time_when_no_proposals_exist():
    import sqlite3
    from agenticdd.core import ledger

    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    db.execute("INSERT INTO charges VALUES('fit','lr',2.5,2.4,0)")
    [fit] = ledger.yields(db, [-1, 10], 8)
    assert fit["draws"] == 0 and fit["seconds"] == 2.5
    assert fit["yield_cs"] is None


def test_complete_iteration_receipts_remain_pageable_after_a_new_block(tmp_path):
    import sqlite3
    from agenticdd.core import ledger

    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    for revision, start in [(4, 0), (7, 250)]:
        metrics = [
            {"iteration": j, "updates": 0, "informative_groups": 1}
            for j in range(start, start + 250)
        ]
        ledger.record_iterations(db, "live", revision, metrics)
    assert [r["iteration"] for r in ledger.iteration_page(db, "live", 249, 3)] == [
        249,
        250,
        251,
    ]


def test_stage_source_floor_reports_observed_completed_work():
    from agenticdd.core.runtime import _measurements

    s = {"observed_floors": {}, "profile": {"chance_quantile": 0.9}, "dimension": 8}
    _measurements(
        s,
        "acquire",
        dict(share=0.2, evaluations_per_root=200),
        dict(actual_min_run_evaluations=None, interrupted_run_evaluations=3),
    )
    assert s["observed_floors"]["run_evaluations_min"] is None


def test_ordered_model_heads_do_not_unlock_recapture():
    from agenticdd.core.runtime import architecture_key

    mlp = dict(model="ordered", width=128, depth=3, heads=8)
    assert architecture_key(mlp) == architecture_key(dict(mlp, heads=2))
    seq = dict(mlp, model="sequence_attention")
    assert architecture_key(seq) != architecture_key(dict(seq, heads=2))


def test_changed_exploration_radius_needs_a_group_probe():
    from agenticdd.core.runtime import check_group_recipe

    previous = dict(radius=0.65, groups=16, children=8)
    s = dict(results={"group_probe": {"passed": True, "settings": previous}})
    check_group_recipe(s, dict(previous, iterations=25))
    with pytest.raises(ValueError, match="group_probe"):
        check_group_recipe(s, dict(previous, radius=0.05))


def test_additive_ledger_upgrade_resumes_same_unsettled_screen(tmp_path, capsys):
    import sqlite3
    from agenticdd.core import runtime

    root, r = create(tmp_path, capsys, extra=["--no-llm"])
    with sqlite3.connect(root / runtime.DATABASE) as db:
        db.execute("DROP TABLE stage_best")
        db.execute("DROP TABLE iterations")
    out = runtime.advance(root, "enumerate", {}, 0)
    assert out["phase"] == "target_reached"
    assert out["best_by_stage"]["enumerate"]["score"] == 48


def test_recover_settled_database_schema_failure_preserves_its_evidence(
    tmp_path, capsys
):
    import sqlite3
    from agenticdd.core import runtime

    root, r = create(tmp_path, capsys, extra=["--no-llm"])
    with sqlite3.connect(root / runtime.DATABASE) as db:
        s = runtime._read(db)
        s.update(
            phase="interrupted", revision=6, stop_reason="no such table: stage_best"
        )
        s["history"] = [
            {
                "revision": 6,
                "action": "screen",
                "result": {"reason": "OperationalError", "detail": s["stop_reason"]},
            }
        ]
        runtime._save(db, s)
    recovered = runtime.recover(root, 6)
    assert recovered["revision"] == 7 and "screen" in recovered["actions"]
    with sqlite3.connect(root / runtime.DATABASE) as db:
        assert runtime._read(db)["history"][0]["result"]["reason"] == "OperationalError"


def test_raw_cube_grid_decoding_preserves_out_of_box_proposal():
    from agenticdd.problems import GRID, UnitCubePacking
    from agenticdd.core.runtime import _raw_object

    task = UnitCubePacking(
        dict(name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling")
    )
    raw = [[-0.25, 0.75], [0.25, 0.5]]
    obj = _raw_object(task, raw)
    assert obj["centers_ticks"][0][0] == -GRID // 4
    assert not task.verify(obj)["valid"]
    assert task.verify(task.repair(raw, dict(steps=0, step_size=0.1), 0))["valid"]


def test_resource_report_distinguishes_allocated_cpu_seconds(tmp_path, capsys):
    _, state = create(tmp_path, capsys, extra=["--no-llm"])
    assert state["measured_seconds"]["allocated_cpu"] == state["elapsed_seconds"]
    assert state["measured_seconds"]["allocated_gpu"] == 0


def test_marvin_refit_uses_and_records_smac_with_explicit_override(monkeypatch):
    from agenticdd.core import flow, runtime

    state = {"phase": "refit", "pending": None}
    proposed = {"lr": 0.00081, "batch_size": 64}
    monkeypatch.setattr(
        flow,
        "advise",
        lambda a, s, t: {"optimizer": "SMAC3", "settings": proposed, "observations": 2},
    )
    monkeypatch.setattr(flow, "defaults", lambda *args: {"lr": 0.001, "batch_size": 64})
    monkeypatch.setattr(flow, "validate", lambda *args: None)
    cfg, consulted = runtime._research_recipe(
        state, object(), "refit", {"batch_size": 128}
    )
    assert cfg == {"lr": 0.00081, "batch_size": 128}
    assert consulted["optimizer"] == "SMAC3" and consulted["settings"] == proposed


def test_cube_raw_decoder_checks_declared_shape_before_transposing():
    from agenticdd.problems import UnitCubePacking
    from agenticdd.core.runtime import _raw_object

    task = UnitCubePacking(
        dict(name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling")
    )
    with pytest.raises(ValueError, match="shape"):
        _raw_object(task, [[0.25, 0.5]])
