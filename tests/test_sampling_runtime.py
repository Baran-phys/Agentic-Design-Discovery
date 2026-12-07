"""Public contract version, physical controls and replay across host versions."""

import json
import sqlite3
import time

import pytest

from agenticdd.core import ledger, runtime
from agenticdd.__main__ import main
from test_core_host import brief


@pytest.mark.parametrize("driver", [["--no-llm"], ["--model", "external-qa"]])
def test_new_brief_uses_version_five_in_each_public_driver(tmp_path, capsys, driver):
    contract = dict(brief(7), discovery_protocol=5)
    path, root = tmp_path / "brief.json", tmp_path / "campaign"
    path.write_text(json.dumps(contract))
    main(
        [
            "create",
            str(root),
            "--contract",
            str(path),
            "--development",
            "--qualification",
            *driver,
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert (result["protocol"], result["phase"], result["draws"]) == (5, "pilot", 0)
    assert result["floors"]["screen_share_max"]["bound"] == 0.04
    assert result["floors"]["fit_active_min_seconds"]["bound"] == 300
    main(["discovery", "inspect", str(root)])
    assert json.loads(capsys.readouterr().out)["campaign"] == result["campaign"]


def test_new_shares_pool_retries_and_reserve_confirmation(monkeypatch):
    from agenticdd.core.profile import floor_profile

    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    clock = time.time()
    s = dict(
        contract=dict(brief(), discovery_protocol=5, budget={"wall_seconds": 1000}),
        profile=floor_profile(5),
        started=clock,
        finite=False,
        post_opened=False,
    )
    monkeypatch.setattr(runtime.time, "time", lambda: clock)
    db.executemany(
        "INSERT INTO charges(stage,recipe,wall,cpu,gpu) VALUES(?, 'test', ?, 0, 0)",
        [("screen", 38), ("fit", 100), ("refit", 40), ("capture", 15)],
    )
    assert runtime._budget(s, db, "screen", {}) == pytest.approx(2)
    assert runtime._budget(s, db, "refit", {}) == pytest.approx(10)
    assert runtime._budget(s, db, "capture", {}) == pytest.approx(65)
    assert runtime._budget(s, db, "learnability", {}) == pytest.approx(20)


def test_sampling_verification_requires_distinct_version_of_signature(tmp_path, monkeypatch):
    from agenticdd.core.profile import verify_signature
    import subprocess

    key = tmp_path / "qa"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True
    )
    signers = tmp_path / "allowed"
    signers.write_text("mathematician " + key.with_suffix(".pub").read_text())
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(signers))
    from agenticdd.contract import encoded

    payload = {"score": 38}
    signature = subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "agenticdd-problem-v5"],
        input=encoded(payload),
        check=True,
        capture_output=True,
    ).stdout.decode()
    verify_signature(payload, signature, version=5)
    with pytest.raises(ValueError, match="signature"):
        verify_signature(payload, signature, version=4)




def test_sampling_screen_carries_live_settings_and_rejects_small_families():
    from agenticdd.core import flow
    from agenticdd.core.artifacts import resolve
    from agenticdd.core.profile import floor_profile

    c = dict(brief(7), discovery_protocol=5)
    state = {"contract": c, "profile": floor_profile(5), "results": {}}
    task = resolve(c)
    settings = flow.defaults("screen", state, task)
    assert settings["resolution_draws"] == 256 * 8 * 16
    assert (settings["radius"], settings["children"], settings["groups"]) == (
        0.65,
        8,
        16,
    )
    with pytest.raises(ValueError, match="N.children"):
        flow.validate("screen", state, task, dict(settings, children=7))
    with pytest.raises(ValueError, match="replicate"):
        flow.validate("capture", state, task, {"draws": 513})
    state["results"]["screen"] = {
        "launch_settings": dict(radius=0.4, children=12, groups=19)
    }
    for stage in ("group_probe", "trial", "live"):
        settings = flow.defaults(stage, state, task)
        assert [settings[k] for k in ("radius", "children", "groups")] == [0.4, 12, 19]


def test_short_enumeration_qualification_continues_after_public_target(
    tmp_path, capsys
):
    contract = dict(brief(2), discovery_protocol=5, target=0)
    root, path = tmp_path / "run", tmp_path / "brief"
    path.write_text(json.dumps(contract))
    main(
        [
            "create",
            str(root),
            "--contract",
            str(path),
            "--development",
            "--no-llm",
            "--qualification",
        ]
    )
    capsys.readouterr()
    main(["discovery", "run", str(root)])
    state = json.loads(capsys.readouterr().out)
    assert (state["phase"], state["draws"], state["public_certificate_count"]) == (
        "enumerated",
        3,
        3,
    )
    main(["discovery", "verify", str(root), "0"])
    assert json.loads(capsys.readouterr().out)["verified"]


def test_rejected_independent_certificate_cannot_enter_public_scores(tmp_path):
    from agenticdd.core.artifacts import resolve

    c = dict(brief(2), discovery_protocol=5, target=0)
    task = resolve(c)
    state = dict(
        contract=c,
        admission=None,
        profile={"version": 5},
        prior=[],
        results={},
        invalid_reward=-1,
        reward_bounds=c["score"]["bounds"],
        codec="native",
        mode="qualification",
        revision=2,
    )
    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    db.execute(
        "CREATE TABLE certificates(id integer primary key, objkey text unique, packet blob)"
    )
    obj = {"matrix": [[1, 1], [1, -1]]}
    observe = runtime._observer(
        db,
        state,
        task,
        "enumerate",
        "qa",
        lambda: 10,
        independent=lambda _: {"valid": False},
    )
    with pytest.raises(ValueError, match="disagrees"):
        observe(task.encode(obj), 1, stage="enumerate", origin={"object": obj})
    db.commit()
    assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0] == 0
    assert ledger.best_by_stage(db) == {}


def test_quote_is_bound_to_attempt_and_prevents_an_unaffordable_purchase(monkeypatch):
    from agenticdd.sampling import sampling

    c = dict(brief(), discovery_protocol=5)
    state = {
        "contract": c,
        "revision": 6,
        "campaign": "a",
        "strategy": "m",
        "capture_attempts": 0,
    }
    monkeypatch.setattr(
        sampling,
        "preview_quote",
        lambda *args: {
            "can_pass": True,
            "estimated_seconds": 41.0,
            "replicates": 128,
            "attempt": 1,
        },
    )
    quote = runtime.capture_quote(state, None, {"draws": 16384}, 40.0)
    assert quote["can_purchase"] is False
    assert (quote["available_seconds"], quote["limiting_reason"]) == (
        40,
        "formal_capture_time",
    )
    assert runtime.capture_quote(state, None, {"draws": 16384}, 52.0)["can_purchase"]
    monkeypatch.setattr(
        sampling,
        "preview_quote",
        lambda *args: {
            "can_pass": False,
            "estimated_seconds": 1.0,
            "replicates": 4,
            "attempt": 1,
        },
    )
    assert (
        runtime.capture_quote(state, None, {"draws": 512}, 384)["limiting_reason"]
        == "insufficient_independent_replicates"
    )


def test_floor_report_counts_all_pre_capture_fit_and_refit_seconds():
    from agenticdd.core.profile import floor_profile
    from agenticdd.core.floor_reporting import floor_report

    p = floor_profile(5)
    state = {
        "profile": p,
        "contract": dict(brief(), budget={"wall_seconds": 1000}),
        "phase": "screen",
        "history": [
            {
                "action": "fit",
                "settings": {},
                "result": {"active_optimizer_seconds": 110},
                "wall_seconds": 130,
                "pre_capture": True,
            },
            {
                "action": "refit",
                "settings": {},
                "result": {},
                "wall_seconds": 15,
                "pre_capture": True,
            },
        ],
        "results": {"fit": {"active_optimizer_seconds": 110}, "refit": {}},
    }
    report = floor_report(state)
    assert report["fit_active_share_min"]["observed"] == pytest.approx(0.11)
    assert report["fit_share"]["observed"] == pytest.approx(0.145)


def test_screen_retry_uses_the_selected_checkpoint_and_same_bound_geometry():
    from agenticdd.core import flow
    from agenticdd.core.artifacts import resolve
    from agenticdd.core.profile import floor_profile

    c = dict(brief(7), discovery_protocol=5)
    results = {
        "fit": {"checkpoint": "by_loss", "revision": 4},
        "screen": {
            "source_fit_checkpoint": "by_loss",
            "fit_checkpoint": "by_reward",
            "plausible": True,
            "resolution_pass": False,
            "resolution": {"draws": 4096, "lower": 0.0, "tolerance": 0.06},
            "launch_settings": {"radius": 0.4, "children": 12, "groups": 16},
            "sampler": {"steps": 32, "sampler": "categorical", "constraints": {}},
        },
    }
    state = {"contract": c, "results": results, "profile": floor_profile(5)}
    next_screen = flow.defaults("screen", state, resolve(c))
    assert (
        next_screen["steps"],
        next_screen["radius"],
        next_screen["resolution_draws"],
    ) == (32, 0.4, 8192)


def test_full_pilot_and_source_allowances_survive_two_campaign_reserves(monkeypatch):
    from agenticdd.core.profile import floor_profile

    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    clock = time.time()
    state = dict(
        contract=dict(brief(), discovery_protocol=5, budget={"wall_seconds": 4800}),
        profile=floor_profile(5),
        started=clock,
        finite=False,
        post_opened=False,
    )
    monkeypatch.setattr(runtime.time, "time", lambda: clock)
    assert runtime._budget(state, db, "pilot", {}) == pytest.approx(48)
    assert runtime._budget(state, db, "acquire", {"share": 0.20}) == pytest.approx(960)


def test_public_learning_qualification_can_spend_its_pilot_and_continue(
    tmp_path, capsys
):
    contract = dict(brief(6), discovery_protocol=5, target=0)
    contract["budget"]["wall_seconds"] = 4800
    contract["budget"]["cpu_count"] = 2
    root, path = tmp_path / "run", tmp_path / "brief"
    path.write_text(json.dumps(contract))
    main(
        [
            "create",
            str(root),
            "--contract",
            str(path),
            "--development",
            "--no-llm",
            "--qualification",
        ]
    )
    capsys.readouterr()
    main(["discovery", "step", str(root), "pilot", "--revision", "0"])
    state = json.loads(capsys.readouterr().out)
    assert state["public_certificate_count"] > 0
    assert state["results"]["pilot"]["valid_objects"] >= 1000
    assert state["phase"] == "acquire"
