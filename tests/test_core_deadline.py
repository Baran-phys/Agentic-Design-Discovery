import fcntl
import sys
from textwrap import dedent
import time

import pytest

from agenticdd.core import deadline, runtime


def campaign(root, order=3):
    brief = {
        "discovery_protocol": 4,
        "design_type": {
            "name": "sign-determinant",
            "order": order,
            "equivalence": "signed-rows",
        },
        "verifier": {"name": "integer-sign-determinant-v1"},
        "score": {"direction": "maximize", "bounds": [-1, 2000000], "invalid": -1},
        "constraints": {"sign_entries": True},
        "target": 2000000,
        "budget": {"wall_seconds": 200, "cpu_count": 1, "gpu_count": 0},
    }
    return runtime.create(
        root, brief, development=True, mode="qualification", driver="deterministic"
    )


def test_limit_includes_pilot_source_and_precapture_reservation(tmp_path):
    root = tmp_path / "campaign"
    campaign(root, order=7)
    assert 0 < deadline.allowance(root, "pilot", {}, 0) <= 2
    with runtime._connect(root, write=True) as db:
        s = runtime._read(db)
        s["phase"] = "acquire"
        runtime._save(db, s)
    assert 0 < deadline.allowance(root, "acquire", {"share": 0.1}, 0) <= 20
    with runtime._connect(root, write=True) as db:
        s = runtime._read(db)
        s.update(phase="fit", started=time.time() - 98)
        runtime._save(db, s)
    assert 0 < deadline.allowance(root, "fit", {}, 0) <= 2


def test_timed_out_verifier_and_its_child_are_stopped_and_committed_draws_survive(
    tmp_path, monkeypatch
):
    root = tmp_path / "campaign"
    campaign(root)
    entered = tmp_path / "verifier-entered"
    leased_file = tmp_path / "child.lock"
    child_script = tmp_path / "holding_lock.py"
    child_script.write_text(
        dedent(f"""\
        import fcntl, time
        from pathlib import Path
        with Path({str(leased_file)!r}).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            Path({str(entered)!r}).touch()
            time.sleep(20)
    """)
    )
    script = tmp_path / "blocking_adapter.py"
    script.write_text(
        "import os,subprocess,sys,time\n"
        "from pathlib import Path\n"
        "from agenticdd.core import deadline,runtime\n"
        "base=runtime._task\n"
        "def resolver(state):\n"
        "    task=base(state)\n"
        "    verify=task.verify\n"
        "    count=0\n"
        "    def slow(obj):\n"
        "        nonlocal count\n"
        "        count+=1\n"
        "        if count==2:\n"
        f"            subprocess.Popen([sys.executable,{str(child_script)!r}])\n"
        "            time.sleep(20)\n"
        "        return verify(obj)\n"
        "    task.verify=slow\n"
        "    return task\n"
        "runtime._task=resolver\n"
        "deadline.worker(Path(sys.argv[1]), int(sys.argv[2]))\n"
    )
    monkeypatch.setattr(
        deadline,
        "_worker_command",
        lambda packet: [sys.executable, str(script), str(packet)],
    )
    monkeypatch.setattr(deadline, "allowance", lambda *args: 3.0)
    start = time.monotonic()
    result = deadline.advance(root, "enumerate", {}, 0)
    assert entered.is_file()
    assert time.monotonic() - start < 6
    assert result["phase"] == "budget_review"
    assert result["stop_reason"] == "hard_wall_deadline"
    assert result["draws"] == 1
    assert result["revision"] == 1 and result["pending"] is None
    with runtime._connect(root) as db:
        receipt = runtime._read(db)["history"][-1]
    assert receipt["result"]["interrupted_action"] == "enumerate"
    assert receipt["result"]["cpu_measurement"] == "worker_and_reaped_children"
    streams = runtime.read_yields(root)["streams"]
    worked = next(stream for stream in streams if stream["draws"] == 1)
    remainder = next(stream for stream in streams if stream["recipe"] == "hard_wall_deadline")
    assert 0 < worked["seconds"] < receipt["wall_seconds"]
    assert worked["cpu_seconds"] > 0
    assert remainder["seconds"] > 0 and remainder["draws"] == 0
    assert sum(stream["seconds"] for stream in streams) == pytest.approx(receipt["wall_seconds"])
    assert sum(stream["cpu_seconds"] for stream in streams) == pytest.approx(receipt["cpu_seconds"])
    # A supervisor retry after the commit cannot charge the action twice.
    args = dict(revision=0, invocation=receipt["result"]["invocation_id"])
    repeated = deadline._settle(root, args, 3.0, 0.1, 3.0)
    assert repeated["measured_seconds"]["actions_wall"] == result["measured_seconds"]["actions_wall"]
    # The grandchild held this exclusive file lock while its verifier blocked.
    # The kernel releases it when the session is killed.
    with leased_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_success_and_rejected_action_leave_no_watchdog_failure(tmp_path):
    root = tmp_path / "campaign"
    campaign(root)
    with pytest.raises(ValueError, match="stage"):
        deadline.advance(root, "fit", {}, 0)
    state = deadline.advance(root, "enumerate", {}, 0)
    assert state["phase"] == "enumerated" and state["draws"] > 0
    assert state["revision"] == 1
    with runtime._connect(root) as db:
        event = runtime._read(db)["history"][-1]
    streams = runtime.read_yields(root)["streams"]
    assert all(stream["seconds"] > 0 for stream in streams if stream["draws"])
    assert sum(stream["seconds"] for stream in streams) == pytest.approx(event["wall_seconds"])
    assert sum(stream["cpu_seconds"] for stream in streams) == pytest.approx(event["cpu_seconds"])


def test_slow_launch_is_charged_to_its_stage_and_can_settle_before_the_hard_wall(
    tmp_path, monkeypatch
):
    root = tmp_path / "campaign"
    campaign(root)
    script = tmp_path / "slow_start.py"
    script.write_text(
        dedent("""\
        import json, sys, time
        from pathlib import Path
        from agenticdd.core import deadline, runtime
        base = runtime._worker
        class Priced:
            def execute(self, action, state, task, settings, observe, remaining):
                reservation = json.loads(Path(sys.argv[1]).read_bytes())
                before = time.monotonic()
                left = remaining()
                after = time.monotonic()
                return {"complete": False, "reason": "cooperative_partial",
                        "wall_before": reservation["deadline"] - before,
                        "wall_after": reservation["deadline"] - after,
                        "remaining": left, "startup_wall": before - reservation["started"]}
            def __getattr__(self, name):
                return getattr(base("enumerate"), name)
        runtime._worker = lambda action: Priced()
        time.sleep(0.3)
        deadline.worker(Path(sys.argv[1]), int(sys.argv[2]))
    """)
    )
    monkeypatch.setattr(
        deadline,
        "_worker_command",
        lambda packet: [sys.executable, str(script), str(packet)],
    )
    monkeypatch.setattr(deadline, "allowance", lambda *args: 8.0)
    state = deadline.advance(root, "enumerate", {}, 0)
    assert state["stop_reason"] == "cooperative_partial"
    with runtime._connect(root) as db:
        stored = runtime._read(db)
    event = stored["history"][-1]
    result = stored["results"]["enumerate"]
    # This fixture has ample CPU and reserve. The cooperative allowance is the
    # hard wall less its 0.1 s settlement window. Compare actual worker clocks
    # without requiring the OS to schedule a transaction inside that window.
    assert result["wall_after"] - 0.100001 <= result["remaining"] <= result["wall_before"] - 0.099999
    assert 0.3 <= result["startup_wall"] <= event["wall_seconds"] + 0.001
    assert event["invocation_id"]


def test_interrupted_pilot_reconstructs_budget_quote_from_committed_evaluations(
    tmp_path,
):
    root = tmp_path / "campaign"
    campaign(root, order=7)
    with runtime._connect(root, write=True) as db:
        for i in range(2):
            runtime.ledger.append(
                db,
                dict(
                    stage="pilot",
                    recipe="chance",
                    key=str(i),
                    valid=True,
                    raw_valid=True,
                    score=1,
                    origin={},
                    object=i,
                    sealed=False,
                ),
                batch_start=i == 0,
            )
    args = dict(
        root=str(root), action="pilot", settings={}, revision=0, invocation="test"
    )
    summary = deadline._settle(root, args, 2, 1, 2)
    result = summary["results"]["pilot"]
    assert result["evaluations"] == result["valid_objects"] == 2
    assert result["feasibility"]["pilot_only"]
    assert result["feasibility"]["suggested_wall_seconds"] == 100000
    assert result["feasibility"]["complete_campaign_estimate"] is None


def test_recovery_keeps_prior_actions_and_only_bills_the_unmeasured_tail(tmp_path):
    root = tmp_path / "campaign"
    campaign(root)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        prior = db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)", ("pilot", "chance", 7, 5, 0)
        ).lastrowid
        state["contract"]["budget"]["gpu_count"] = 2
        state["pending"] = dict(
            action="acquire", started=time.time() - 3, charge_rowid_before_action=prior
        )
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)", ("acquire", "OnePlusOne", 2, 1, 4)
        )
        runtime._save(db, state)
    recovered = runtime.recover(root, 0)
    elapsed = recovered["stop_reason"]["measured_elapsed_to_reconciliation"]
    streams = {s["recipe"]: s for s in runtime.read_yields(root)["streams"]}
    assert streams["interrupted"]["seconds"] == pytest.approx(elapsed - 2)
    assert streams["interrupted"]["gpu_seconds"] == pytest.approx(2 * (elapsed - 2))
    assert recovered["measured_seconds"]["actions_wall"] == pytest.approx(7 + elapsed)
    assert recovered["measured_seconds"]["cpu"] == 6
    assert recovered["measured_seconds"]["cpu_complete"] is False


def test_a_supervised_stage_commits_the_ledger_by_time_not_once_per_design(tmp_path, monkeypatch):
    """One commit per verified design made the data stage wait for the disk (four fsyncs each).

    On the supervised route the ledger is now committed when a quarter of a second has passed since the last
    commit, and at once for the first design of a stage, so that a killed stage loses at most that much work.
    """
    import sqlite3

    root = tmp_path / "campaign"
    campaign(root, order=4)  # 330 classes: small enough for the host to enumerate
    commits = []
    connect = sqlite3.connect

    def counting(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(lambda statement: commits.append(1) if statement.strip().upper() == "COMMIT" else None)
        return db

    monkeypatch.setattr(runtime.sqlite3, "connect", counting)
    done = runtime.advance(root, "enumerate", {}, 0, invocation_id="pacing")
    evaluations = done["draws"]
    assert evaluations >= 100
    with runtime._connect(root) as db:  # nothing is lost when the stage ends normally
        assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0] == evaluations
    assert len(commits) < evaluations / 4, (len(commits), evaluations)

    pace = runtime.CommitPace(0.25)
    assert pace.due(10.0)                        # the first design of a stage is committed at once
    assert not pace.due(10.1) and not pace.due(10.24)
    assert pace.due(10.25) and not pace.due(10.3) and pace.due(10.6)
