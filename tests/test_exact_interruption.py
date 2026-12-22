"""Exercise process death under the real supervisor on the synthetic sign task."""
import json
import os
from pathlib import Path
import sys
import time

import pytest

from agenticdd.core import artifacts, deadline, exact, field, runtime
from test_capture_admission import read
from test_exact_campaign import MATRIX, start
from test_exact_deadlines import contract


def _worker():
    packet = Path(sys.argv[1])
    args = json.loads(packet.read_bytes())
    root = Path(args["root"])
    type(artifacts.resolve(contract())).fast_reward = True
    point = os.environ["KILL_POINT"]

    def suspend():
        (root / "worker-at-boundary").write_text(point)
        if point == "early":
            time.sleep(.15)
            os._exit(9)
        time.sleep(120)

    if args.get("direct_replay"):
        from agenticdd.marvin import designs
        artifacts.independent = lambda *a, **k: suspend()
        return designs._worker(packet, int(sys.argv[2]))
    if not args.get("final") and point == "live":
        previous = runtime._observer

        def observer(db, *a, **kwargs):
            draw = previous(db, *a, **kwargs)

            def observe(*args, **kw):
                result = draw(*args, **kw)
                if kw["stage"] == "live" and result["valid"] and not result["sealed"]:
                    db.commit()
                    suspend()
                return result
            return observe
        runtime._observer = observer
    elif not args.get("final") and point in ("check", "early"):
        exact.evaluate = lambda *a, **kw: suspend()
    elif not args.get("final") and point == "confirmed":
        from agenticdd.core import certificates
        attempt = certificates.attempt
        def committed(*a, **kw):
            success = attempt(*a, **kw)
            if success:
                suspend()
            return success
        certificates.attempt = committed
    else:
        original = deadline.final_pass

        def after_commit(args):
            original(args)
            if point == "notify":
                suspend()
        deadline.final_pass = after_commit
    deadline.worker(packet, int(sys.argv[2]))


def supervise(root, patch, point):
    patch.setenv("KILL_POINT", point)
    path = str(Path(__file__).parent)
    patch.setenv("PYTHONPATH", os.pathsep.join([path, os.environ.get("PYTHONPATH", "")]))
    supervisor = deadline._supervise

    def controlled(packet, until, **kwargs):
        if point == "notify":
            until = min(until, time.monotonic() + 6)
        return supervisor(packet, until, worker_module="test_exact_interruption")
    patch.setattr(deadline, "_supervise", controlled)
    patch.setattr(deadline, "allowance", lambda *a: 8)


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_kill_during_target_check_preserves_candidate(tmp_path, monkeypatch, storage):
    monkeypatch.setattr(type(artifacts.resolve(contract())), "fast_reward", True, raising=False)
    cfg = contract(.01)
    if storage:
        cfg["ledger_storage"] = storage
    runtime.create(tmp_path, cfg, development=True, prior=[{"matrix": MATRIX}])
    supervise(tmp_path, monkeypatch, "check")
    got = deadline.advance(tmp_path, "prior", {}, 0)
    assert (tmp_path / "worker-at-boundary").exists()
    assert got["stop_reason"] == "hard_wall_deadline"
    assert got["public_certificate_count"] == 1
    assert runtime.verify(tmp_path, 0)["independent"]["score"] == 320
    assert got["exact"]["confirmed"] == 1 and not got["exact"]["owed"]


@pytest.mark.parametrize("point", ["check", "live"])
def test_kill_during_ordinary_check_preserves_live_result(tmp_path, monkeypatch, point):
    with monkeypatch.context() as patch:
        start(tmp_path, patch)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        db.execute("DELETE FROM exact_checks")
        state["exact"] = exact.summary(db)
        runtime._save(db, state)
        before = db.execute("SELECT COALESCE(MAX(rowid),0) FROM charges").fetchone()[0]
    supervise(tmp_path, monkeypatch, point)
    got = deadline.advance(tmp_path, "live", {"iterations": 1}, state["revision"])
    assert (tmp_path / "worker-at-boundary").exists()
    assert got["revision"] == state["revision"] + 1 and got["stop_reason"] == "hard_wall_deadline"
    after = read(tmp_path)
    assert after["exact"]["confirmed"] >= 1
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM occurrences WHERE stage='live'").fetchone()[0] > 0
        event, = db.execute("SELECT packet FROM events WHERE revision=?", (got["revision"],)).fetchall()
        event = json.loads(event[0])
        assert event == after["history"][-1]
        if point == "check":
            live = after["results"]["live"]
            assert live["complete"] and live["metrics"] and after["live_iterations"] == 1
            assert field.load(tmp_path, live["checkpoint"])
            assert db.execute("SELECT COUNT(*) FROM iterations WHERE stage='live'").fetchone()[0] == 1
        else:
            assert not after["results"]["live"]["complete"]
        cost = db.execute("SELECT SUM(wall) FROM charges WHERE rowid>? AND stage!='report'", (before,)).fetchone()[0]
        assert 7.9 <= cost < 10 and abs(event["wall_seconds"] - cost) < .1


def test_final_kill_after_commit_before_notification(tmp_path, monkeypatch):
    monkeypatch.setattr(type(artifacts.resolve(contract())), "fast_reward", True, raising=False)
    runtime.create(tmp_path, contract(.01), development=True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: .001)
        observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        state.update(phase="budget_review", stop_reason="hard_wall_deadline")
        runtime._save(db, state)
    supervise(tmp_path, monkeypatch, "notify")
    deadline.finalize(tmp_path)
    assert (tmp_path / "worker-at-boundary").exists()
    deadline.finalize(tmp_path)
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 1
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM exact_checks").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM charges WHERE recipe='exact'").fetchone()[0] == 1


if __name__ == "__main__":
    _worker()


def test_early_exit_after_live_commit_is_recoverable(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        start(tmp_path, patch)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        db.execute("DELETE FROM exact_checks")
        before = db.execute("SELECT COALESCE(MAX(rowid),0) FROM charges").fetchone()[0]
    supervise(tmp_path, monkeypatch, "early")
    got = deadline.advance(tmp_path, "live", {"iterations": 1}, state["revision"])
    assert (tmp_path / "worker-at-boundary").exists()
    assert got["phase"] == "interrupted" and got["stop_reason"] != "hard_wall_deadline"
    assert got["live_iterations"] == 1 and got["exact"]["owed"]
    assert got["revision"] == state["revision"] + 1 and not got["pending"]
    with runtime._connect(tmp_path) as db:
        event = runtime._read(db)["history"][-1]
        assert event["result"]["complete"]
        wall, cpu = db.execute("SELECT SUM(wall),SUM(cpu) FROM charges WHERE rowid>? AND stage!='report'",
                               (before,)).fetchone()
        assert wall == pytest.approx(event["wall_seconds"]) and cpu == pytest.approx(event["cpu_seconds"])
        assert db.execute("SELECT SUM(wall) FROM charges WHERE rowid>? AND recipe='exact'", (before,)).fetchone()[0] >= .1
    assert runtime.recover(tmp_path, got["revision"])["phase"] == "live"


def test_kill_after_target_confirmation_keeps_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(type(artifacts.resolve(contract())), "fast_reward", True, raising=False)
    runtime.create(tmp_path, contract(.01), development=True, prior=[{"matrix": MATRIX}])
    supervise(tmp_path, monkeypatch, "confirmed")
    result = deadline.advance(tmp_path, "prior", {}, 0)
    assert (tmp_path / "worker-at-boundary").exists()
    assert result["public_certificate_count"] == 1
    assert result["phase"] == "target_reached" and result["stop_reason"] == "target supplied in prior"


def test_real_direct_replay_timeout_leaves_public_claim(tmp_path, monkeypatch):
    from agenticdd.marvin import designs
    from test_exact_deadlines import create
    state = create(tmp_path, monkeypatch, seconds=.01)
    obj = {"matrix": MATRIX}
    proposal = designs._worker_result(tmp_path, obj, True, defer_fast=True)
    supervise(tmp_path, monkeypatch, "direct")
    until = time.monotonic() + 5
    with runtime._connect(tmp_path, write=True) as db:
        designs._propose(db, state, proposal, obj, "fixture", "pattern", remaining=lambda: until - time.monotonic())
        assert (tmp_path / "worker-at-boundary").exists()
        assert exact.summary(db)["owed"] and not exact.refuted_keys(db)
        assert not db.execute("SELECT 1 FROM certificates").fetchone()
        state.update(phase="budget_review", stop_reason="hard_wall_deadline")
        runtime._save(db, state)
    deadline.finalize(tmp_path)
    assert runtime.verify(tmp_path, 0)["object"] == obj


def test_abandoned_check_is_reserved_until_recovery(tmp_path, monkeypatch):
    from test_exact_deadlines import create
    state = create(tmp_path, monkeypatch)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="pilot", revision=1, ordinary_check=dict(
            invocation_id="lost", action="prior", started=time.time(), charge_rowid_before_action=0))
        state["history"].append(dict(phase="pilot", invocation_id="lost", action="prior", revision=1,
                                     result={"complete": True}, wall_seconds=0, cpu_seconds=0))
        db.execute("INSERT INTO events VALUES(1,'prior',?)", (json.dumps(state["history"][-1]),))
        runtime._save(db, state)
    assert not runtime.inspect(tmp_path)["actions"]
    interrupted = runtime.recover(tmp_path, 1)
    assert interrupted["phase"] == "interrupted" and interrupted["revision"] == 1
    assert runtime.recover(tmp_path, 1)["phase"] == "pilot"
