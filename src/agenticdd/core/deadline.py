"""Supervise public CLI work in its own POSIX session under the signed wall cap."""

import fcntl
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from agenticdd.contract import encoded
from agenticdd.core import artifacts, exact, runtime


def allowance(root, action, settings, revision):
    """Price the wall reservation without importing or calling the verifier."""
    with runtime._connect(root) as db:
        state = runtime._read(db)
        if revision != state["revision"]:
            raise ValueError("stale campaign revision")
        if action not in runtime.actions(state):
            raise ValueError(f"stage {state['phase']} does not permit {action}")
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        quote = dict(settings)
        if action == "acquire":
            p = state["profile"]
            share = quote.setdefault("share", p["source_share_default"])
            if (
                type(share) not in (int, float)
                or not p["source_share_min"] <= share <= p["source_share_max"]
            ):
                raise ValueError("S.share outside the source budget bounds")
        return max(0.0, runtime._budget(state, db, action, quote))


def _worker_command(packet):
    return [sys.executable, "-m", __name__, str(packet)]


def worker(packet, notify_fd):
    os.set_inheritable(notify_fd, False)
    args = json.loads(packet.read_bytes())
    try:
        if args.get("final"):
            final_pass(args)
        else:
            runtime.advance(
                Path(args["root"]), args["action"], args["settings"], args["revision"],
                invocation_id=args["invocation"], supervisor_started=args["started"],
                hard_deadline=args["deadline"],
            )
        result = {"ok": True}
    except Exception as exc:
        result = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
    packet.with_suffix(".result").write_bytes(encoded(result))
    os.write(notify_fd, b"1")


class WorkerExit(RuntimeError):
    def __init__(self, detail, cpu):
        super().__init__("Discovery worker exited before settlement: " + detail)
        self.cpu = cpu


def _supervise(packet, until, *, worker_module=None):
    # Pin a source-tree launcher to the same module as its parent. The wheel
    # works identically when this location is site-packages.
    code = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (code, env.get("PYTHONPATH"))))
    read_fd, write_fd = os.pipe()
    process = None
    ready = False
    command = (
        [sys.executable, "-m", worker_module, str(packet)] if worker_module else None
    )
    with tempfile.TemporaryFile() as logs:
        try:
            process = subprocess.Popen(
                [*(command or _worker_command(packet)), str(write_fd)],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=logs,
                stderr=logs,
                pass_fds=(write_fd,),
                start_new_session=True,
            )
            os.close(write_fd)
            write_fd = None
            with selectors.DefaultSelector() as selector:
                selector.register(read_fd, selectors.EVENT_READ)
                if selector.select(max(0.0, until - time.monotonic())):
                    ready = os.read(read_fd, 1) == b"1"
            expired = not ready and time.monotonic() >= until
        finally:
            os.close(read_fd)
            if write_fd is not None:
                os.close(write_fd)
            if process is not None:
                # Never reap the leader before signaling its group. Its PID
                # stays reserved to this child, even if it already exited.
                pid = 0
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # On macOS an already exited group leader can return EPERM.
                    pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                    if not pid:
                        raise
                if not pid:
                    _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
        if not ready and not expired:
            logs.seek(0, os.SEEK_END)
            logs.seek(max(0, logs.tell() - 1500))
            raise WorkerExit(logs.read().decode(errors="replace"), usage.ru_utime + usage.ru_stime)
    return expired, usage.ru_utime + usage.ru_stime


def final_pass(args):
    """The supervisor holds the campaign writer lock throughout this worker."""
    with runtime._connect(args["root"], write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        def remaining():
            return args["deadline"] - time.monotonic()

        exact.sweep(
            db, lambda obj: artifacts.independent(state["contract"], state["admission"], task, obj,
                                                  timeout=remaining()),
            state["revision"], wanted=exact.REPORTED, limit=args["limit"],
            remaining=remaining, commit_each=True, state=state,
            final_wall=state["contract"]["budget"]["wall_seconds"],
        )


def finalize(root):
    """Settle once under the original campaign clock, even after a hard action timeout."""
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if (state["contract"]["discovery_protocol"] != 6 or "exact_timing" not in state
                or state["phase"] not in runtime.TERMINAL):
            return
        if state["phase"] == "interrupted":
            exact.reconcile(state, db)
            runtime._save(db, state)
            return
        if state.get("exact_final") == "settled":
            return
        started = time.monotonic()
        until = started + (state["started"] + state["contract"]["budget"]["wall_seconds"] - time.time())
        exact.reconcile(state, db)
        status = state["exact"]
        count = exact.reserve(state["contract"]["budget"]["wall_seconds"], exact.estimate_seconds(state, db))[1]
        limit = exact.CHECKS_AT_REPORT if count is None else count
        if status["owed"] and limit and time.monotonic() < until and not state.get("exact_final"):
            state.update(exact_final="started", exact=status)
            runtime._save(db, state)
            db.commit()
            cpu = 0.0
            try:
                with tempfile.TemporaryDirectory() as work:
                    packet = Path(work) / "final.json"
                    packet.write_bytes(encoded(dict(root=str(root), final=True, deadline=until, limit=limit)))
                    expired, cpu = _supervise(packet, until)
                    if not expired and packet.with_suffix(".result").exists():
                        reply = json.loads(packet.with_suffix(".result").read_bytes())
                        if not reply["ok"]:
                            state["exact_error"] = reply["detail"]
            except (OSError, RuntimeError) as exc:
                if isinstance(exc, WorkerExit):
                    cpu = exc.cpu
                # A worker lost before settlement leaves its unfinished design unchecked.
                state["exact_error"] = str(exc)
            db.execute("INSERT INTO charges VALUES(?,?,?,?,?)",
                       ("report", "exact", time.monotonic() - started, cpu, 0))
        exact.refresh(state, db)
        exact.reconcile(state, db)
        state.update(exact_final="settled", ended=time.time())
        runtime._save(db, state)


def _settle(root, args, wall, cpu, limit, *, expired=True):
    # A different process may have advanced during setup. Never wait beyond
    # the deadline for it or reconcile its reservation under this identity.
    with (root / "discovery.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another discovery action owns the campaign") from exc
        with runtime._connect(root, write=True) as db:
            s = runtime._read(db)
            if args["revision"] != s["revision"]:
                # Commit may have preceded the notification by a scheduling tick.
                settled = db.execute(
                    "SELECT packet FROM events WHERE revision=?",
                    (args["revision"] + 1,),
                ).fetchone()
                if (
                    settled
                    and json.loads(settled[0]).get("invocation_id")
                    == args["invocation"]
                ):
                    outstanding = s.get("ordinary_check", {})
                    if (s["revision"] == args["revision"] + 1
                            and outstanding.get("invocation_id") == args["invocation"]):
                        runtime.reconcile_ordinary(db, s, wall, cpu, expired=expired)
                    return runtime.inspect(root)
                raise ValueError("stale campaign revision")
            pending = s["pending"]
            if pending and pending.get("invocation_id") != args["invocation"]:
                raise ValueError("another discovery action owns the reservation")
            stage = args["action"]
            result = dict(
                complete=False,
                reason="hard_wall_deadline",
                interrupted_action=stage,
                allowed_seconds=limit,
                cpu_measurement="worker_and_reaped_children",
                invocation_id=args["invocation"],
            )
            if pending and "capture_allocation" in pending:
                result["capture_allocation"] = pending["capture_allocation"]
            s.update(
                phase="budget_review",
                stop_reason=result["reason"],
                pending=None,
                ended=time.time(),
                revision=s["revision"] + 1,
                cpu_complete=False,
            )
            if pending and pending.get("confirmed_stop"):
                result["reason"] = pending["confirmed_stop"]
                s.update(phase="target_reached", stop_reason=result["reason"])
            s["results"][stage] = result
            if stage == "pilot":
                p = s["profile"]
                settings = pending["settings"] if pending else {}
                counts = dict(
                    evaluations=settings.get("evaluations", p["pilot_evaluations_min"]),
                    chance_objects=settings.get(
                        "chance_objects", p["chance_valid_min"]
                    ),
                )
                attempts, valid = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(json_extract(row_json,'$.raw_valid')),0) "
                    "FROM occurrences WHERE stage='pilot' AND sealed=0"
                ).fetchone()
                result.update(
                    evaluations=attempts,
                    valid_objects=valid,
                    elapsed_seconds=wall,
                    feasibility=runtime.source.partial_pilot_quote(
                        p, s["contract"]["budget"], counts, wall, attempts, valid
                    ),
                )
                runtime._measurements(s, stage, settings, result)
            wall, cpu = runtime.charge_unsettled_time(
                db,
                pending,
                stage,
                "hard_wall_deadline",
                wall,
                cpu,
                s["contract"]["budget"]["gpu_count"],
            )
            event = dict(
                invocation_id=args["invocation"],
                action=stage,
                phase=s["phase"],
                revision=s["revision"],
                settings=pending["settings"] if pending else args["settings"],
                result=result,
                wall_seconds=wall,
                cpu_seconds=cpu,
            )
            s["history"].append(event)
            db.execute(
                "INSERT INTO events VALUES(?,?,?)",
                (s["revision"], stage, encoded(event)),
            )
            runtime._save(db, s)
    return runtime.inspect(root)


def advance(root, action, settings, revision):
    root = Path(root).resolve()

    def finish(summary):
        if summary["protocol"] == 6 and (
            action == "live" or summary["phase"] in runtime.TERMINAL
        ):
            from agenticdd.marvin.figures import ensure

            if summary["phase"] in runtime.TERMINAL:
                finalize(root)
            ensure(root)
            return runtime.inspect(root)
        return summary

    started = time.monotonic()
    seconds = allowance(root, action, settings, revision)
    args = dict(
        root=str(root),
        action=action,
        settings=settings,
        revision=revision,
        invocation=uuid.uuid4().hex,
        started=started,
        deadline=started + seconds,
    )
    if not math.isfinite(seconds):
        raise ValueError("invalid physical wall budget")
    if seconds <= 0:
        return finish(_settle(root, args, 0.0, 0.0, 0.0))
    with tempfile.TemporaryDirectory() as work:
        packet = Path(work) / "worker.json"
        packet.write_bytes(encoded(args))
        try:
            expired, cpu = _supervise(packet, started + seconds)
        except WorkerExit as error:
            with runtime._connect(root) as db:
                current = runtime._read(db)
            if current.get("ordinary_check", {}).get("invocation_id") != args["invocation"]:
                raise
            return finish(_settle(root, args, time.monotonic() - started, error.cpu, seconds, expired=False))
        elapsed = time.monotonic() - started
        if expired:
            return finish(_settle(root, args, elapsed, cpu, seconds))
        response = json.loads(packet.with_suffix(".result").read_bytes())
        if not response["ok"]:
            with runtime._connect(root) as db:
                current = runtime._read(db)
            if current.get("ordinary_check", {}).get("invocation_id") == args["invocation"]:
                _settle(root, args, elapsed, cpu, seconds, expired=False)
            error = ValueError if response["error"] == "ValueError" else RuntimeError
            raise error(response["detail"])
    return finish(runtime.inspect(root))


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]))
