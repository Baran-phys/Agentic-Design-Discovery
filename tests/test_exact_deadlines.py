"""Protocol 6 reserves a separate, once-only check of the final public results."""

import json
import time
from pathlib import Path

import pytest

from agenticdd import contract_new
from agenticdd.core import artifacts, cli, deadline, exact, ledger, runtime
from agenticdd.marvin import figures, lifecycle, numeric, session
from test_capture_admission import read
from test_core_host import brief
from test_exact_campaign import start


def contract(seconds=None):
    c = dict(brief(7), discovery_protocol=6, budget=dict(wall_seconds=7200, cpu_count=1, gpu_count=0))
    if seconds is not None:
        c["verifier"]["median_seconds_per_exact_check"] = seconds
    return c


def create(root, patch, seconds=1, fast=True, storage=None):
    c = contract(seconds)
    if storage:
        c["ledger_storage"] = storage
    task = artifacts.resolve(c)
    if fast:
        patch.setattr(type(task), "fast_reward", True, raising=False)
    runtime.create(root, c, development=True)
    patch.setattr(figures, "ensure", lambda *a: {})
    return read(root)


def seed_rows(root, storage=None):
    with runtime._connect(root, write=True) as db:
        for i in range(8):
            row = dict(key=str(i), object=i, score=i, valid=True, sealed=False,
                       stage="live", recipe="r/learned", origin={})
            ledger.append(db, row, batch_start=True, storage=storage)


def answer(c, record, task, obj, **kwargs):
    return dict(valid=True, key=str(obj), score=obj + 1)


def inline_worker(packet, until, **kwargs):
    # Use the same entry point with the synthetic task bound in the test process.
    deadline.final_pass(json.loads(packet.read_bytes()))
    return False, 0.0


def test_last_live_stopped_by_action_deadline_still_confirms_its_bests(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch)
    seed_rows(tmp_path)
    monkeypatch.setattr(artifacts, "independent", answer)
    monkeypatch.setattr(deadline, "_supervise", inline_worker)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="live", post_opened=True, started=time.time() - 6900)
        runtime._save(db, state)
    result = deadline.advance(tmp_path, "live", {}, 0)
    assert result["phase"] == "budget_review"
    assert result["exact"]["confirmed"] == 5 and not result["exact"]["owed"]
    assert result["exact"]["best"]["exact"] == 8
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM charges WHERE stage='report' AND recipe='exact'").fetchone()[0] == 1


def test_continuing_live_uses_only_the_ordinary_pass(tmp_path, monkeypatch):
    advance, calls = start(tmp_path, monkeypatch)
    n = len(calls)
    result = advance("live", iterations=1)
    assert result["phase"] == "live"
    assert len(calls) - n <= 3
    assert result["exact"]["confirmed"] < 5
    # When all unseen candidates fail, only three can be checked.
    with runtime._connect(tmp_path, write=True) as db:
        db.execute("DELETE FROM exact_checks")
    rejected = []
    def invalid(*args, **kwargs):
        rejected.append(1)
        return {"valid": False}
    monkeypatch.setattr(artifacts, "independent", invalid)
    assert advance("live", iterations=1)["exact"]["owed"]
    assert len(rejected) == 3


def family(monkeypatch, seconds):
    info = dict(contract_new.FAMILIES["heilbronn-square"], fast_reward=True,
                median_seconds_per_exact_check=seconds)
    monkeypatch.setitem(contract_new.FAMILIES, "timed", info)
    monkeypatch.setattr(contract_new, "_check", lambda c: None)


@pytest.mark.parametrize("seconds,added,capacity", [(1, 32, 16), (60, 720, 6), (72, 720, 5)])
def test_reserve_and_capacity_in_contract_brief_allowance_and_pilot(tmp_path, monkeypatch, seconds, added, capacity):
    family(monkeypatch, seconds)
    path = tmp_path / "contract.json"
    words = contract_new.new("timed", {"count": 13}, target=20, wall=7200, cpus=1, out=path)
    data = json.loads(path.read_text())
    for text in (words, contract_new.brief("timed", data)):
        assert f"{capacity} checks" in text
    assert data["verifier"]["median_seconds_per_exact_check"] == seconds
    state = create(tmp_path / "campaign", monkeypatch, seconds)
    state["post_opened"] = True
    with runtime._connect(tmp_path / "campaign") as db:
        assert lifecycle.budget(state, db, "live", {}, 7200) == 7200 - 300 - added
        assert lifecycle.budget(state, db, "report", {}, 7200) == 7200
    pilot = dict(median_fit_update_seconds=.001, median_verify_seconds=.001, median_sample_seconds=.001,
                 median_nft_update_seconds=.001, calibration_id="test")
    quote = numeric.pilot_price(state, pilot, 8, 2, .001, 1, 1, 1)
    assert quote["reserve_seconds"] == 300 + added
    assert quote["suggested_wall_seconds"] >= 100 * seconds


def test_less_than_five_checks_refuses_contract_before_write(tmp_path, monkeypatch):
    family(monkeypatch, 73)
    with pytest.raises(ValueError, match="fewer than 5"):
        contract_new.new("timed", {"count": 13}, target=20, wall=7200, cpus=1, out=tmp_path / "contract.json")
    assert not (tmp_path / "contract.json").exists()


def test_later_measurement_increases_following_allowances_reserve(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch)
    state["post_opened"] = True
    with runtime._connect(tmp_path, write=True) as db:
        before = lifecycle.budget(state, db, "live", {}, 7200)
        row = dict(key="x", score=3)
        exact.record(db, row, dict(valid=True, score=4), "confirmed", None, 2, 1)
        assert before - lifecycle.budget(state, db, "live", {}, 7200) == 32
        exact.record(db, row, dict(valid=True, score=4), "confirmed", None, .5, 2)
        assert before - lifecycle.budget(state, db, "live", {}, 7200) == 8


def test_undeclared_problem_does_not_spend_or_change_reserve(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch, None, fast=False)
    state["post_opened"] = True
    with runtime._connect(tmp_path, write=True) as db:
        assert lifecycle.budget(state, db, "live", {}, 7200) == 6900
        state.update(phase="budget_review", ended=time.time())
        runtime._save(db, state)
        before = db.execute("SELECT * FROM charges").fetchall()
    deadline.finalize(tmp_path)
    assert state == read(tmp_path)
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT * FROM charges").fetchall() == before


def test_no_time_left_keeps_checks_owed(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch)
    seed_rows(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="budget_review", started=time.time() - 7201)
        runtime._save(db, state)
    monkeypatch.setattr(deadline, "_supervise", lambda *a, **k: pytest.fail("no time left"))
    deadline.finalize(tmp_path)
    assert read(tmp_path)["exact"]["owed"]


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_hard_kill_in_final_pass_keeps_committed_work_and_no_duplicate(tmp_path, monkeypatch, storage):
    state = create(tmp_path, monkeypatch, storage=storage)
    seed_rows(tmp_path, storage)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="budget_review", ended=time.time())
        runtime._save(db, state)
    supervisor = deadline._supervise
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent) + ":" + str(Path(__file__).parents[1] / "src"))
    def short(packet, until):
        expired, cpu = supervisor(packet, min(until, time.monotonic() + 4), worker_module="test_exact_deadlines")
        assert expired
        return expired, cpu
    monkeypatch.setattr(deadline, "_supervise", short)
    deadline.finalize(tmp_path)
    settled = read(tmp_path)
    got = settled["exact"]
    assert got["confirmed"] == 1 and got["owed"]
    monkeypatch.setattr(deadline, "_supervise", lambda *a: pytest.fail("second final pass"))
    deadline.finalize(tmp_path)
    assert read(tmp_path) == settled


@pytest.mark.parametrize("route", ["report", "turn_limit"])
def test_reporting_and_turn_limit_finalize_once(tmp_path, monkeypatch, route):
    state = create(tmp_path, monkeypatch)
    seed_rows(tmp_path)
    monkeypatch.setattr(artifacts, "independent", answer)
    monkeypatch.setattr(deadline, "_supervise", inline_worker)
    if route == "report":
        cli._close_by_report(tmp_path)
    else:
        events = [dict(kind="assistant")] * state["floors"]["marvin_llm"]["turns_max"]
        monkeypatch.setattr(figures, "history", lambda *a: [])
        monkeypatch.setattr(session.prompt, "checked", lambda *a: session.prompt.ROOT)
        def append(path, manifest, events, kind, **kw):
            events.append(dict(kind=kind, **kw))
        session.turn_open(tmp_path / "session", {}, events, append, "active")
        assert "confirmed" in events[-1]["content"]
    assert read(tmp_path)["exact"]["confirmed"] == 5
    deadline.finalize(tmp_path)
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM charges WHERE recipe='exact'").fetchone()[0] == 1


def test_unknown_at_creation_defers_capacity_decision_to_first_measurement(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch, None)
    with runtime._connect(tmp_path, write=True) as db:
        exact.record(db, dict(key="a", score=3), dict(valid=True, score=4), "confirmed", None, 80, 1)
        assert not exact.refresh(state, db)
        assert state["phase"] == "budget_review" and "fewer than 5" in state["stop_reason"]


@pytest.mark.parametrize("median,measured,limit", [(None, 80, 4), (1, 60, 6)])
def test_final_pass_prices_new_timings_after_each_commit(tmp_path, monkeypatch, median, measured, limit):
    state = create(tmp_path, monkeypatch, median)
    seed_rows(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="budget_review", ended=time.time(), stop_reason="hard_wall_deadline")
        runtime._save(db, state)
    monkeypatch.setattr(deadline, "_supervise", inline_worker)
    monkeypatch.setattr(exact, "evaluate", lambda row, replay: (None, "refuted", "invalid", measured))
    deadline.finalize(tmp_path)
    state = read(tmp_path)
    assert state["exact"]["checked"] == limit and state["exact"]["owed"]
    assert state["exact_timing"]["seconds"] == measured
    assert state["exact_timing"]["capacity"] == limit
    assert state["stop_reason"] == "hard_wall_deadline"


def test_partial_pilot_keeps_its_observed_rate_quote(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch)
    with runtime._connect(tmp_path, write=True) as db:
        state["phase"] = "pilot"
        runtime._save(db, state)
    partial = dict(status="incomplete", pilot_only=True, attempts=8)
    monkeypatch.setattr(runtime.source, "execute",
                        lambda *a, **k: dict(complete=False, reason="time_budget", feasibility=partial))
    result = runtime.advance(tmp_path, "pilot", {}, 0)
    assert result["results"]["pilot"]["feasibility"] == partial



def test_exactly_five_checks_fit_at_decimal_boundary():
    assert exact.reserve(1296, 12.96) == (129.6, 5)
    assert exact.minimum_check_clock(12.96) == 1296
    assert exact.reserve(1296, 12.96001)[1] == 4



def test_first_measurement_updates_capacity_seen_by_marvin(tmp_path, monkeypatch):
    state = create(tmp_path, monkeypatch, None)
    seed_rows(tmp_path)
    monkeypatch.setattr(exact, "evaluate", lambda row, replay: (answer(None, None, None, row["object"]),
                                                             "confirmed", None, 60))
    result = runtime.advance(tmp_path, "prior", {}, state["revision"])
    assert result["phase"] != "budget_review"
    assert session.public_summary(result)["final_check_capacity"] == 6
    assert "final_check_capacity" not in read(tmp_path)["contract"]["verifier"]


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_supervised_live_settlement_preserves_last_committed_draws(tmp_path, monkeypatch, storage):
    state = create(tmp_path, monkeypatch, storage=storage)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="live", post_opened=True)
        runtime._save(db, state)
    calls = []
    def supervisor(packet, until):
        args = json.loads(packet.read_bytes())
        if not args.get("final"):
            calls.append("live")
            seed_rows(tmp_path, storage)
            return True, .01
        calls.append("final")
        return inline_worker(packet, until)
    monkeypatch.setattr(deadline, "_supervise", supervisor)
    monkeypatch.setattr(artifacts, "independent", answer)
    result = deadline.advance(tmp_path, "live", {}, state["revision"])
    assert calls == ["live", "final"] and result["stop_reason"] == "hard_wall_deadline"
    assert result["exact"]["confirmed"] == 5 and result["exact"]["best"]["exact"] == 8


if __name__ == "__main__":
    import sys
    def slow(c, record, task, obj, **kwargs):
        if obj != 7:
            time.sleep(60)
        return answer(c, record, task, obj)
    artifacts.independent = slow
    deadline.worker(Path(sys.argv[1]), int(sys.argv[2]))

def test_runtime_create_refuses_four_checks_before_write(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="fewer than 5"):
        create(tmp_path, monkeypatch, seconds=73)
    assert not (tmp_path / runtime.DATABASE).exists()


@pytest.mark.parametrize("phase", ["live", "target_reached", "budget_review", "interrupted", "qualified"])
def test_late_outlier_preserves_phase(tmp_path, monkeypatch, phase):
    state = create(tmp_path, monkeypatch, seconds=60)
    state.update(phase=phase, stop_reason="original")
    with runtime._connect(tmp_path, write=True) as db:
        for i, seconds in enumerate([60, 60, 60, 60, 73]):
            exact.record(db, dict(key=str(i), score=1), dict(score=2), "confirmed", None, seconds, i)
        exact.refresh(state, db)
        assert state["phase"] == phase and state["stop_reason"] == "original"
        assert state["exact_timing"]["capacity"] == 6
        for i in range(5, 10):
            exact.record(db, dict(key=str(i), score=1), dict(score=2), "confirmed", None, 73, i)
        exact.refresh(state, db)
        assert state["phase"] == phase and state["stop_reason"] == "original"
        assert state["exact_timing"]["capacity"] == 4


def test_slow_confirmed_target_keeps_certificate_and_phase(tmp_path, monkeypatch):
    from test_exact_campaign import MATRIX
    state = create(tmp_path, monkeypatch, seconds=60)
    with runtime._connect(tmp_path, write=True) as db:
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 200)
        with pytest.raises(runtime.PublicTarget):
            observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        state.update(phase="target_reached", stop_reason="certified_public_target")
        row = task.verify({"matrix": MATRIX})
        for i in (2, 3):
            exact.record(db, row, row, "confirmed", None, 100, i)
        runtime._save(db, state)
    deadline.finalize(tmp_path)
    got = runtime.inspect(tmp_path)
    assert got["phase"] == "target_reached" and got["stop_reason"] == "certified_public_target"
    assert got["public_certificate_count"] == 1 and got["final_check_capacity"] == 3



def test_pilot_does_not_repeat_the_creation_threshold(tmp_path, monkeypatch):
    s = create(tmp_path, monkeypatch, 60)
    with runtime._connect(tmp_path, write=True) as db:
        exact.record(db, dict(key="a", score=3), dict(valid=True, score=4), "confirmed", None, 1000, 1)
        exact.refresh(s, db)
    pilot = dict(median_fit_update_seconds=.001, median_verify_seconds=.001, median_sample_seconds=.001,
                 median_nft_update_seconds=.001, calibration_id="test")
    quote = numeric.pilot_price(s, pilot, 8, 2, .001, 1, 1, 1)
    assert quote["reserve_seconds"] == 1020
    assert quote["suggested_wall_seconds"] < 100000 and s["phase"] == "prior"


def test_reduced_capacity_is_visible_in_report_and_summary(tmp_path, monkeypatch, capsys):
    from agenticdd import agent_bridge
    state = create(tmp_path, monkeypatch, seconds=60)
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="budget_review", stop_reason="hard_wall_deadline")
        exact.record(db, dict(key="a", score=3), dict(score=4), "confirmed", None, 73, 1)
        runtime._save(db, state)
    events = []
    session.turn_open(tmp_path / "session", {}, [], lambda *a, **k: events.append(k["content"]), "active")
    monkeypatch.setattr(agent_bridge, "_cli", lambda op, root:
                        runtime.inspect(root) if op == "inspect" else {"status": "completed"})
    monkeypatch.setattr(agent_bridge, "_next", lambda *a: None)
    agent_bridge.summary(tmp_path)
    for output in (events[-1], capsys.readouterr().out):
        assert "4 final checks" in output


@pytest.mark.parametrize("initial", [None, 1])
@pytest.mark.parametrize("open_report", [True, False])
def test_interrupted_timing_is_current_and_first_measurement_decided_at_resume(tmp_path, monkeypatch, initial, open_report):
    state = create(tmp_path, monkeypatch, seconds=initial)
    with runtime._connect(tmp_path, write=True) as db:
        exact.record(db, dict(key="a", score=3), None, "refuted", "invalid", 80, 1)
        state.update(phase="interrupted", revision=1, stop_reason="test interruption",
                     interruption=dict(phase="prior", action="prior", revision=1))
        runtime._save(db, state)
    if open_report:
        deadline.finalize(tmp_path)
    got = runtime.inspect(tmp_path)
    assert got["phase"] == "interrupted" and got["stop_reason"] == "test interruption"
    assert got["final_check_capacity"] == 4 and got["exact"]["refuted"] == 1
    resumed = runtime.recover(tmp_path, 1)
    assert resumed["phase"] == ("budget_review" if initial is None else "prior")
    assert resumed["final_check_capacity"] == 4
