"""One certificate policy across qualification, the two target paths and both readers."""

import json

import pytest

from agenticdd.core import artifacts, runtime
from agenticdd.marvin import designs, tools
from test_core_host import brief
from test_exact_campaign import MATRIX, observer


@pytest.mark.parametrize("valid", ["false", 1])
def test_malformed_validity_cannot_signal_a_public_target(tmp_path, monkeypatch, valid):
    with observer(tmp_path, monkeypatch, lambda row: dict(valid=valid, key=row["key"], score=row["score"]),
                  mode="discovery") as (db, observe, task):
        observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0
        assert db.execute("SELECT verdict FROM exact_checks").fetchone()[0] == "refuted"


def test_protocol_five_preserves_strict_replay(tmp_path, monkeypatch):
    runtime.create(tmp_path, dict(brief(7), discovery_protocol=5, target=1), development=True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        monkeypatch.setattr(type(task), "fast_reward", True, raising=False)
        def higher(obj):
            row = task.verify(obj)
            return dict(valid=True, key=row["key"], score=row["score"] + 1)
        observe = runtime._observer(db, state, task, "acquire", "fixture", lambda: 10, higher)
        with pytest.raises(ValueError, match="independent target"):
            observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='exact_checks'").fetchone()


def test_stored_check_and_independent_replay_agree(tmp_path, monkeypatch):
    def higher(row):
        return dict(valid=True, key=row["key"], score=row["score"] + 3)
    with observer(tmp_path, monkeypatch, higher) as (db, observe, task):
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
    cert = runtime.verify(tmp_path, 0)
    assert cert["independent"]["score"] == row["score"] + 3
    monkeypatch.setattr(artifacts, "independent", lambda *a: pytest.fail("unexpected replay"))
    public = tools.read_certificate(tmp_path, 0)
    assert public["score"] == row["score"] and public["checked_score"] == row["score"] + 3
    assert not {"object", "key", "independent", "witness", "raw"} & public.keys()
    with runtime._connect(tmp_path, write=True) as db:
        packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        packet["independent"]["score"] += 1
        db.execute("UPDATE certificates SET packet=?", (json.dumps(packet),))
    with pytest.raises(ValueError, match="certificate"):
        tools.read_certificate(tmp_path, 0)


@pytest.mark.parametrize("delta", [3, -1])
def test_direct_proposal_records_the_same_verdict(tmp_path, monkeypatch, delta):
    with observer(tmp_path, monkeypatch, lambda row: dict(valid=True, key=row["key"], score=row["score"] + delta)):
        pass
    obj = {"matrix": MATRIX}
    verified = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        designs._propose(db, state, verified, obj, "test", "pattern")
        runtime._save(db, state)
        outcome = db.execute("SELECT verdict FROM exact_checks").fetchone()[0]
        assert outcome == ("confirmed" if delta > 0 else "refuted")
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == int(delta > 0)
    if delta > 0:
        assert tools.read_certificate(tmp_path, 0)["checked_score"] == verified["row"]["score"] + delta


def test_wheel_qualification_keeps_equivalence_and_allows_cautious_rewards():
    checked = [dict(valid=True, key="x", score=9), {"valid": False}, dict(valid=True, key="x", score=9)]
    actual = [dict(checked[0], score=10), {"valid": False}, dict(checked[2], score=10)]
    assert artifacts.qualified(checked, actual, fast=True)
    assert not artifacts.qualified(checked, actual, fast=False)
    for wrong in [dict(actual[0], valid="false"), dict(actual[0], key="y"), dict(actual[0], score=8),
                  dict(actual[0], score=11)]:
        assert not artifacts.qualified(checked, [wrong, *actual[1:]], fast=True)



@pytest.mark.parametrize("best", [None, dict(exact=10, fast=9)])
def test_reporting_distinguishes_computed_values_from_fast_distribution(tmp_path, monkeypatch, capsys, best):
    from agenticdd import agent_bridge
    from agenticdd.marvin import figures
    runtime.create(tmp_path, dict(brief(7), discovery_protocol=6), development=True)
    display = dict(label="height (numerical)", divide_by=10)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state.update(exact=dict(best=best, confirmed=int(bool(best)), refuted=1, owed=True), reward_display=display)
        db.execute("INSERT INTO certificates(objkey,packet) VALUES('a',?)", (json.dumps(dict(score=20, key="a", stage="propose_design", occurrence=None)),))
        monkeypatch.setattr(figures, "_display", lambda s: display)
        class Done(Exception):
            pass
        def inspect(folder, series, **kwargs):
            assert kwargs["best"] == (10 if best else None)
            assert "fast reward" in kwargs["display"]["label"].lower()
            assert "computed" in kwargs["best_label"].lower()
            raise Done
        monkeypatch.setattr(figures, "write", inspect)
        with pytest.raises(Done):
            figures.generate(db, state)
    monkeypatch.setattr(agent_bridge, "_cli", lambda action, root: state if action == "inspect" else {"status": "completed"})
    monkeypatch.setattr(agent_bridge, "_next", lambda *a: None)
    agent_bridge.summary(tmp_path)
    text = capsys.readouterr().out
    assert "exact value" not in text and "refuted" in text and "owed" in text
    if best:
        assert "0.9" in text and "height (numerical)" in text and "computed" in text



@pytest.mark.parametrize("damage", ["identity", "threshold"])
def test_fast_certificate_is_bound_to_its_target_and_database_class(tmp_path, monkeypatch, damage):
    from agenticdd.contract import digest
    with observer(tmp_path, monkeypatch, lambda row: dict(valid=True, key=row["key"], score=row["score"] + 1)) as (db, observe, task):
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        if damage == "identity":
            db.execute("UPDATE certificates SET objkey='wrong'")
        else:
            state = runtime._read(db)
            state["contract"]["target"] = row["score"] + 2
            runtime._save(db, state)
            packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
            packet["contract_sha256"] = digest(state["contract"])
            db.execute("UPDATE certificates SET packet=?", (json.dumps(packet),))
    for reader in (tools.read_certificate, runtime.verify):
        with pytest.raises(ValueError, match="certificate"):
            reader(tmp_path, 0)




@pytest.mark.parametrize("direct", [True, False])
def test_checker_sees_the_certificate_object_even_if_verifier_normalizes(tmp_path, monkeypatch, direct):
    obj = {"matrix": MATRIX}
    with observer(tmp_path, monkeypatch, lambda row: None) as (db, observe, task):
        original = runtime._verification
        def normalized(*args):
            return dict(original(*args), object={"normalized": True})

        seen = []
        def check(c, record, task, design, **kwargs):
            seen.append(design)
            return {"valid": False}

        monkeypatch.setattr(runtime, "_verification", normalized)
        monkeypatch.setattr(artifacts, "independent", check)
        if direct:
            designs._worker_result(tmp_path, obj, True)
        else:
            observe(task.encode(obj), 0, stage="acquire")
        assert seen == [obj]



def test_declared_numerical_status_overrides_plain_display_label(tmp_path, monkeypatch, capsys):
    from agenticdd import agent_bridge
    from agenticdd.marvin import figures
    contract = dict(brief(7), discovery_protocol=6)
    cls = type(artifacts.resolve(contract))
    monkeypatch.setattr(cls, "fast_reward", True, raising=False)
    monkeypatch.setattr(cls, "numerical", True, raising=False)
    runtime.create(tmp_path, contract, development=True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["exact"] = dict(confirmed=1, refuted=1, owed=True, largest_shortfall=3,
                              best=dict(key="secret", fast=7, exact=9))
        runtime._save(db, state)
    summary = runtime.inspect(tmp_path)
    monkeypatch.setattr(agent_bridge, "_cli", lambda action, root: summary if action == "inspect" else {"status": "completed"})
    monkeypatch.setattr(agent_bridge, "_next", lambda *a: None)
    display = dict(label="height", divide_by=10)
    monkeypatch.setattr(agent_bridge, "_display", lambda root: display)
    agent_bridge.summary(tmp_path)
    text = capsys.readouterr().out
    assert "computed value" in text and "exact value" not in text and "shortfall" in text
    assert "secret" not in text
    monkeypatch.setattr(figures, "_display", lambda s: display)
    class Done(Exception):
        pass
    def inspect(*args, **kwargs):
        assert "computed" in kwargs["best_label"]
        raise Done
    monkeypatch.setattr(figures, "write", inspect)
    with runtime._connect(tmp_path) as db, pytest.raises(Done):
        figures.generate(db, state)



def test_slow_first_proposal_records_confirmation_and_stops_for_target(tmp_path, monkeypatch):
    def higher(row):
        return dict(valid=True, key=row["key"], score=row["score"] + 1)

    with observer(tmp_path, monkeypatch, higher, mode="discovery"):
        pass
    obj = {"matrix": MATRIX}
    proposal = designs._worker_result(tmp_path, obj, True)
    proposal["evidence"]["seconds"] = 80
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        designs._propose(db, state, proposal, obj, "test", "pattern")
        assert state["exact"]["confirmed"] == 1
        assert state["phase"] == "target_reached" and state["stop_reason"] == "target proposed by Marvin"



def test_terminal_proposal_returns_settled_confirmation_status(tmp_path, monkeypatch):
    from agenticdd.core import deadline, exact
    from agenticdd.marvin import figures
    from agenticdd.core import ledger

    with observer(tmp_path, monkeypatch, lambda row: None, mode="discovery") as (db, _, task):
        for seed in range(8):
            _, _, _, row = runtime._verify_proposal(task, task.prior(seed), seed, runtime._read(db))
            assert row["valid"]
            ledger.append(db, dict(row, stage="prior", recipe="r", origin={}, sealed=False), batch_start=True)
    def check(c, record, task, obj, **kwargs):
        if obj != {"matrix": MATRIX}:
            return {"valid": False}
        row = task.verify(obj)
        return dict(valid=True, key=row["key"], score=row["score"])
    def supervise(packet, until, **kwargs):
        args = json.loads(packet.read_bytes())
        if args.get("final"):
            deadline.final_pass(args)
        else:
            result = designs._worker_result(tmp_path, args["object"], args["proposed"], until)
            packet.with_suffix(".result").write_text(json.dumps({"result": result}))
        return False, 0
    monkeypatch.setattr(artifacts, "independent", check)
    monkeypatch.setattr(figures, "ensure", lambda *a: {})
    monkeypatch.setattr(deadline, "_supervise", supervise)
    result = designs.propose_design(tmp_path, {"matrix": MATRIX}, "test", "pattern")
    assert result["exact"] == exact.public_summary(runtime.inspect(tmp_path)["exact"])
    assert result["exact"]["refuted"] == 8

@pytest.mark.parametrize("route", ["draw", "proposal"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_final_pass_completes_pending_target_certificate(tmp_path, monkeypatch, route, storage):
    from agenticdd.core import deadline, exact
    from test_exact_deadlines import create, inline_worker
    state = create(tmp_path, monkeypatch, seconds=60, storage=storage)
    obj = {"matrix": MATRIX}
    with runtime._connect(tmp_path, write=True) as db:
        task = runtime._task(state)
        if route == "draw":
            draw = runtime._observer(db, state, task, "acquire", "root", lambda: .001)
            draw(task.encode(obj), 0, stage="acquire")
        else:
            state["results"]["acquire"] = dict(training=[], elite_threshold=321)
            packet = designs._worker_result(tmp_path, obj, True, defer_fast=True)
            designs._propose(db, state, packet, obj, "fixture", "pattern", remaining=lambda: .001)
        assert not db.execute("SELECT 1 FROM certificates").fetchone()
        state.update(phase="budget_review", stop_reason="hard_wall_deadline")
        runtime._save(db, state)
        assert exact.summary(db, exact.REPORTED)["owed"]
    monkeypatch.setattr(deadline, "_supervise", inline_worker)
    deadline.finalize(tmp_path)
    deadline.finalize(tmp_path)
    got = runtime.inspect(tmp_path)
    assert got["stop_reason"] == "hard_wall_deadline"
    assert got["public_certificate_count"] == 1
    assert got["exact"]["confirmed"] == 1 and not got["exact"]["owed"]
    assert tools.read_certificate(tmp_path, 0)["checked_score"] == 320
    assert runtime.verify(tmp_path, 0)["verified"]
    assert got["public_certificates"][0]["object"] == obj


def test_known_short_allowance_never_starts_an_ordinary_check(tmp_path, monkeypatch):
    from agenticdd.core import exact
    from test_exact_deadlines import create, seed_rows
    state = create(tmp_path, monkeypatch, seconds=60)
    seed_rows(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        summary = exact.sweep(db, lambda _: pytest.fail("insufficient allowance"), 1,
                              remaining=lambda: 59.9, state=state)
    assert summary["owed"] and summary["checked"] == 0



@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_deferred_claim_survives_timeout_and_is_rechecked_for_privacy(tmp_path, monkeypatch, storage):
    import subprocess
    from agenticdd.core import exact
    from test_exact_deadlines import create
    state = create(tmp_path, monkeypatch, storage=storage)
    with runtime._connect(tmp_path, write=True) as db:
        task = runtime._task(state)
        def timeout(obj):
            raise subprocess.TimeoutExpired("synthetic replay", 1)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 10, timeout)
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        assert exact.known(db, row["key"]) is None and exact.summary(db)["owed"]
        state["results"]["acquire"] = dict(holdout=[row])
        runtime._save(db, state)
        result = exact.sweep(db, lambda _: pytest.fail("private replay"), 1, state=state)
        assert not result["owed"] and not result["checked"]
        assert not db.execute("SELECT 1 FROM certificates").fetchone()


def test_pending_target_precedes_already_confirmed_top_five(tmp_path, monkeypatch):
    from agenticdd.core import exact, ledger
    from test_exact_deadlines import create
    state = create(tmp_path, monkeypatch)
    with runtime._connect(tmp_path, write=True) as db:
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: .001)
        observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        for i in range(5):
            item = dict(key=str(i), object=i, score=400+i, valid=True, sealed=False,
                        stage="live", recipe="r/learned", origin={})
            ledger.append(db, item, batch_start=True)
            exact.record(db, item, item, "confirmed", None, .01, 1)
        assert exact.summary(db, 5)["owed"]
        result = exact.sweep(db, task.verify, 1, limit=1, wanted=5, state=state, final_wall=7200)
        assert not result["owed"] and result["confirmed"] == 6
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 1


@pytest.mark.parametrize("boundary", ["INSERT ON certificates", "DELETE ON pending_targets"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_failed_settlement_never_commits_partial_verdict(tmp_path, monkeypatch, boundary, storage):
    import sqlite3
    from agenticdd.core import certificates, exact
    from test_exact_deadlines import create
    state = create(tmp_path, monkeypatch, storage=storage)
    with runtime._connect(tmp_path, write=True) as db:
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: .001)
        observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        claim, = certificates.pending(db)
        db.execute(f"CREATE TRIGGER damage BEFORE {boundary} BEGIN SELECT RAISE(ABORT,'boundary'); END")
        with pytest.raises(sqlite3.IntegrityError, match="boundary"):
            certificates.settle(db, claim, exact.evaluate(claim, task.verify))
        db.commit()  # The outer action must still be free to commit its interruption.
        assert exact.known(db, claim["key"]) is None
        assert certificates.pending(db) == [claim]
        assert not db.execute("SELECT 1 FROM certificates").fetchone()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='exact_durations'").fetchone():
            assert not db.execute("SELECT 1 FROM exact_durations").fetchone()
