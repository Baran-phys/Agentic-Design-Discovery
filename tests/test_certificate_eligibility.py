"""Protocol 6 certificates follow final class ownership in the public ledger."""
from contextlib import contextmanager
import json
import sqlite3

import pytest

from agenticdd.contract import encoded
from agenticdd.core import artifacts, exact, ledger, runtime
from agenticdd.marvin import designs, figures, session, tools
from test_core_host import brief
from test_exact_campaign import MATRIX


def entry(key, score):
    return dict(stage="acquire", key=key, score=score, valid=True, sealed=False,
                object=[key], recipe="default", origin={"split": "train"})


@contextmanager
def campaign(root, *, target=1, mode="qualification", fast=False, storage=None):
    contract = dict(brief(7), discovery_protocol=6, target=target)
    if storage:
        contract["ledger_storage"] = storage
    runtime.create(root, contract, development=True, mode=mode)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        calls = []

        def check(obj):
            calls.append(obj)
            result = task.verify(obj)
            return {k: result[k] for k in ("key", "score", "valid")}

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(type(task), "fast_reward", fast, raising=False)
            observer = runtime._observer(db, state, task, "acquire", "root", lambda: 5, check)

            def draw(sealed=False):
                return observer(task.encode({"matrix": MATRIX}), 0, stage="acquire",
                                sealed=sealed, origin={"split": "heldout" if sealed else "train"})

            yield db, state, draw, calls


@pytest.mark.parametrize("target", [1, 320])
@pytest.mark.parametrize("mode", ["qualification", "discovery"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_sealed_first_never_enters_target_path(tmp_path, target, mode, fast, storage):
    # The matrix has eigenvalues -5 and 2 (six times), hence absolute determinant 320.
    with campaign(tmp_path, storage=storage, target=target, mode=mode, fast=fast) as (db, _, draw, calls):
        first = draw(True)
        second = draw()
        assert first["score"] == second["score"] == 320
        assert first["key"] == second["key"] and first["sealed"] and second["sealed"]
        assert db.execute("SELECT sealed,admitted FROM occurrences ORDER BY id").fetchall() == [(1, 0), (1, 0)]
        assert calls == []
        assert exact.known(db, first["key"]) is None
        assert not db.execute("SELECT 1 FROM certificates").fetchone()
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 0


def test_sealed_candidate_skips_novelty_even_with_fast_reward(tmp_path):
    with campaign(tmp_path, fast=True) as (_, state, draw, calls):
        draw(True)
        state["results"]["fit"] = {"corpus": "missing-synthetic-corpus"}
        assert draw()["sealed"]
        assert not calls


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_session_private_target_cannot_stop_discovery(tmp_path, fast, storage):
    with campaign(tmp_path, storage=storage, mode="discovery", fast=fast) as (db, state, draw, calls):
        key = runtime._task(state).verify({"matrix": MATRIX})["key"]
        state["results"]["acquire"] = {"holdout": [{"key": key}]}
        assert draw()["key"] == key
        assert not calls and exact.known(db, key) is None
        assert not db.execute("SELECT 1 FROM certificates").fetchone()


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_public_first_keeps_one_certificate_and_one_check(tmp_path, storage):
    with campaign(tmp_path, storage=storage) as (db, _, draw, calls):
        assert not draw()["sealed"]
        assert draw(True)["sealed"]
        assert not draw()["sealed"]
        assert len(calls) == 1
        assert db.execute("SELECT count(*) FROM certificates").fetchone() == (1,)
    assert runtime.inspect(tmp_path)["public_certificates"][0]["occurrence"] == 1
    assert tools.read_certificate(tmp_path, 0)["score"] == 320


def test_public_discovery_stops_only_after_commit(tmp_path):
    with campaign(tmp_path, mode="discovery") as (db, _, draw, calls):
        with pytest.raises(runtime.PublicTarget):
            draw()
        assert len(calls) == 1
    assert tools.read_certificate(tmp_path, 0)["score"] == 320


def test_rehearsal_never_certifies(tmp_path):
    with campaign(tmp_path, mode="rehearsal") as (db, _, draw, calls):
        draw()
        assert calls == []
        assert db.execute("SELECT count(*) FROM certificates").fetchone() == (0,)


def test_disagreement_rolls_back_observation_and_class(tmp_path):
    with campaign(tmp_path) as (db, state, _, calls):
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "r", lambda: 5,
                                    lambda obj: {"valid": False})
        with pytest.raises(ValueError, match="disagrees"):
            observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        for table in ("occurrences", "classes", "stage_best", "certificates", "cutoffs"):
            assert not db.execute(f"SELECT 1 FROM {table}").fetchone()


def test_direct_proposal_without_occurrence_remains_readable(tmp_path, monkeypatch):
    with campaign(tmp_path) as (db, state, _, _):
        state["results"]["acquire"] = dict(elite_threshold=321, training=[])
        runtime._save(db, state)
    obj = {"matrix": MATRIX}

    def independent(contract, admission, task, design):
        result = task.verify(design)
        return {k: result[k] for k in ("valid", "score", "key")}

    monkeypatch.setattr(artifacts, "independent", independent)
    checked = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        designs._propose(db, runtime._read(db), checked, obj, "fixture", "pattern")
    assert runtime.inspect(tmp_path)["public_certificates"][0]["occurrence"] is None
    assert tools.read_certificate(tmp_path, 0)["origin"] == "marvin"
    assert runtime.verify(tmp_path, 0)["verified"]


def damaged_history(root, damage, storage=None):
    with campaign(root, storage=storage) as (db, state, draw, _):
        row = draw()
        if damage == "class":
            db.execute("UPDATE classes SET sealed=1")
        elif damage == "occurrence":
            draw(True)
            packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
            db.execute("UPDATE certificates SET packet=?", (encoded(dict(packet, occurrence=2)),))
        elif damage == "private":
            state["results"]["acquire"] = {"holdout": [{"key": row["key"]}]}
            runtime._save(db, state)
        return state


@pytest.mark.parametrize("damage", ["class", "occurrence", "private"])
@pytest.mark.parametrize("reader", ["inspect", "marvin", "operator", "figure"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_historical_certificate_is_refused_before_replay_or_publication(
        tmp_path, reader, damage, monkeypatch, storage):
    state = damaged_history(tmp_path, damage, storage)
    monkeypatch.setattr(artifacts, "independent", lambda *a: pytest.fail("private replay"))
    if reader == "figure":
        class Filtered(Exception):
            pass
        def filtered(path, series, **kw):
            assert kw["best"] is None and not any(series.values())
            raise Filtered
        monkeypatch.setattr(figures, "write", filtered)
        with runtime._connect(tmp_path, write=True) as db, pytest.raises(Filtered):
            figures.generate(db, state)
        return
    before = (tmp_path / runtime.DATABASE).read_bytes()
    if reader == "inspect":
        # Never include the private certificate or its cached best in a summary.
        report = runtime.inspect(tmp_path)
        assert report["public_certificate_count"] == 0
        assert report["public_certificates"] == [{"error": "ineligible certificate"}]
        assert not report.get("exact", {}).get("best")
        assert not report["best_by_stage"]
        assert (tmp_path / runtime.DATABASE).read_bytes() == before
        return
    with pytest.raises(ValueError, match="ineligible certificate"):
        if reader == "marvin":
            tools.read_certificate(tmp_path, 0)
        else:
            runtime.verify(tmp_path, 0)
    assert (tmp_path / runtime.DATABASE).read_bytes() == before


def test_mixed_history_keeps_original_indices(tmp_path):
    with campaign(tmp_path) as (db, state, draw, _):
        draw()
        # Insert a synthetic private class before the valid certificate.
        db.execute("UPDATE certificates SET id=2")
        db.execute("INSERT INTO classes VALUES('private',500,99,1)")
        db.execute("INSERT INTO certificates VALUES(1,'private',?)", (b"unreadable",))
    with pytest.raises(ValueError, match="ineligible certificate"):
        tools.read_certificate(tmp_path, 0)
    assert tools.read_certificate(tmp_path, 1)["score"] == 320
    from agenticdd.core import cli
    handlers = cli.handlers(tmp_path)
    assert handlers["read_certificate"](index=1)["score"] == 320
    overview = handlers["inspect_discovery"]()
    assert overview["public_certificate_count"] == 1
    assert overview["public_certificates"][0] == {"error": "ineligible certificate"}
    assert overview["public_certificates"][1]["score"] == 320
    with pytest.raises(ValueError, match="unknown certificate"):
        tools.read_certificate(tmp_path, 2)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("history", ["new", "existing", "rehearsal"])
def test_session_private_target_is_never_swept_or_ranked(tmp_path, final, history):
    mode = "rehearsal" if history == "rehearsal" else "qualification"
    with campaign(tmp_path, fast=True, mode=mode) as (db, state, draw, calls):
        key = runtime._task(state).verify({"matrix": MATRIX})["key"]
        if history == "existing":
            ledger.append(db, entry(key, 320))
        state["results"]["acquire"] = {"holdout": [{"key": key}]}
        runtime._save(db, state)
        draw()
        ledger.append(db, entry("runner", 2))

        def confirm(obj):
            calls.append(obj)
            return dict(key="runner", score=2, valid=True)

        args = dict(wanted=exact.REPORTED, limit=exact.CHECKS_AT_REPORT,
                    commit_each=True, final_wall=3600) if final else {}
        status = exact.sweep(db, confirm, 1, **args)
        assert calls == [["runner"]]
        assert status["best"]["key"] == "runner" and exact.known(db, key) is None
    assert runtime.inspect(tmp_path)["best_by_stage"]["acquire"]["key"] == "runner"


@pytest.mark.parametrize("damage", ["class", "occurrence", "private"])
def test_fast_figure_rejects_stale_cached_best(tmp_path, damage, monkeypatch):
    state = damaged_history(tmp_path, damage)
    key = runtime._task(state).verify({"matrix": MATRIX})["key"]
    state["exact"] = dict(best=dict(key=key, exact=321, fast=320))
    class Filtered(Exception):
        pass
    def inspect(folder, series, **kw):
        assert kw["best"] is None
        raise Filtered
    monkeypatch.setattr(figures, "write", inspect)
    with runtime._connect(tmp_path, write=True) as db, pytest.raises(Filtered):
        figures.generate(db, state)


def test_old_ineligible_certificate_cannot_terminate_discovery(tmp_path):
    state = damaged_history(tmp_path, "occurrence")
    state["mode"] = "discovery"
    task = runtime._task(state)
    with runtime._connect(tmp_path, write=True) as db:
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 10,
                                    lambda obj: pytest.fail("duplicate replay"))
        with pytest.raises(ValueError, match="ineligible certificate"):
            observe(task.encode({"matrix": MATRIX}), 4, stage="acquire")
        assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone() == (1,)


@pytest.mark.parametrize("initial", ["empty", "public"])
def test_reader_checks_the_same_snapshot_as_the_packet(tmp_path, initial):
    with campaign(tmp_path) as (_, _, draw, _):
        if initial == "public":
            draw()
    with runtime._connect(tmp_path) as reader:
        with runtime._connect(tmp_path, write=True) as db:
            if initial == "empty":
                db.execute("INSERT INTO classes VALUES('private',500,99,1)")
                db.execute("INSERT INTO certificates VALUES(1,'private',?)", (b"unreadable",))
            else:
                state = runtime._read(db)
                key, = db.execute("SELECT objkey FROM certificates").fetchone()
                state["results"]["acquire"] = {"holdout": [{"key": key}]}
                runtime._save(db, state)
        with pytest.raises((ValueError, sqlite3.OperationalError)):
            reader.execute("SELECT packet FROM certificates").fetchall()


def test_inspection_keeps_certificate_and_session_in_one_snapshot(tmp_path, monkeypatch):
    with campaign(tmp_path) as (_, _, draw, _):
        draw()
    with sqlite3.connect(tmp_path / runtime.DATABASE) as db:
        db.execute("PRAGMA journal_mode=WAL")
    overview = ledger.certificate_overview

    def change_after_state(db, state):
        with sqlite3.connect(tmp_path / runtime.DATABASE) as writer:
            writer.execute("UPDATE classes SET sealed=1")
        return overview(db, state)

    monkeypatch.setattr(ledger, "certificate_overview", change_after_state)
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 1
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 0


@pytest.mark.parametrize("score", ["3/2", 7])
def test_private_owner_cannot_set_batch_cutoff(tmp_path, score):
    with campaign(tmp_path) as (db, state, _, _):
        ledger.append(db, entry("private", score))
        state["results"]["acquire"] = {"holdout": [{"key": "private"}]}
        runtime._save(db, state)
        assert ledger.cutoff(db) is None
        ledger.append(db, entry("public", 1), batch_start=True)
        assert ledger.cutoff(db) == (1, "public")


@pytest.mark.parametrize("split", ["holdout", "probe_holdout", "reference_pool", "validation_pool", "elite_reference"])
@pytest.mark.parametrize("owner", [True, False])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_exact_summary_ignores_checks_that_became_private(tmp_path, split, owner, storage):
    with campaign(tmp_path, storage=storage, fast=True) as (db, state, _, _):
        for key, score in (("secret", 320), ("runner", 2)):
            row = entry(key, score)
            if owner or key == "runner":
                ledger.append(db, row, storage=storage)
            exact.record(db, row, row, "confirmed", None, 1, 1)
        state["results"]["acquire"] = {split: [{"key": "secret"}]}
        runtime._save(db, state)
        result = exact.summary(db)
        assert result["best"]["key"] == "runner"
        assert result["checked"] == result["confirmed"] == 1
        assert exact.known(db, "secret") == "confirmed"


@pytest.mark.parametrize("reader", ["inspect", "report"])
@pytest.mark.parametrize("cause", ["private", "sealed"])
def test_stale_exact_best_without_certificate_is_withheld(tmp_path, monkeypatch, reader, cause):
    from agenticdd.core import deadline

    with campaign(tmp_path, fast=True) as (db, state, _, _):
        row = entry("secret", 320)
        ledger.append(db, row)
        exact.record(db, row, row, "confirmed", None, 1, 1)
        state.update(exact=exact.summary(db), exact_timing={"capacity": 16}, phase="budget_review")
        if cause == "private":
            state["results"]["acquire"] = {"holdout": [{"key": "secret"}]}
        else:
            db.execute("UPDATE classes SET sealed=1")
        runtime._save(db, state)
    if reader == "inspect":
        report = runtime.inspect(tmp_path)
        assert report["exact"]["best"] is None
        assert report["best_by_stage"] == {}
    else:
        monkeypatch.setattr(deadline, "finalize", lambda root: None)
        monkeypatch.setattr(figures, "ensure", lambda root: {})
        monkeypatch.setattr(figures, "history", lambda *args: [])
        messages = []
        session.turn_open(tmp_path / "session", {}, [],
                          lambda *args, **kw: messages.append(kw["content"]), "active")
        assert '"best": null' in messages[-1]
        assert '"exact": 320' not in messages[-1]


@pytest.mark.parametrize("damage", ["missing", "key", "invalid", "wrong_id"])
def test_certificate_needs_its_own_valid_public_occurrence(tmp_path, damage):
    with campaign(tmp_path) as (db, _, draw, _):
        draw()
        if damage == "missing":
            db.execute("DELETE FROM classes")
        elif damage == "key":
            db.execute("UPDATE certificates SET packet=json_set(packet,'$.key','other')")
        elif damage == "invalid":
            db.execute("UPDATE occurrences SET row_json=json_set(row_json,'$.valid',0)")
        else:
            db.execute("UPDATE certificates SET packet=json_set(packet,'$.occurrence',900)")
    with pytest.raises(ValueError, match="ineligible certificate"):
        tools.read_certificate(tmp_path, 0)


def test_public_summary_recomputes_counts_shortfall_and_runner(tmp_path):
    with campaign(tmp_path, fast=True) as (db, state, _, _):
        for key, score in (("former", 320), ("lower", 100), ("runner", 2)):
            row = entry(key, score)
            ledger.append(db, row)
            if key == "lower":
                exact.record(db, row, dict(score=1), "refuted", "lower", 1, 1)
            else:
                exact.record(db, row, row, "confirmed", None, 1, 1)
        state["exact"] = exact.summary(db)
        state["results"]["acquire"] = {"holdout": [{"key": "former"}, {"key": "lower"}]}
        runtime._save(db, state)
    before = (tmp_path / runtime.DATABASE).read_bytes()
    assert runtime.inspect(tmp_path)["exact"] == dict(
        checked=1, confirmed=1, refuted=0, largest_shortfall=0, owed=False,
        best=dict(key="runner", fast=2, exact=2),
    )
    assert (tmp_path / runtime.DATABASE).read_bytes() == before


@pytest.mark.parametrize("damage", ["class", "private", "occurrence"])
@pytest.mark.parametrize("reader", ["inspect", "ensure", "history"])
def test_cached_figures_do_not_republish_a_blocked_certificate(tmp_path, damage, reader):
    state = damaged_history(tmp_path, damage)
    with runtime._connect(tmp_path, write=True) as db:
        state["report_figures"] = dict(directory="stale-figures", revision=state["revision"])
        runtime._save(db, state)
    if reader == "inspect":
        assert runtime.inspect(tmp_path)["report_figures"] is None
    elif reader == "ensure":
        receipt = figures.ensure(tmp_path)
        assert receipt["directory"] != "stale-figures"
    else:
        assert figures.history(tmp_path, 0, 10)["total"] == 0


@pytest.mark.parametrize("damage", ["class", "private", "occurrence"])
def test_historical_private_draws_are_excluded_from_public_statistics(tmp_path, damage):
    damaged_history(tmp_path, damage)
    with runtime._connect(tmp_path, write=True) as db:
        ledger.append(db, entry("runner", 2))
    report = runtime.inspect(tmp_path)
    assert report["draws"] == 1
    assert report["best_by_stage"]["acquire"]["key"] == "runner"
    stream, = runtime.read_yields(tmp_path)["streams"]
    assert stream["draws"] == 1 and stream["recipe"] == "default"


@pytest.mark.parametrize("stage", ["live", "pilot"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_no_historical_private_draw_in_public_plots(tmp_path, stage, monkeypatch, storage):
    with campaign(tmp_path, storage=storage) as (db, state, _, _):
        for sealed in (False, True):
            ledger.append(db, dict(entry("private", 320), stage=stage, recipe="learned", sealed=sealed),
                          storage=storage)
        if storage:
            db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE sealed")
        state["results"]["acquire"] = {"holdout": [{"key": "private"}]}
        runtime._save(db, state)

        class Seen(Exception):
            pass

        def inspect(folder, series, **kwargs):
            assert not series.get("first") and not series["chance"]
            raise Seen

        monkeypatch.setattr(figures, "write", inspect)
        with pytest.raises(Seen):
            figures.generate(db, state)


@pytest.mark.parametrize("fitted", [True, False])
def test_private_training_design_blocks_public_figure(tmp_path, monkeypatch, fitted):
    from agenticdd.core import flow

    with campaign(tmp_path) as (db, state, _, _):
        rows = [entry("private", 320)]
        state["results"]["acquire"] = {"training": [] if fitted else rows, "holdout": rows}
        if fitted:
            state["results"]["fit"] = {"checkpoint": "active", "corpus": "fixture"}
            monkeypatch.setattr(flow, "_corpus", lambda state: rows)
        monkeypatch.setattr(figures, "write", lambda *a, **k: pytest.fail("private training legend"))
        with pytest.raises(ValueError, match="ineligible certificate"):
            figures.generate(db, state)


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_batches_do_not_rescan_the_session(tmp_path, storage):
    with campaign(tmp_path, storage=storage, target=321) as (db, state, draw, _):
        state["results"]["acquire"] = {"holdout": [dict(key="other")]}
        runtime._save(db, state)
        scans = []
        db.set_trace_callback(lambda sql: scans.append(sql) if "json_each(s.state" in sql else None)
        for _ in range(257):
            draw()
        assert len(scans) <= 1


def test_clean_inspect_does_not_rerank_the_archive(tmp_path, monkeypatch):
    with campaign(tmp_path, fast=True) as (db, state, _, _):
        row = entry("public", "3/2")
        ledger.append(db, row)
        exact.record(db, row, row, "confirmed", None, 1, 1)
        state["exact"] = exact.summary(db)
        runtime._save(db, state)
    monkeypatch.setattr(ledger, "eligible", lambda *a, **k: pytest.fail("unnecessary ranking"))
    assert runtime.inspect(tmp_path)["exact"]["best"]["key"] == "public"


def test_unsafe_history_cannot_reuse_a_figure_directory_without_receipt(tmp_path, monkeypatch):
    with campaign(tmp_path) as (db, state, _, _):
        ledger.append(db, entry("private", 320))
        state["results"]["acquire"] = {"holdout": [{"key": "private"}]}
        runtime._save(db, state)
    directory = tmp_path / "figures" / f"revision-{state['revision']}"
    directory.mkdir(parents=True)
    receipt = figures.ensure(tmp_path)
    assert tmp_path / receipt["directory"] != directory
    assert not list(directory.iterdir())


def test_inspection_withholds_a_private_training_legend_without_a_class(tmp_path):
    with campaign(tmp_path) as (db, state, _, _):
        rows = [entry("private", 320)]
        state["results"]["acquire"] = {"training": rows, "holdout": rows}
        state["report_figures"] = dict(directory="stale-figures", revision=state["revision"])
        runtime._save(db, state)
    assert runtime.inspect(tmp_path)["report_figures"] is None


def test_filtered_figure_set_stays_available_after_private_draw(tmp_path, monkeypatch):
    with campaign(tmp_path) as (db, state, _, _):
        ledger.append(db, dict(entry("private", 320), stage="pilot"))
        state["results"]["acquire"] = {"holdout": [{"key": "private"}]}
        runtime._save(db, state)

    def write(folder, series, **kwargs):
        assert not series["chance"]
        folder.mkdir()
        for name in figures.NAMES:
            for ext in ("csv", "png", "pdf"):
                (folder / f"{name}.{ext}").touch()
        return {}

    monkeypatch.setattr(figures, "write", write)
    receipt = figures.ensure(tmp_path)
    assert figures.ensure(tmp_path) == receipt
    assert runtime.inspect(tmp_path)["report_figures"] == receipt
    assert figures.history(tmp_path, 0, 10)["total"] == 0

@pytest.mark.parametrize("reason", ["threshold", "cap", "staged"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_direct_origin_survives_later_private_draw(tmp_path, reason, storage):
    with campaign(tmp_path, storage=storage) as (db, s, _, _):
        if reason != "staged":
            s["results"]["acquire"] = dict(training=[], elite_threshold=321 if reason == "threshold" else 319)
        runtime._save(db, s)
    obj = {"matrix": MATRIX}
    proposal = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        s = runtime._read(db)
        designs._propose(db, s, proposal, obj, "fixture", "pattern")
        runtime._save(db, s)
        assert not proposal["public"]["added"]
        assert proposal["public"]["staged"] == (reason == "staged")
        assert len(ledger.eligible(db)) == int(reason == "staged")
    assert tools.read_certificate(tmp_path, 0)["score"] == 320
    with runtime._connect(tmp_path, write=True) as db:
        s = runtime._read(db)
        t = runtime._task(s)
        observe = runtime._observer(db, s, t, "acquire", "root", lambda: 5)
        row = observe(t.encode(obj), 0, stage="acquire", sealed=True, origin={"split": "holdout"})
        assert row["sealed"] and len(ledger.eligible(db)) == int(reason == "staged")
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 1
    assert tools.read_certificate(tmp_path, 0)["origin"] == "marvin"
    assert runtime.verify(tmp_path, 0)["verified"]
    with runtime._connect(tmp_path, write=True) as db:
        s["results"]["acquire"] = {"holdout": [{"key": row["key"]}]}
        runtime._save(db, s)
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 0


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_direct_private_first_has_no_certificate(tmp_path, storage):
    with campaign(tmp_path, storage=storage) as (_, _, draw, _):
        draw(True)
    obj = {"matrix": MATRIX}
    checked = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        designs._propose(db, runtime._read(db), checked, obj, "fixture", "pattern")
    assert not checked["public"].get("certificate")
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 0

@pytest.mark.parametrize("damage", ["none", "revision", "event", "score", "owner", "object", "duplicate", "check", "origin"])
def test_legacy_direct_collision_needs_independent_chronology(tmp_path, damage):
    obj = {"matrix": MATRIX}
    with campaign(tmp_path) as (db, s, _, _):
        s["results"]["acquire"] = dict(training=[], elite_threshold=321)
        runtime._save(db, s)
    verified = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        designs._propose(db, state, verified, obj, "fixture", "pattern")
        audit = dict(valid=True, rewards=verified["public"]["rewards"], added=False, staged=False,
                     source="pattern", evaluation_reason="fixture")
        audit["reason"] = "duplicate class" if damage == "duplicate" else "below the elite threshold"
        if damage == "score":
            audit["rewards"] = {"score": 999}
        tools.record(db, state, "evaluate_design" if damage == "event" else "propose_design", audit)
        db.execute("DROP TABLE IF EXISTS direct_origins")
        if damage == "revision":
            state["revision"] = 0
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 5)
        observe(task.encode(obj), 0, stage="acquire", sealed=True, origin={"split": "holdout"})
        if damage == "owner":
            db.execute("UPDATE classes SET row_id=999")
        if damage in ("object", "check", "origin"):
            packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
            if damage == "object":
                packet["object"] = {}
            elif damage == "check":
                packet["independent"].pop("score")
            else:
                packet["origin"] = None
            db.execute("UPDATE certificates SET packet=?", (encoded(packet),))
    assert runtime.inspect(tmp_path)["public_certificate_count"] == int(damage == "none")
    if damage == "none":
        assert runtime.verify(tmp_path, 0)["verified"]
    else:
        with pytest.raises(ledger.IneligibleCertificate):
            tools.read_certificate(tmp_path, 0)



def test_operator_releases_snapshot_before_slow_replay(tmp_path, monkeypatch):
    with campaign(tmp_path) as (_, _, draw, _):
        draw()
    def replay(c, record, task, obj):
        with runtime._connect(tmp_path, write=True) as db:
            db.execute("PRAGMA busy_timeout=0")
            runtime._save(db, runtime._read(db))
            db.commit()
        return {k: task.verify(obj)[k] for k in ("key", "score", "valid")}
    monkeypatch.setattr(artifacts, "independent", replay)
    assert runtime.verify(tmp_path, 0)["verified"]


@pytest.mark.parametrize("damage", ["receipt", "packet"])
def test_compact_direct_certificate_needs_original_identity(tmp_path, damage):
    with campaign(tmp_path, storage="compact-v1") as (db, state, _, _):
        state["results"]["acquire"] = dict(elite_threshold=321, training=[])
        runtime._save(db, state)
    obj = {"matrix": MATRIX}
    proposal = designs._worker_result(tmp_path, obj, True)
    with runtime._connect(tmp_path, write=True) as db:
        designs._propose(db, runtime._read(db), proposal, obj, "fixture", "pattern")
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 1
    with runtime._connect(tmp_path, write=True) as db:
        if damage == "receipt":
            db.execute("DELETE FROM direct_origins")
        else:
            packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
            packet["origin"]["source"] = "different"
            db.execute("UPDATE certificates SET packet=?", (encoded(packet),))
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 0
