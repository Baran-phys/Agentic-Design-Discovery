"""Protocol 6 report and receipt regressions on synthetic public observations."""
import json

import pytest

from agenticdd.core import cli, flow, runtime, source
from agenticdd.marvin import designs, figures, session, tools
from test_certificate_eligibility import campaign, entry
from test_exact_campaign import MATRIX


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_saved_figure_expiry_is_read_only_and_preserves_status(tmp_path, storage, monkeypatch):
    with campaign(tmp_path, storage=storage) as (db, s, _, _):
        s["phase"] = "live"
        tools.record(db, s, "live", dict(complete=True))
    receipt = figures.ensure(tmp_path)
    # Reopen the state saved by 1.3.0 after a question and its answer.
    tools.ask_mathematician(tmp_path, "Continue?", "Block complete.", "Wait.")
    tools.steer(tmp_path, "Continue.")
    (tmp_path / "host").mkdir(exist_ok=True)
    message = "Accepted report"
    monkeypatch.setattr(cli.host, "status", lambda p: dict(status="completed", final_message=message))
    before = (tmp_path / runtime.DATABASE).read_bytes()
    files = set((tmp_path / "figures").rglob("*"))
    for _ in range(2):
        snapshot = runtime.inspect(tmp_path)
        assert snapshot["revision"] == receipt["revision"] + 2
        assert snapshot["report_figures"] is None
        assert "report_warning" not in snapshot
        assert figures.history(tmp_path, 0, 10)["total"] == 0
        assert cli.session(tmp_path, "status")["final_message"] == message
    assert (tmp_path / runtime.DATABASE).read_bytes() == before
    assert set((tmp_path / "figures").rglob("*")) == files
    current = figures.ensure(tmp_path)
    assert current["revision"] == snapshot["revision"]
    assert current == runtime.inspect(tmp_path)["report_figures"]
    assert (tmp_path / receipt["directory"] / "boosting.csv").is_file()


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_new_acquisition_and_fit_retire_previous_plots(tmp_path, storage, monkeypatch):
    with campaign(tmp_path, storage=storage, mode="discovery") as (db, s, _, _):
        s.update(phase="live", frozen_recipe={"radius": .25}, post_opened=True)
        s["results"]["acquire"] = dict(training=[], holdout=[])
        s["results"]["fit"] = dict(checkpoint="earlier", corpus=flow._store_corpus(s, []))
        s["profile"].update(batch_min=1, batch_default=1, batch_fraction_max=1)
        runtime._save(db, s)
    receipt = figures.ensure(tmp_path)
    row = dict(entry("train", 320), object={"matrix": MATRIX})
    data = dict(complete=True, training=[row], holdout=[], elite_threshold=0)
    monkeypatch.setattr(source, "execute", lambda action, *a: data if action == "acquire" else dict(complete=True))
    acquired = runtime.advance(tmp_path, "acquire", {}, 0)
    assert acquired["phase"] == "learnability"
    assert runtime.advance(tmp_path, "learnability", {}, 1)["phase"] == "fit"
    figures.ensure(tmp_path)
    corpus = flow._store_corpus(s, [row])
    monkeypatch.setattr(flow, "execute", lambda *a: dict(complete=True, checkpoint="new", corpus=corpus))
    fitted = runtime.advance(tmp_path, "fit", {}, 2)
    assert fitted["phase"] == "screen"
    for snapshot in (acquired, fitted):
        assert snapshot["report_figures"] is None and "report_warning" not in snapshot
    assert (tmp_path / receipt["directory"] / "capture.csv").is_file()
    (tmp_path / "fit-corpora" / corpus).unlink()
    assert "corpus" in runtime.inspect(tmp_path)["report_warning"]


@pytest.mark.parametrize("damage", ["before", "during", None])
def test_retirement_rechecks_files_and_charges_validation(tmp_path, monkeypatch, damage):
    with campaign(tmp_path, mode="discovery") as (db, s, _, _):
        s["phase"] = "acquire"
        runtime._save(db, s)
    receipt = figures.ensure(tmp_path)
    path = tmp_path / receipt["directory"] / "capture.csv"
    if damage == "before":
        path.unlink()

    def acquire(*args):
        if damage == "during":
            path.unlink()
        return dict(complete=True, training=[entry("train", 1)], holdout=[])

    # One second of supervisor startup and one for each corpus validation.
    clock = 1
    read = figures._training_rows

    def timed_read(state):
        nonlocal clock
        clock += 1
        return read(state)

    monkeypatch.setattr(source, "execute", acquire)
    monkeypatch.setattr(figures, "_training_rows", timed_read)
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: clock)
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock)
    result = runtime.advance(tmp_path, "acquire", {}, 0, supervisor_started=0, hard_deadline=60)
    assert result["phase"] == "learnability"
    if damage:
        assert "withheld" in result["report_warning"]
    else:
        with runtime._connect(tmp_path) as db:
            assert db.execute("SELECT SUM(wall) FROM charges WHERE stage='acquire'").fetchone() == (3,)
            assert runtime._read(db)["history"][-1]["wall_seconds"] == 3


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_ordinary_exact_settlement_expires_old_figures(tmp_path, storage, monkeypatch):
    with campaign(tmp_path, storage=storage, mode="discovery") as (db, s, _, _):
        s["phase"] = "prior"
        runtime._save(db, s)
    monkeypatch.setattr(type(runtime._task(s)), "fast_reward", True, raising=False)
    figures.ensure(tmp_path)
    result = runtime.advance(tmp_path, "prior", {}, 0)
    assert "exact" in result and result["report_figures"] is None
    assert "report_warning" not in result


@pytest.mark.parametrize("damage", ["binding", "exact", "future", "appendix", "private",
                                    "boosting.csv", "boosting-counts.pdf", "capture-counts.png"])
def test_revision_drift_cannot_mask_damage(tmp_path, monkeypatch, damage):
    with campaign(tmp_path) as (db, s, draw, _):
        row = draw()
        s["results"]["screen"] = dict(
            plausible=True, probe_radius=0.25, radius_sweep=dict(
                criterion="wins", cells=[dict(radius=0.25, checkpoint="a", arms={})]))
        runtime._save(db, s)
    receipt = figures.ensure(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        if damage == "binding":
            state["figure_exclusions"] = "invalid"
        elif damage == "exact":
            state["exact"] = dict(owed=True, best=None)
        elif damage == "future":
            state["report_figures"]["revision"] = 9
        elif damage == "private":
            state["results"]["acquire"] = dict(holdout=[dict(key=row["key"])])
        elif damage == "appendix":
            (tmp_path / receipt["radius_sweep"]).unlink()
        else:
            (tmp_path / receipt["directory"] / damage).unlink()
        tools.record(db, state, "ask_mathematician", dict(paused=False))
    (tmp_path / "host").mkdir(exist_ok=True)
    monkeypatch.setattr(cli.host, "status", lambda p: dict(status="completed", final_message="unsafe"))
    snapshot = runtime.inspect(tmp_path)
    assert snapshot["report_figures"] is None and snapshot["report_warning"]
    if damage == "private":
        assert "Ineligible historical evidence" in snapshot["report_warning"]
    assert "final_message" not in cli.session(tmp_path, "status")
    assert not figures.history(tmp_path, 0, 10)["rows"]


@pytest.mark.parametrize("bad", [None, False, [], {}, "missing"])
def test_malformed_receipt_cannot_bypass_a_stored_binding(tmp_path, bad):
    with campaign(tmp_path):
        pass
    old = figures.ensure(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        if bad == "missing":
            del state["report_figures"]
        else:
            state["report_figures"] = bad
        runtime._save(db, state)
    assert runtime.inspect(tmp_path)["report_warning"]
    assert not figures.history(tmp_path, 0, 10)["rows"]
    fresh = figures.ensure(tmp_path)
    assert fresh["directory"] != old["directory"]
    assert runtime.inspect(tmp_path)["report_figures"] == fresh


@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_live_reacquire_incomplete_fit_keeps_readers_open(tmp_path, storage):
    with campaign(tmp_path, storage=storage) as (db, s, _, _):
        s.update(phase="live", frozen_recipe={"radius": .25})
        s["results"]["fit"] = dict(checkpoint="earlier", corpus=flow._store_corpus(s, []))
        assert "acquire" in runtime.actions(s)
        runtime._save(db, s)
    previous = figures.ensure(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        s = runtime._read(db)
        training = [entry("train", 4)]
        for action, settings, result in [
            ("acquire", {"evaluations_per_root": 100}, dict(complete=True, training=training)),
            ("learnability", {}, dict(complete=True)),
            ("fit", {}, dict(complete=False, reason="fit_budget", checkpoint=None,
                             corpus=flow._store_corpus(s, [entry("unfinished", 8)]))),
        ]:
            s["results"][action] = result
            runtime._transition(s, action, settings, result, s["phase"])
            s["revision"] += 1
        runtime._save(db, s)
    assert runtime.inspect(tmp_path)["report_figures"] is None
    assert cli.tools_for(tmp_path) and cli.handlers(tmp_path)["inspect_discovery"]()["phase"] == "budget_review"
    assert figures._training_rows(s) == training
    checked = designs._worker_result(tmp_path, {"matrix": MATRIX}, True)
    assert not checked["in_fitted_corpus"]
    assert session.turn_open(tmp_path / "session", {}, [], lambda *a, **k: None, "active") == "report"
    assert runtime.inspect(tmp_path)["report_figures"]["revision"] > previous["revision"]


def test_failed_refit_cannot_replace_active_corpus(tmp_path):
    with campaign(tmp_path) as (db, s, draw, _):
        key = runtime._task(s).verify({"matrix": MATRIX})["key"]
        s["results"].update(
            fit=dict(revision=1, checkpoint="active", corpus=flow._store_corpus(s, [entry(key, 320)])),
            refit=dict(revision=2, checkpoint=None, corpus=flow._store_corpus(s, [])),
        )
        draw()
        packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        assert packet["novelty"]["in_fitted_corpus"] is True


@pytest.mark.parametrize("damage", ["missing", "digest"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_corrupt_active_fit_does_not_break_inspection(tmp_path, damage, storage):
    with campaign(tmp_path, storage=storage) as (db, s, _, _):
        ref = flow._store_corpus(s, [entry("a", 9)])
        s["results"]["fit"] = dict(checkpoint="active", corpus=ref)
        runtime._save(db, s)
    figures.ensure(tmp_path)
    path = tmp_path / "fit-corpora" / ref
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"[]")
    summary = runtime.inspect(tmp_path)
    assert summary["report_figures"] is None and "corpus" in summary["report_warning"]
    assert "directory" not in figures.ensure(tmp_path)
    with pytest.raises((OSError, ValueError)):
        flow._corpus(s)


@pytest.mark.parametrize("damage", ["class", "occurrence", "private"])
@pytest.mark.parametrize("storage", [None, "compact-v1"])
def test_legacy_mixed_history_opens_filtered_report(tmp_path, damage, storage):
    from test_certificate_eligibility import damaged_history

    state = damaged_history(tmp_path, damage, storage)
    unsafe = tmp_path / "figures" / "revision-0"
    unsafe.mkdir(parents=True)
    (unsafe / "boosting.csv").write_text("STALE-PRIVATE-DATA")
    with runtime._connect(tmp_path, write=True) as db:
        state.update(phase="target_reached", stop_reason="certified_public_target",
                     report_figures=dict(directory="figures/revision-0", revision=0))
        runtime._save(db, state)
    summary = runtime.inspect(tmp_path)
    assert summary["public_certificate_count"] == 0
    assert summary["report_figures"] is None
    assert "withheld" in summary["report_warning"]
    messages = []
    assert session.turn_open(tmp_path / "session", {}, [],
                             lambda *a, **k: messages.append(k["content"]), "active") == "report"
    assert "withheld" in messages[-1]
    assert "STALE-PRIVATE-DATA" not in messages[-1]
    assert runtime.inspect(tmp_path)["phase"] == "target_reached"
    safe = figures.ensure(tmp_path)
    assert tmp_path / safe["directory"] != unsafe
    assert (unsafe / "boosting.csv").read_text() == "STALE-PRIVATE-DATA"
    assert figures.ensure(tmp_path) == safe
    assert runtime.inspect(tmp_path)["report_figures"] == safe
    assert "STALE-PRIVATE-DATA" not in json.dumps(figures.history(tmp_path, 0, 10))


def test_affected_status_omits_prior_narrative(tmp_path, monkeypatch):
    from test_certificate_eligibility import damaged_history
    damaged_history(tmp_path, "class")
    (tmp_path / "host").mkdir(exist_ok=True)
    monkeypatch.setattr(cli.host, "status", lambda p: {"status": "completed", "final_message": "stale target"})
    result = cli.session(tmp_path, "status")
    assert result["status"] == "completed" and "stale target" not in json.dumps(result)
    assert "withheld" in result["report_warning"]


def test_receipt_rejects_escape_and_missing_appendix(tmp_path):
    with campaign(tmp_path) as (db, s, _, _):
        s["report_figures"] = dict(directory="../outside", revision=0, capture_evidence="../other.md")
        runtime._save(db, s)
    assert runtime.inspect(tmp_path)["report_figures"] is None
    assert figures.history(tmp_path, 0, 10)["total"] == 0



def test_copied_receipt_cannot_validate_files_under_a_different_root(tmp_path):
    import shutil
    original = tmp_path / "first"
    with campaign(original):
        pass
    receipt = figures.ensure(original)
    copy = tmp_path / "second"
    shutil.copytree(original, copy)
    stale = copy / receipt["directory"] / "boosting.csv"
    stale.unlink()
    stale.symlink_to(original / receipt["directory"] / "boosting.csv")
    assert runtime.inspect(copy)["report_figures"] is None
    assert figures.history(copy, 0, 10)["total"] == 0
    assert "directory" not in figures.ensure(copy)
    assert runtime.inspect(original)["report_figures"] == receipt


def test_clean_legacy_receipt_keeps_valid_final_message(tmp_path, monkeypatch):
    with campaign(tmp_path):
        pass
    receipt = figures.ensure(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state.pop("figure_exclusions")
        runtime._save(db, state)
    (tmp_path / "host").mkdir(exist_ok=True)
    monkeypatch.setattr(cli.host, "status", lambda p: {"status": "completed", "final_message": "legitimate report"})
    assert cli.session(tmp_path, "status")["final_message"] == "legitimate report"
    assert runtime.inspect(tmp_path)["report_figures"] == receipt
