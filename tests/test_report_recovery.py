"""Protocol 6 report and receipt regressions on synthetic public observations."""
import json

import pytest

from agenticdd.core import cli, flow, runtime
from agenticdd.marvin import designs, figures, session
from test_certificate_eligibility import campaign, entry
from test_exact_campaign import MATRIX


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
