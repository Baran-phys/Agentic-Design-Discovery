"""Run the real capture dispatcher and ledger with a fixed synthetic sampler."""

import json

import pytest

from agenticdd.core import cli, deadline, field, flow, moves, runtime
from agenticdd.marvin import figures, lifecycle, prompt, session, tools
from test_core_host import brief


def ready(root, monkeypatch, mode="evidence", reference=100000, margin=0):
    contract = dict(brief(7), discovery_protocol=6, capture=mode, capture_margin=margin)
    runtime.create(root, contract, development=True, mode="rehearsal")
    matrix = [[1 if i == j else -1 for i in range(7)] for j in range(7)]
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        _, _, obj, row = runtime._verify_proposal(task, matrix, 0, state)
        assert row["valid"] and row["score"] > 0
        training = [dict(row, object=obj)]
        scores = reference if isinstance(reference, list) else [reference] * 40
        sampler = dict(steps=64, sampler="categorical", constraints={}, local_move="none")
        state["results"].update(
            acquire=dict(training=training, holdout=[], elite_threshold=0, elite_reference=[
                dict(key=f"private-key-{i}", root=f"private-run-{i // 2}", score=v)
                for i, v in enumerate(scores)
            ]),
            fit=dict(complete=True, checkpoint="fixture", corpus=flow._store_corpus(state, training)),
            screen=dict(source_fit_checkpoint="fixture", selected_checkpoint="fixture",
                        sampler=sampler, probe_radius=0.25, resolution_pass=True,
                        activity_fraction=1, plausible=True),
        )
        state.update(phase="capture", launch_recipe=dict(sampler, radius=0.25))
        runtime._save(db, state)
        db.commit()
    monkeypatch.setattr(field, "load", lambda root, key: key)
    monkeypatch.setattr(field.Policy, "sample_many", lambda *a, **k: [matrix])
    return row["score"]


def read(root):
    with runtime._connect(root) as db:
        return runtime._read(db)


@pytest.mark.parametrize("mode", ["evidence", "gate"])
def test_frozen_transformer_enters_live_only_through_the_probe(tmp_path, monkeypatch, mode):
    with monkeypatch.context() as patch:
        # With a synthetic all-zero reference every valid determinant ties or
        # wins. At margin 1/2 even 32 ties guarantee a pass at the first share.
        ready(tmp_path, patch, mode, 0 if mode == "gate" else 100000, margin=0.5)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        settings = dict(flow._model_defaults(state, task), updates=1)
        architecture = field.architecture(task, settings)
        model = field.make_field(architecture, "cpu", seed=3)
        optimizer = field.Policy._optimizer(model, settings["lr"], "supervised")
        checkpoint = field.store(tmp_path, field.pack(architecture, model, model, optimizer))
        state["results"]["fit"]["checkpoint"] = checkpoint
        state["results"]["screen"].update(source_fit_checkpoint=checkpoint,
                                           selected_checkpoint=checkpoint)
        runtime._save(db, state)
        db.commit()
    summary = runtime.advance(tmp_path, "capture", {}, 0)
    if mode == "evidence":
        assert summary["phase"] == "capture_verdict"
        handlers = cli.handlers(tmp_path)
        cfg = verdict(summary)
        handlers["preview_discovery"](action="capture_verdict", settings=cfg, expected_revision=1)
        summary = handlers["advance_discovery"](action="capture_verdict", settings=cfg,
                                                expected_revision=1)
    assert summary["phase"] == "group_probe"
    with pytest.raises(ValueError, match="stage"):
        runtime.preview(tmp_path, "live", {"iterations": 1}, summary["revision"])
    probe = runtime.advance(tmp_path, "group_probe", {}, summary["revision"])
    assert probe["phase"] == "live" and probe["results"]["group_probe"]["complete"]
    live = runtime.advance(tmp_path, "live", {"iterations": 1}, probe["revision"])
    assert live["live_iterations"] == 1
    assert live["results"]["live"]["fit_checkpoint"] == checkpoint
    assert lifecycle.admitted(read(tmp_path))


def verdict(summary, decision="launch"):
    return dict(panel_id=summary["results"]["capture"]["panel_id"],
                verdict=decision, reason="The measured comparison informs this choice.")


def test_verdict_is_required_current_and_persisted(tmp_path, monkeypatch):
    ready(tmp_path, monkeypatch)
    quote = runtime.preview(tmp_path, "capture", {}, 0)
    assert quote["floors"]["parent_sampling"] == "uniform_with_replacement"
    assert quote["floors"]["alpha"] == "1/40"
    assert runtime.inspect(tmp_path)["capture_attempts"] == 0
    before = runtime.advance(tmp_path, "capture", {}, 0)
    assert before["actions"] == ["capture_verdict"]
    assert cli._deterministic(tmp_path)["revision"] == 1
    assert not lifecycle.admitted(read(tmp_path))
    assert before["results"]["capture"]["decision"] == "worse"
    assert not before["frozen_recipe"]
    for action in ("group_probe", "trial", "move_trial", "live"):
        with pytest.raises(ValueError, match="stage"):
            runtime.preview(tmp_path, action, {}, 1)
    cfg = verdict(before)
    assert session.public_summary(before)["results"]["capture"]["panel_id"] == cfg["panel_id"]
    for bad in (dict(panel_id="other"), dict(reason="  "), dict(verdict="yes"), dict(extra=1)):
        with pytest.raises(ValueError, match="panel|reason|verdict"):
            runtime.advance(tmp_path, "capture_verdict", {**cfg, **bad}, 1)
    with pytest.raises(ValueError, match="stale"):
        runtime.advance(tmp_path, "capture_verdict", cfg, 0)
    assert runtime.preview(tmp_path, "capture_verdict", cfg, 1)["settings"] == cfg
    after = runtime.advance(tmp_path, "capture_verdict", cfg, 1)
    assert after["phase"] == "group_probe"
    assert after["frozen_recipe"] == before["launch_recipe"]
    runtime.preview(tmp_path, "group_probe", {}, 2)
    state = read(tmp_path)
    assert lifecycle.admitted(state)
    with pytest.raises(ValueError, match="hypothesis"):
        moves.validate("move_trial", state, runtime._task(state), {})
    with runtime._connect(tmp_path) as db:
        events = [json.loads(row[0]) for row in db.execute("SELECT packet FROM events ORDER BY revision")]
    receipt = events[1]["result"]
    assert receipt["evidence"] == events[0]["result"]["evidence"]
    assert all(receipt[k] == v for k, v in cfg.items())
    state["results"]["screen"]["selected_checkpoint"] = "stale"
    assert not lifecycle.admitted(state)
    lifecycle.withdraw(state)
    assert "capture_verdict" not in state["results"]


@pytest.mark.parametrize("decision,phase", [
    ("refit", "refit"), ("change_radius", "recipe"), ("acquire", "acquire"),
    ("change_encoding", "codec"), ("change_network", "escalate"),
])
def test_nonlaunch_verdict_records_choice_without_executing_it(tmp_path, monkeypatch, decision, phase):
    ready(tmp_path, monkeypatch, reference=0)
    summary = runtime.advance(tmp_path, "capture", {}, 0)
    assert summary["results"]["capture"]["decision"] == "pass"
    assert not lifecycle.admitted(read(tmp_path))
    after = runtime.advance(tmp_path, "capture_verdict", verdict(summary, decision), 1)
    assert after["phase"] == phase and after["revision"] == 2
    assert not after["frozen_recipe"] and not lifecycle.admitted(read(tmp_path))


@pytest.mark.parametrize("score,expected", [(0, "pass"), (100000, "worse"), (320, "inconclusive")])
def test_gate_has_no_rehearsal_override_or_verdict(tmp_path, monkeypatch, score, expected):
    assert ready(tmp_path, monkeypatch, "gate", score) == 320
    summary = runtime.advance(tmp_path, "capture", {}, 0)
    assert summary["results"]["capture"]["decision"] == expected
    assert ("group_probe" in summary["actions"]) == (expected == "pass")
    assert lifecycle.admitted(read(tmp_path)) == (expected == "pass")
    assert "capture_verdict" not in summary["actions"]
    if expected == "pass":
        runtime.preview(tmp_path, "group_probe", {}, 1)
        state = read(tmp_path)
        state["results"]["capture"]["evidence"]["process"]["decision"] = "worse"
        assert not lifecycle.admitted(state)


def test_below_noise_refusal_precedes_purchase(tmp_path, monkeypatch):
    ready(tmp_path, monkeypatch, reference=[0] * 20 + [320] * 20)
    for check in (runtime.preview, runtime.advance):
        with pytest.raises(ValueError, match="twice"):
            check(tmp_path, "capture", {}, 0)
    summary = runtime.inspect(tmp_path)
    assert summary["draws"] == summary["capture_attempts"] == summary["revision"] == 0


def test_encoding_verdict_requires_an_available_alternative(tmp_path, monkeypatch):
    ready(tmp_path, monkeypatch)
    summary = runtime.advance(tmp_path, "capture", {}, 0)
    choice = verdict(summary, "change_encoding")
    assert runtime.preview(tmp_path, "capture_verdict", choice, 1)["settings"] == choice
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["codec_choices"] = ["native"]
        runtime._save(db, state)
        db.commit()
    with pytest.raises(ValueError, match="encoding"):
        runtime.advance(tmp_path, "capture_verdict", choice, 1)
    assert runtime.inspect(tmp_path)["actions"] == ["capture_verdict"]


def test_verdict_and_recipe_share_the_other_budget(tmp_path, monkeypatch):
    ready(tmp_path, monkeypatch)
    state = read(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        before = lifecycle.budget(state, db, "recipe", {}, 3600)
        assert lifecycle.budget(state, db, "capture_verdict", {}, 3600) == before
        db.execute("INSERT INTO charges VALUES(?,?,?,?,?)", ("capture_verdict", "choice", 4, 4, 0))
        for action in ("recipe", "capture_verdict"):
            assert lifecycle.budget(state, db, action, {}, 3600) == before - 4


@pytest.mark.parametrize("ending", ["deadline", "recover", "timeout"])
def test_reservation_survives_interruption(tmp_path, monkeypatch, ending):
    ready(tmp_path, monkeypatch)

    def interrupted(*args, **kwargs):
        pending = read(tmp_path)["pending"]
        assert pending["capture_allocation"] == {"attempt": 1, "alpha": "1/40"}
        if ending == "timeout":
            raise TimeoutError
        raise KeyboardInterrupt

    monkeypatch.setattr(field.Policy, "sample_many", interrupted)
    if ending == "timeout":
        runtime.advance(tmp_path, "capture", {}, 0, invocation_id="test")
    else:
        with pytest.raises(KeyboardInterrupt):
            runtime.advance(tmp_path, "capture", {}, 0, invocation_id="test")
        if ending == "recover":
            runtime.recover(tmp_path, 0)
        else:
            deadline._settle(tmp_path, dict(action="capture", invocation="test", revision=0), 1, 1, 1)
    state = read(tmp_path)
    assert state["capture_attempts"] == 1 and not lifecycle.admitted(state)
    with runtime._connect(tmp_path) as db:
        event = json.loads(db.execute("SELECT packet FROM events WHERE revision=1").fetchone()[0])
    assert event.get("result", event)["capture_allocation"]["alpha"] == "1/40"
    if ending == "recover":
        runtime.recover(tmp_path, 1)
        assert runtime.preview(tmp_path, "capture", {}, 2)["floors"]["alpha"] == "1/120"


def test_public_packet_pages_and_report(tmp_path, monkeypatch):
    ready(tmp_path, monkeypatch)
    summary = runtime.advance(tmp_path, "capture", {}, 0)
    cfg = verdict(summary)
    recorded = []

    def append(*args, **kw):
        recorded.append(kw)

    assert session.turn_open(tmp_path / "host", {}, [], append, "active") == "capture"
    assert "capture_verdict" in recorded[0]["content"]
    after = runtime.advance(tmp_path, "capture_verdict", cfg, 1)
    assert after["floors"]["capture.parent_sampling"]["observed"] == "uniform_with_replacement"
    assert after["floors"]["capture.verdict"]["observed"] == "launch"
    offset, parts = 0, []
    while offset is not None:
        page = tools.read_history(tmp_path, "capture_evidence", offset, 1)
        assert prompt.tokens(json.dumps(page)) <= 2000
        parts.append(page["rows"][0]["content"])
        offset = page["next_offset"]
    record = json.loads("".join(parts))
    assert record["evidence"] == summary["results"]["capture"]["evidence"]
    assert record["verdict"] == "launch" and record["reason"] == cfg["reason"]
    report = (tmp_path / figures.ensure(tmp_path)["capture_evidence"]).read_text()
    assert "private-" not in report + "".join(parts)
    for token in ("learned", "prior", "random_edit", "1/40", "launch", cfg["reason"], "worse"):
        assert token in report
    session.turn_open(tmp_path / "host", {}, [], append, "awaiting_final_report")
    assert cfg["reason"] in recorded[-1]["host_report_appendix"]
