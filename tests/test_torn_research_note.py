"""Recover a torn auxiliary append without replaying research or auxiliary calls."""

import hashlib
import json

import pytest

from agenticdd.llm import host
from test_provider_context_integration import endpoint, events
from test_research_note_integration import NOTE, drive, first_probe, make_session, writer


@pytest.mark.parametrize(("cut", "old_request"), [
    ("research_note_started", False), ("research_note_finished", True),
    ("research_dispatched", True), ("assistant", False),
])
def test_torn_note_lifecycle_recovers_the_same_provider_turn(tmp_path, monkeypatch, endpoint, cut, old_request):
    path = tmp_path / "host"
    make_session(path)
    normal, notes, paid = [], [], []

    def respond(body):
        normal.append(body)
        return first_probe() if len(normal) == 1 else "Read the surviving public evidence."

    append = host._append
    damaged = []

    def interrupt(root, manifest, journal, kind, **data):
        if kind == "requested" and old_request:
            data.pop("dispatch_protocol", None)
        if kind == cut and any(e["kind"] == "turn_consumed" for e in journal):
            entry = host._entry(manifest, journal, kind, **data)
            trace = path / "trace.jsonl"
            with trace.open("ab") as fh:
                fh.write(host._bytes(entry)[:17])
            damaged.append(trace.read_bytes())
            raise KeyboardInterrupt("torn append")
        return append(root, manifest, journal, kind, **data)

    with endpoint(respond, write_note=writer(notes, json.dumps(NOTE))):
        with monkeypatch.context() as fault:
            fault.setattr(host, "_append", interrupt)
            with pytest.raises(KeyboardInterrupt, match="torn append"):
                drive(path, paid)
        assert host.status(path)["status"] == "interrupted"
        restored = host.reconcile_tools(path, reconcile=lambda: {}, recovered_result=lambda *args: {})
        assert restored["recovered"]
        archive = path / ("torn-" + hashlib.sha256(damaged[0]).hexdigest() + ".jsonl")
        assert archive.read_bytes() == damaged[0]
        if cut == "assistant":
            # The primary call had been dispatched but its reply never committed.
            assert restored["status"] == "incomplete_response" and len(normal) == 2
        else:
            assert restored["status"] == "awaiting_model"
            bound = [e["request_id"] for e in events(path) if e["kind"] == "requested"][-1]
            assert host.request_turn(path)["request_id"] == bound
            result = drive(path, paid)
            assert result["status"] == "completed" and result["n_steps"] == 2
            assert len(normal) == 2
            attempts = [e for e in events(path) if e.get("request_id") == bound]
            assert sum(e["kind"] == "research_dispatched" for e in attempts) == 1
            assert sum(e["kind"] == "research_note_started" for e in attempts) == 1
    assert len(notes) == len(paid) == 1


