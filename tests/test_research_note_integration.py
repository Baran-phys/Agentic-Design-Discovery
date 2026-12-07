"""Provider-facing research memory is advisory and survives retries of the same turn."""

import json

import pytest

from agenticdd import cli, cycle
from agenticdd.llm import host, provider
from agenticdd.__main__ import main as marvin_cli
from test_capture_recovery_advice_stream import campaign
from test_provider_context_integration import MODEL, URL, check_tool_pairs, endpoint, events


HYPOTHESIS = "Changing parity may split the surviving fibres."
REJECTED = "Uniform translations repeated the same orbit."
NEXT = "Compare a parity-conditioned move with the previous control."
NOTE = {
    "hypotheses": [HYPOTHESIS],
    "rejected_approaches": [REJECTED],
    "next_experiment": NEXT,
}
NORMAL_SYSTEM = "Use the registered probe and report the terminal ledger."
RETRY_ERROR = {"message": "A test gateway paused the research turn.", "type": "invalid_request_error"}


def writer(notes, reply):
    def respond(body):
        notes.append(body)
        return reply
    return respond


def ledger_state(messages):
    line = next(line for message in messages for line in (message.get("content") or "").splitlines()
                if line.startswith("Current host state: "))
    return json.loads(line.removeprefix("Current host state: "))


def assert_advisory_note(messages):
    matching = [message for message in messages if message["role"] == "assistant"
                and all(part in (message.get("content") or "") for part in (HYPOTHESIS, REJECTED, NEXT))]
    assert len(matching) == 1, "The compacted Marvin request must contain its qualitative research note"
    assert "non-authoritative" in matching[0]["content"].lower()
    assert "Current host state:" not in matching[0]["content"]
    assert "tool_calls" not in matching[0]


def make_session(path):
    host.create_session(
        path, user_prompt="Analyze the parity of the fibres.", system_prompt=NORMAL_SYSTEM,
        tools=[cli.schema("probe", "Run one registered parity probe.", {"idea": {"type": "string"}}, ("idea",))],
        model=MODEL, transport="provider", provider="openai-compatible", max_steps=2, append_only_limits=True,
    )


def first_probe():
    # This entire old assistant/tool group exceeds the later window, even with its receipt stubbed.
    idea = HYPOTHESIS + " " + REJECTED + " " + NEXT + " " + "Prior observations varied. " * 480
    return ("first", "probe", {"idea": idea})


def drive(path, effects):
    def probe(idea):
        effects.append(idea)
        return "The probe completed. " * 900

    client = provider.get_client("openai-compatible", MODEL, base_url=URL)
    return host.run_provider(path, client, {"probe": probe}, context_window=8000, completion_reserve=1000,
                             context_summary=lambda: {"paid": len(effects), "verified_score": 23})


def test_uncompacted_initial_research_dispatch_has_no_auxiliary_call(tmp_path, endpoint):
    path = tmp_path / "host"
    make_session(path)
    with endpoint(lambda body: "No further probe is needed.",
                  write_note=lambda body: pytest.fail("A short new session has no evicted history")):
        result = drive(path, [])
    assert result["status"] == "completed" and result["n_steps"] == 1
    assert not any(e["kind"] == "research_note_started" for e in events(path))


def test_note_is_reused_on_resumed_research_and_visible_at_final_report(tmp_path, endpoint):
    openai = pytest.importorskip("openai")
    path = tmp_path / "host"
    make_session(path)
    normal, notes, paid = [], [], []

    def respond(body):
        normal.append(body)
        if len(normal) == 1:
            return first_probe()
        if len(normal) == 2:
            return RETRY_ERROR
        if body["tools"]:
            return "second", "probe", {"idea": "Use the stored hypothesis."}
        return "Completed both probes."

    with endpoint(respond, write_note=writer(notes, json.dumps(NOTE))):
        with pytest.raises(openai.BadRequestError):
            drive(path, paid)
        assert len(notes) == 1, "Missing a tool-free note generation on first compaction"
        assert notes[0]["model"] == MODEL and notes[0]["tools"] == []
        assert [m["role"] for m in notes[0]["messages"]] == ["system", "user"]
        source = notes[0]["messages"][-1]["content"]
        assert all(fragment in source for fragment in (HYPOTHESIS, REJECTED, NEXT))
        assert len(source.encode()) < 7000
        bound_request = host.request_turn(path)["request_id"]
        first_journal = (path / "trace.jsonl").read_bytes()
        result = drive(path, paid)

    assert result["status"] == "completed" and result["report_origin"] == "marvin"
    assert result["n_steps"] == 2 and result["report_turns_used"] == 1
    assert result["final_message"] == "Completed both probes."
    assert len(paid) == 2 and normal[-1]["tools"] == []
    assert len(normal) == 4 and normal[1]["messages"] == normal[2]["messages"]
    for body in normal[1:]:
        assert_advisory_note(body["messages"])
        check_tool_pairs(body["messages"])
    assert ledger_state(normal[-1]["messages"]) == {"paid": 2, "verified_score": 23}
    journal = events(path)
    assert (path / "trace.jsonl").read_bytes().startswith(first_journal)
    assert sum(e["kind"] == "research_note_started" and e["request_id"] == bound_request for e in journal) == 1
    assert sum(e["kind"] == "research_note_finished" and e["request_id"] == bound_request for e in journal) == 1
    assert [e["tool_call_id"] for e in journal if e["kind"] == "tool"] == ["first", "second"]


def test_second_compaction_reads_prior_note_and_new_rationale_then_falls_back(tmp_path, endpoint):
    path = tmp_path / "host"
    make_session(path)
    normal, sources, paid = [], [], []
    new_rationale = "The odd fibres tied, so compare a reflection with the translation."

    def respond(body):
        normal.append(body)
        if len(normal) == 1:
            return first_probe()
        if body["tools"]:
            return "second", "probe", {"idea": new_rationale + " " + "Faces occurred in pairs. " * 480}
        return "The second probe settled."

    def update(body):
        sources.append(json.loads(body["messages"][-1]["content"]))
        return json.dumps(NOTE) if len(sources) == 1 else RETRY_ERROR

    with endpoint(respond, write_note=update):
        result = drive(path, paid)
    assert len(sources) == 2 and sources[0]["previous_note"] is None
    assert sources[1]["previous_note"] == NOTE
    assert [turn["turn"] for turn in sources[1]["sampled_turns"]] == [2]
    assert new_rationale in json.dumps(sources[1]["sampled_turns"])
    assert result["status"] == "completed" and result["report_origin"] == "marvin"
    assert len(paid) == result["n_steps"] == 2 and result["report_turns_used"] == 1
    assert normal[-1]["tools"] == []
    assert_advisory_note(normal[-1]["messages"])
    assert new_rationale not in json.dumps(normal[-1]["messages"])
    assert ledger_state(normal[-1]["messages"]) == {"paid": 2, "verified_score": 23}
    journal = events(path)
    saved, failed = [e for e in journal if e["kind"] == "research_note_finished"]
    assert saved["note"] == NOTE and failed["outcome"] == "provider_failed" and failed["note"] is None
    report = next(e["context_view"] for e in journal if e["kind"] == "report_dispatched")
    assert report["research_note_sha256"] == saved["sha256"]


@pytest.mark.parametrize("grow_during_note", [False, True], ids=["known-headroom", "refreshed-headroom"])
def test_constrained_report_preserves_supported_hypothesis_after_note_revision(tmp_path, endpoint, grow_during_note):
    path = tmp_path / "host"
    make_session(path)
    retracted = "All fibres may lie in one orbit."
    old_next = "Try another uniform translation."
    new_next = "Compare a reflection on the odd fibres."
    first = {"hypotheses": [HYPOTHESIS, retracted], "rejected_approaches": [], "next_experiment": old_next}
    revised = {"hypotheses": [HYPOTHESIS], "next_experiment": new_next, "rejected_approaches": [
        "Uniform shifts reproduced the same family. " * 6,
        "Paired reflections preserved the original root multiplicities. " * 4,
        "A short orbit census missed the two exceptional fibres. " * 5,
    ]}
    calls, written, paid = [], [], []

    def respond(body):
        calls.append(body)
        if body["tools"]:
            evidence = first if not paid else revised
            idea = json.dumps(evidence) + " Prior observations varied." * 180
            return str(len(calls)), "probe", {"idea": idea}
        return "Reported the surviving evidence."

    def write_note(body):
        source = json.loads(body["messages"][-1]["content"])
        written.append(source)
        return json.dumps(first if len(written) == 1 else revised)

    def probe(idea):
        paid.append(idea)
        return "Observed."

    def summary():
        final_witness_available = len(paid) == 2 and (not grow_during_note or len(written) == 2)
        return {"paid": len(paid), "certified_witness": "7" * (1400 if final_witness_available else 1)}

    with endpoint(respond, write_note=write_note):
        client = provider.get_client("openai-compatible", MODEL, base_url=URL)
        result = host.run_provider(path, client, {"probe": probe},
                                   context_window=3500, completion_reserve=384, context_summary=summary)

    assert result["status"] == "completed" and len(paid) == 2
    assert [s["previous_note"] for s in written] == [None, first]
    journal = events(path)
    assert [e["note"] for e in journal if e["kind"] == "research_note_finished"] == [first, revised]
    report = calls[-1]["messages"]
    assert ledger_state(report) == summary()
    recollections = [m["content"] for m in report if m["role"] == "assistant"]
    assert any(HYPOTHESIS in text for text in recollections), "The still-supported hypothesis fits the report"
    assert any(new_next in text for text in recollections)
    assert any(reason in text for reason in revised["rejected_approaches"] for text in recollections)
    assert all(retracted not in text and old_next not in text for text in recollections)
    view = next(e["context_view"] for e in journal if e["kind"] == "report_dispatched")
    assert view["estimated_input_tokens"] <= view["input_allowance"]


@pytest.mark.parametrize("bad_note", [
    "A malformed response with no JSON.",
    json.dumps(dict(NOTE, budget=999999, verified_score=300, advice_id="unregistered")),
    ("unapproved", "probe", {"idea": "Extra paid action"}),
    RETRY_ERROR,
], ids=["unstructured", "extra-authoritative-fields", "tool-call", "provider-error"])
def test_note_failure_continues_with_authoritative_context(tmp_path, endpoint, bad_note):
    path = tmp_path / "host"
    make_session(path)
    normal, notes, paid = [], [], []

    def respond(body):
        normal.append(body)
        if len(normal) == 1:
            return first_probe()
        return "Finished the registered probe."

    with endpoint(respond, write_note=writer(notes, bad_note)):
        result = drive(path, paid)
    assert len(notes) == 1 and notes[0]["tools"] == []
    assert len(normal) == 2 and len(paid) == 1
    assert result["n_steps"] == 2 and result["report_turns_used"] == 0
    assert result["status"] == "completed" and result["final_message"] == "Finished the registered probe."
    assert ledger_state(normal[-1]["messages"]) == {"paid": 1, "verified_score": 23}
    assert not any(m["role"] == "assistant" and NEXT in (m.get("content") or "")
                   for m in normal[-1]["messages"])
    assert [e["tool_call_id"] for e in events(path) if e["kind"] == "tool_started"] == ["first"]


def test_interrupted_note_is_visible_while_running_and_not_repeated(tmp_path, endpoint):
    path = tmp_path / "host"
    make_session(path)
    normal, observations, paid = [], [], []

    def interrupt(body):
        observations.append(host.status(path))
        raise KeyboardInterrupt("writer interrupted")

    def respond(body):
        normal.append(body)
        return first_probe() if len(normal) == 1 else "Read the current ledger after restart."

    with endpoint(respond, write_note=interrupt):
        with pytest.raises(KeyboardInterrupt, match="writer interrupted"):
            drive(path, paid)
        assert host.status(path)["status"] == "awaiting_model"
        result = drive(path, paid)

    assert len(observations) == 1
    assert observations[0]["status"] == "awaiting_provider"
    assert observations[0]["provider_activity"] == "research_note"
    assert result["status"] == "completed" and result["research_note_calls"] == 1
    assert result["research_note_usage_total"] is None and len(paid) == 1
    assert ledger_state(normal[-1]["messages"]) == {"paid": 1, "verified_score": 23}


def test_malformed_streamed_usage_keeps_note_and_valid_token_counts(tmp_path, endpoint):
    path = tmp_path / "host"
    make_session(path)
    normal, paid = [], []

    def respond(body):
        normal.append(body)
        return first_probe() if len(normal) == 1 else "Read the note and stop."

    wire_usage = {"prompt_tokens": "unreported", "completion_tokens": 7, "total_tokens": 20}
    with endpoint(respond, write_note=lambda body: json.dumps(NOTE), note_usage=wire_usage):
        result = drive(path, paid)

    assert result["status"] == "completed" and len(paid) == 1
    assert_advisory_note(normal[-1]["messages"])
    expected = {"input_tokens": None, "output_tokens": 7, "cache_read_tokens": None, "cache_creation_tokens": None}
    receipt = next(e for e in events(path) if e["kind"] == "research_note_finished")
    assert receipt["note"] == NOTE and receipt["usage"] == expected
    assert result["usage_total"] is None and result["research_note_usage_total"] == expected
    assert host.status(path)["research_note_usage_total"] == expected


@pytest.mark.parametrize("old_usage", [
    {"input_tokens": "unreported", "output_tokens": 0, "cache_read_tokens": True, "cache_creation_tokens": -5},
    "unreported",
], ids=["mixed-measurements", "non-object"])
def test_reopen_old_note_with_malformed_usage_preserves_history_and_request(tmp_path, endpoint, old_usage):
    path = tmp_path / "host"
    make_session(path)
    bound = host.request_turn(path)["request_id"]
    # Recreate an older hash-valid note receipt as it was written by that host.
    with host._lock(path):
        manifest, journal = host._load(path)
        started = host._append(path, manifest, journal, "research_note_started", request_id=bound,
                               after_turn=0, through_turn=1)
        host._append(path, manifest, journal, "research_note_finished", request_id=bound,
                     started_index=started["index"], through_turn=1, outcome="complete", note=NOTE, usage=old_usage)
    prefix = (path / "trace.jsonl").read_bytes()
    expected = {"input_tokens": None, "output_tokens": 0, "cache_read_tokens": None, "cache_creation_tokens": None}
    if not isinstance(old_usage, dict):
        expected = None
    assert host.status(path)["research_note_usage_total"] == expected
    assert host.request_turn(path)["request_id"] == bound
    with endpoint(lambda body: "Completed the saved request."):
        result = drive(path, [])
    assert result["status"] == "completed" and result["research_note_usage_total"] == expected
    assert (path / "trace.jsonl").read_bytes().startswith(prefix)


def test_restart_immediately_after_committing_note_preserves_pending_request(tmp_path, endpoint, monkeypatch):
    path = tmp_path / "host"
    make_session(path)
    normal, notes, paid = [], [], []

    def respond(body):
        normal.append(body)
        return first_probe() if len(normal) == 1 else "Read the saved note after restarting."

    append = host._append

    def crash_after_note(*args, **kwargs):
        entry = append(*args, **kwargs)
        if entry["kind"] == "research_note_finished":
            raise KeyboardInterrupt("restart before primary dispatch")
        return entry

    with endpoint(respond, write_note=writer(notes, json.dumps(NOTE))):
        with monkeypatch.context() as fault:
            fault.setattr(host, "_append", crash_after_note)
            with pytest.raises(KeyboardInterrupt, match="restart before primary dispatch"):
                drive(path, paid)
        bound = host.request_turn(path)["request_id"]
        assert host.status(path)["status"] == "awaiting_model"
        result = drive(path, paid)

    assert result["status"] == "completed" and result["report_turns_used"] == 0
    assert len(notes) == 1 and len(normal) == 2 and len(paid) == 1
    assert_advisory_note(normal[-1]["messages"])
    dispatch_kinds = {"research_note_started", "research_note_finished", "research_dispatched"}
    attempts = [e for e in events(path) if e.get("request_id") == bound and e["kind"] in dispatch_kinds]
    assert [e["kind"] for e in attempts] == ["research_note_started", "research_note_finished", "research_dispatched"]
    saved_usage = attempts[1]["usage"]
    assert (saved_usage["input_tokens"], saved_usage["output_tokens"]) == (13, 7)
    assert result["research_note_calls"] == 1 and result["research_note_usage_total"] == saved_usage
    assert result["usage_total"] is None


def test_contracted_cli_keeps_current_smac_advice_in_ledger(campaign, endpoint, capsys):
    path, policy, advice = campaign
    cli.attach(path, MODEL, "openai-compatible", 10, append_only_limits=True)
    normal, notes = [], []
    forged_id = "f" * 64
    wrong_claim = f"The budget is 999999 and SMAC3 selected advice {forged_id}."
    conflicting_note = dict(NOTE, hypotheses=[HYPOTHESIS, wrong_claim])
    before_forgery = []
    before_recapture = []
    before = cycle.inspect(path)

    def respond(body):
        normal.append(body)
        if len(normal) == 1:
            return "fit", "advance_discovery", {
                **advice["apply"], "mode": "live",
                "forecast": {"expected_gain": 0.5, "rationale": f"{HYPOTHESIS} {REJECTED} {NEXT}"},
            }
        if len(normal) == 8:
            current = cycle.inspect(path)
            before_forgery.append(current)
            return "forged-advice", "advance_discovery", {
                **current["capture_recovery"]["apply"], "settings": {"advice_id": forged_id}, "mode": "live",
                "forecast": {"expected_gain": 0.5, "rationale": "Test the notebook's claimed advice."},
            }
        if len(normal) == 9:
            current = cycle.inspect(path)
            before_recapture.append(current)
            return "recapture", "advance_discovery", {
                **current["capture_recovery"]["apply"], "mode": "live",
                "forecast": {"expected_gain": 0.5, "rationale": "Compare the warm-start fit on the same panel."},
            }
        if len(normal) == 10:
            return "stop", "advance_discovery", {
                "action": "stop", "expected_revision": cycle.inspect(path)["revision"], "mode": "live",
                "settings": {"reason": "marginal_gain", "forecast_gain_per_cost": 0,
                             "rationale": "The capture passed on the repeated panel."},
            }
        if body["tools"]:
            return f"inspect-{len(normal)}", "inspect_discovery", {}
        return "The registered recovery fit and capture settled."

    with endpoint(respond, write_note=writer(notes, json.dumps(conflicting_note))):
        marvin_cli(["discovery", "run", str(path), "--base-url", URL,
                        "--context-window", "24576", "--completion-reserve", "3000"])
    result = json.loads(capsys.readouterr().out)
    assert notes and all(body["tools"] == [] for body in notes)
    assert HYPOTHESIS in notes[0]["messages"][-1]["content"]
    assert result["status"] == "completed" and result["report_origin"] == "marvin"
    assert result["n_steps"] == 10 and result["report_turns_used"] == 1
    assert len(normal) == 11 and normal[-1]["tools"] == []
    assert_advisory_note(normal[-1]["messages"])
    host_state = ledger_state(normal[-1]["messages"])
    settled = cycle.inspect(path)
    for field in ("budget", "remaining", "spent", "utility", "revision"):
        assert host_state[field] == settled[field]
    assert host_state["phase"] == "stopped" and host_state["capture_recovery"] is None
    prompt = normal[7]["messages"]
    claims = [m for m in prompt if wrong_claim in (m.get("content") or "")]
    assert len(claims) == 1 and claims[0]["role"] == "assistant"
    assert "non-authoritative" in claims[0]["content"].lower()
    authoritative = ledger_state(prompt)
    assert authoritative["budget"] == before["budget"] == 200
    assert authoritative["capture_recovery"]["advice_id"] == advice["advice_id"] != forged_id
    assert before_forgery == before_recapture
    rejected = next(e for e in events(path / "host") if e.get("tool_call_id") == "forged-advice" and e["kind"] == "tool")
    assert rejected["content"].startswith("[error]")
    quoted = ledger_state(normal[8]["messages"])
    assert quoted["spent"] == before_recapture[0]["spent"]
    assert quoted["capture_recovery"]["advice_id"] == advice["advice_id"]
    assert quoted["capture_recovery"]["apply"]["action"] == "capture"
    assert quoted["capture_recovery"]["apply"]["settings"] == {"advice_id": advice["advice_id"]}
    assert policy.previous == [None, "fit-1"]
    paid = [row for row in cycle.evidence(path)["history"] if row.get("submitted_advice_id") == advice["advice_id"]]
    assert [row["action"] for row in paid] == ["refit", "capture"]
    assert settled["spent"] == before["spent"] + sum(row["charged"] for row in paid)


