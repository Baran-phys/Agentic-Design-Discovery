"""Context handling on the shared Marvin host, including existing session recovery."""

import json

import pytest

from agenticdd.llm import host
from agenticdd.llm.vendored.llm.base import ChatResponse, ToolCall

TOOLS = [dict(name="read", description="Read a public receipt", input_schema={"type": "object"})]
GOAL = "Keep the registered target and budget unchanged."


def fixture(path, steps=4):
    host.create_session(
        path,
        user_prompt=GOAL,
        system_prompt="Always follow host decisions.",
        model="fixture",
        transport="test_fixture",
        tools=TOOLS,
        max_steps=steps,
    )


class Rejection(Exception):
    status_code = 400

    def __init__(self, body):
        self.body = body
        super().__init__("The provider refused this request.")


def records(path):
    return [json.loads(row) for row in (path / "trace.jsonl").read_text().splitlines()]


def research_call(ident):
    return ChatResponse("", [ToolCall(ident, "read", {})], "tool_use")


def test_known_window_bounds_tool_history_and_preserves_receipts(tmp_path):
    tmp_path = tmp_path / "host"
    fixture(tmp_path)

    class Client:
        model = "fixture"
        count = 0

        def chat(self, messages, tools, system):
            self.count += 1
            if self.count == 1:
                return ChatResponse(
                    "", [ToolCall("a", "read", {}), ToolCall("b", "read", {})], "tool_use"
                )
            assert any(m.content == GOAL for m in messages)
            assert any("PINNED-ADVICE" in m.content for m in messages)
            assert sum(len(m.content) for m in messages) < 2800
            call_ids = [t.id for m in messages for t in (m.tool_calls or [])]
            assert [m.tool_call_id for m in messages if m.role == "tool"] == call_ids
            return ChatResponse("Done", [], "stop")

    result = host.run_provider(
        tmp_path,
        Client(),
        {"read": lambda: "A" * 9000},
        context_window=3300,
        completion_reserve=500,
        context_summary=lambda: {"advice_id": "PINNED-ADVICE"},
    )
    assert result["status"] == "completed" and result["n_steps"] == 2
    trace = records(tmp_path)
    assert [len(e["content"]) for e in trace if e["kind"] == "tool"] == [9000, 9000]
    views = [e["context_view"] for e in trace if e["kind"] == "research_dispatched"]
    assert views[-1]["compacted"] and views[-1]["estimated_input_tokens"] <= 2800


def test_definitive_overflow_retries_once_without_replaying_work(tmp_path):
    tmp_path = tmp_path / "host"
    fixture(tmp_path)

    class Client:
        model = "fixture"
        sizes = []

        def chat(self, messages, tools, system):
            self.sizes.append(sum(len(m.content) for m in messages))
            if len(self.sizes) == 1:
                return research_call("unique-read")
            if len(self.sizes) == 2:
                raise Rejection(
                    {
                        "type": "exceed_context_size_error",
                        "message": "request exceeds the available context size",
                        "n_prompt_tokens": 6000,
                        "n_ctx": 4000,
                    }
                )
            assert self.sizes[-1] < self.sizes[-2]
            return ChatResponse("Completed after rollover", [], "stop")

    effects = []

    def read():
        effects.append(1)
        return "R" * 10000

    client = Client()
    result = host.run_provider(
        tmp_path, client, {"read": read}, context_summary=lambda: {"phase": "testing"}
    )
    assert result["status"] == "completed" and result["n_steps"] == 2 and effects == [1]
    trace = records(tmp_path)
    calls = [e for e in trace if e["kind"] == "research_dispatched"]
    assert len(calls) == 3 and calls[-1]["request_id"] == calls[-2]["request_id"]
    assert calls[-1]["context_view"]["digest"] != calls[-2]["context_view"]["digest"]


def test_oversized_mandatory_goal_fails_before_dispatch(tmp_path):
    tmp_path = tmp_path / "host"
    host.create_session(
        tmp_path,
        user_prompt="DO NOT DROP" * 2000,
        tools=TOOLS,
        model="fixture",
        transport="test_fixture",
    )

    class Client:
        model = "fixture"

        def chat(self, *args):
            pytest.fail("oversized mandatory context must not dispatch")

    with pytest.raises(ValueError, match="(?i)(mandatory|protected)"):
        host.run_provider(tmp_path, Client(), {}, context_window=1000, completion_reserve=100)
    assert not any(e["kind"].endswith("_dispatched") for e in records(tmp_path))


@pytest.mark.parametrize(
    "body,expected",
    [
        (
            {
                "error": {
                    "code": "context_length_exceeded",
                    "param": "messages",
                    "message": "maximum context length is 4096 tokens",
                }
            },
            True,
        ),
        (
            {
                "type": "invalid_request_error",
                "message": "prompt is too long: 230000 tokens > 200000 maximum",
            },
            True,
        ),
        (
            {
                "error": {
                    "message": "Please reduce your maximum output tokens",
                    "param": "max_tokens",
                }
            },
            False,
        ),
        ({"type": "invalid_request_error", "message": "A context summary was invalid"}, False),
    ],
)
def test_only_structured_prompt_overflow_is_retryable(body, expected):
    from agenticdd.llm.provider_context import context_rejection

    assert (context_rejection(Rejection(body)) is not None) == expected
    assert context_rejection(RuntimeError("context_length_exceeded")) is None


def test_restart_after_committed_context_rejection_uses_smaller_bound_request(
    tmp_path, monkeypatch
):
    path = tmp_path / "host"
    fixture(path)
    calls, paid = [], []

    class Client:
        model = "fixture"

        def chat(self, messages, tools, system):
            calls.append(sum(len(m.content) for m in messages))
            if len(calls) == 1:
                return research_call("paid")
            if len(calls) == 2:
                raise Rejection(
                    {
                        "code": "context_length_exceeded",
                        "message": "This model's maximum context length is 4096 tokens.",
                    }
                )
            return ChatResponse("Finished on resumption", [], "stop")

    def read():
        paid.append(1)
        return "q" * 6500

    append = host._append

    def interrupt_after_receipt(root, manifest, events, kind, **data):
        entry = append(root, manifest, events, kind, **data)
        if kind == "context_rejected":
            raise KeyboardInterrupt("restart")
        return entry

    with monkeypatch.context() as crash:
        crash.setattr(host, "_append", interrupt_after_receipt)
        with pytest.raises(KeyboardInterrupt):
            host.run_provider(path, Client(), {"read": read})
    original = records(path)[-1]["request_id"]
    assert host.request_turn(path)["request_id"] == original
    result = host.run_provider(path, Client(), {"read": read})
    assert result["status"] == "completed" and paid == [1]
    assert len(calls) == 3 and calls[-1] < calls[-2]
    attempts = [e for e in records(path) if e["kind"] == "research_dispatched"]
    assert attempts[-1]["request_id"] == original and attempts[-1]["context_retry"]


@pytest.mark.parametrize("final_report", [True, False])
def test_second_definitive_rejection_preserves_bounded_retry_or_seals_report(
    tmp_path, final_report
):
    path = tmp_path / "host"
    fixture(path, steps=1 if final_report else 4)
    attempts = []

    class Client:
        model = "fixture"

        def chat(self, messages, tools, system):
            attempts.append(bool(tools))
            if len(attempts) == 1:
                return research_call("one")
            raise Rejection({"code": "context_length_exceeded"})

    if final_report:
        result = host.run_provider(path, Client(), {"read": lambda: "a" * 6000})
        assert result["status"] == "incomplete_response" and result["report_origin"] == "supervisor"
        assert result["report_turns_used"] == 1
        assert attempts == [True, False, False]
    else:
        with pytest.raises(ValueError, match="rejected.*smaller"):
            host.run_provider(path, Client(), {"read": lambda: "a" * 6000})
        with pytest.raises(ValueError, match="rejected.*smaller"):
            host.run_provider(path, Client(), {})
        assert attempts == [True, True, True]
    trace = records(path)
    assert sum(e["kind"] == "assistant" for e in trace) == 1
    assert sum(e["kind"] == "context_rejected" for e in trace) == 2
    assert sum(e["kind"] == "tool" for e in trace) == 1


def test_compaction_keeps_each_operator_instruction_and_current_limit():
    from agenticdd.llm.provider_context import project

    request = dict(
        system="signed goals",
        tools=[],
        messages=[
            {"role": "user", "content": "original task"},
            {"role": "system", "content": "Current campaign limits: OLD"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [dict(id="read", name="inspect", arguments={})],
            },
            {
                "role": "tool",
                "tool_call_id": "read",
                "tool_name": "inspect",
                "content": "old" * 1200,
            },
            {"role": "user", "content": "Operator declined request 213; do not resume."},
            {"role": "system", "content": "Current campaign limits: FINAL TEXT ONLY"},
        ],
    )
    view, evidence = project(request, 1500, lambda: {"stop": "budget"})
    text = json.dumps(view)
    assert (
        evidence["compacted"]
        and "original task" in text
        and "Operator declined request 213" in text
    )
    assert "FINAL TEXT ONLY" in text and "OLD" not in text and "budget" in text
    assert "old" * 1200 not in text


def test_repeated_recovery_drops_obsolete_host_corrections_but_keeps_identical_operator_steering(
    tmp_path,
):
    path = tmp_path / "host"
    fixture(path, steps=6)
    old = "Refit round one with OLD-ID. " * 16
    active = "Refit round two with NEW-ID. " * 16
    host.steer(path, old)
    rounds = [old, active, None]

    class Client:
        model = "fixture"
        steps = 0

        def chat(self, messages, tools, system):
            self.steps += 1
            if self.steps in (1, 3):
                if self.steps == 3:
                    assert sum(m.content == old for m in messages) == 1
                    assert any(active in m.content for m in messages)
                return ChatResponse("I am finished", [], "stop")
            if self.steps in (2, 4):
                return research_call(str(self.steps))
            assert sum(m.content == old for m in messages) == 1
            assert not any(active in m.content for m in messages)
            return ChatResponse("Finished", [], "stop")

    def advance():
        rounds.pop(0)
        return "large verified receipt" * 800

    result = host.run_provider(
        path,
        Client(),
        {"read": advance},
        recovery_instruction=lambda: rounds[0],
        context_window=4100,
        completion_reserve=200,
    )
    assert result["status"] == "completed"
    trace = records(path)
    assert [e["content"] for e in trace if e.get("host_instruction") == "capture_recovery"] == [
        old,
        active,
    ]
    assert sum(e["kind"] == "user" and e["content"] == old for e in trace) == 2


def test_explicit_larger_window_reopens_only_the_unconsumed_research_request(tmp_path):
    path = tmp_path / "host"
    fixture(path)
    paid, attempts = [], []

    class Client:
        model = "fixture"

        def chat(self, messages, tools, system):
            attempts.append(sum(len(m.content) for m in messages))
            if len(attempts) == 1:
                return research_call("paid-once")
            if len(attempts) <= 3:
                raise Rejection(
                    {"type": "exceed_context_size_error", "n_ctx": 7500, "n_prompt_tokens": 8200}
                )
            return ChatResponse("Completed on the larger service.", [], "stop")

    def read():
        paid.append(1)
        return "p" * 8000

    client = Client()
    with pytest.raises(ValueError, match="rejected.*smaller"):
        host.run_provider(
            path, client, {"read": read}, context_window=12500, completion_reserve=500
        )
    for window in (12500, 11500):
        with pytest.raises(ValueError, match="rejected.*smaller"):
            host.run_provider(path, client, {}, context_window=window, completion_reserve=500)
    blocked = host.status(path)
    assert blocked["status"] == "awaiting_model"
    assert "rejected" in blocked["context_unavailable"]["reason"]
    assert len(attempts) == 3
    finished = host.run_provider(
        path, client, {"read": read}, context_window=24500, completion_reserve=500
    )
    assert finished["status"] == "completed" and finished["n_steps"] == 2 and paid == [1]
    trace = records(path)
    calls = [e for e in trace if e["kind"] == "research_dispatched"]
    assert calls[-1]["request_id"] == calls[-2]["request_id"] == calls[-3]["request_id"]
    assert len(calls) == 4 and calls[-1]["context_view"]["input_allowance"] == 24000
    assert "context_unavailable" not in finished
    assert [e["provider_input_tokens"] for e in trace if e["kind"] == "context_rejected"] == [
        8200,
        8200,
    ]


def test_first_explicit_window_recovers_after_two_unknown_window_refusals(tmp_path):
    from dataclasses import asdict

    path = tmp_path / "host"
    fixture(path, steps=16)
    for i in range(10):
        req = host.request_turn(path)
        host.submit_turn(
            path,
            request_id=req["request_id"],
            response=asdict(research_call(str(i))),
            handlers={"read": lambda: "p" * 2000},
        )
    prefix = (path / "trace.jsonl").read_bytes()
    request_id = host.request_turn(path)["request_id"]

    class Client:
        model = "fixture"
        window = 3000

        def chat(self, messages, tools, system):
            if sum(len(m.content) for m in messages) > self.window:
                raise Rejection({"code": "context_length_exceeded"})
            return ChatResponse("Reported the saved receipts.", [], "stop")

    client = Client()
    with pytest.raises(ValueError, match="rejected.*smaller"):
        host.run_provider(path, client, {})
    refused = [e for e in records(path) if e["kind"] == "context_rejected"]
    client.window = 6000
    assert len(refused) == 2
    assert all(
        e["provider_context_window"] is None and e["rejected_input_estimate"] > client.window
        for e in refused
    )

    result = host.run_provider(path, client, {}, context_window=client.window)
    assert result["status"] == "completed"
    assert (path / "trace.jsonl").read_bytes().startswith(prefix)
    trace = records(path)
    dispatches = [e for e in trace if e["kind"] == "research_dispatched"]
    assert [e["request_id"] for e in dispatches] == [request_id] * 3
    assert dispatches[-1]["context_view"]["estimated_input_tokens"] <= client.window
    assert len([e for e in trace if e["kind"] == "tool_started"]) == 10


def test_note_planning_counts_shortened_receipts_and_prioritizes_required_state():
    from agenticdd.llm.provider_context import project

    messages = [{"role": "user", "content": GOAL},
                {"role": "assistant", "content": "Try a different family.", "tool_calls": [
                    {"id": "p", "name": "read", "arguments": {}}]},
                {"role": "tool", "content": "receipt" * 2500, "tool_call_id": "p", "tool_name": "read"}]
    request = dict(system="Read the ledger.", messages=messages, tools=TOOLS)
    state = lambda: {"remaining": 125, "advice_id": "bound"}
    plain, base = project(request, 3000, state)
    planned, plan = project(request, 3000, state, note_reserve=1200)
    assert plan["note_through_turn"] == 1 and plan["shortened_results"] == 1
    note = {"role": "assistant", "content": "Earlier qualitative research note"}
    result, info = project(request, 3000, state, render_note=lambda room: note)
    assert result[1] == note and result[2]["role"] == "user"
    assert "Use the host ledger and verified tool receipts" in result[2]["content"]
    assert result[2]["content"].split("Current host state: ")[1] == plain[1]["content"].split("Current host state: ")[1]
    assert info["estimated_input_tokens"] <= 3000 and info["digest"] != base["digest"]
    # Optional memory must never make the reference projection impossible.
    result, info = project(request, 3000, state, render_note=lambda room: dict(note, content="n" * 4000))
    assert result == plain and info["digest"] == base["digest"]


def test_removing_only_superseded_limit_notices_never_triggers_note_generation():
    from agenticdd.llm.provider_context import project

    messages = [{"role": "user", "content": GOAL},
                {"role": "system", "content": "Current campaign limits: " + "old limit " * 120},
                {"role": "assistant", "content": "Inspect the experiment.", "tool_calls": [
                    {"id": "p", "name": "read", "arguments": {}}]},
                {"role": "tool", "content": "experimental data " * 150, "tool_call_id": "p", "tool_name": "read"},
                {"role": "system", "content": "Current campaign limits: 2 turns remaining"}]
    request = dict(system="Read the ledger.", messages=messages, tools=TOOLS)
    _, original = project(request, None)
    ceiling = original["estimated_input_tokens"] - 1
    plain, base = project(request, ceiling)
    planned, plan = project(request, ceiling, note_reserve=1536)
    assert base["compacted"] and base["omitted_messages"] == 1 and base["shortened_results"] == 0
    assert planned == plain and plan == base
