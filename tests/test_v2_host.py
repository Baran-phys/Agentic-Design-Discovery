"""Control-plane tests; clients and submitted responses here are test fixtures."""
import hashlib
import json
from pathlib import Path

import pytest

from agenticdd.llm import host, provider


SCHEMAS = [
    {"name": "inspect", "description": "inspect a test state",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "commit", "description": "commit a test input",
     "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}},
                      "required": ["x"], "additionalProperties": False}},
]


def begin(tmp_path, transport="test_fixture", **kw):
    root = tmp_path / "session"
    host.create_session(root, user_prompt="Compare test constructions.", tools=SCHEMAS,
                        transport=transport, model="fixture", provider="openai" if transport == "provider" else None,
                        **kw)
    return root


def call(name, ident, **kw):
    return {"id": ident, "name": name, "arguments": kw}


def response(content, calls=(), **kw):
    return {"content": content, "tool_calls": list(calls), **kw}


def test_full_multi_tool_feedback_and_bound_external_transport(tmp_path):
    root = begin(tmp_path, transport="external_host")
    first = host.request_turn(root)
    assert first == host.request_turn(root)
    with pytest.raises(ValueError, match="stale"):
        host.submit_turn(root, request_id="wrong", response=response("bad"), handlers={})
    committed = []
    status = host.submit_turn(
        root, request_id=first["request_id"], provenance={"source": "explicit synthetic test"},
        response=response("I will inspect and then test x=3.",
                          [call("inspect", "a"), call("commit", "b", x=3), call("unknown", "c")],
                          usage={"input_tokens": 9, "output_tokens": 4}),
        handlers={"inspect": lambda: {"seen": 0}, "commit": lambda x: committed.append(x) or {"tested": x}},
    )
    assert committed == [3]
    assert status["status"] == "awaiting_model"
    with pytest.raises(ValueError, match="consumed"):
        host.submit_turn(root, request_id=first["request_id"], response=response("bad"), handlers={})
    next_request = host.request_turn(root)
    assert next_request["step"] == 2
    messages = next_request["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "tool"]
    assert [m["tool_call_id"] for m in messages[2:]] == ["a", "b", "c"]
    assert json.loads(messages[3]["content"]) == {"tested": 3}
    assert "[error] unknown" in messages[4]["content"]
    done = host.submit_turn(root, request_id=next_request["request_id"],
                            response=response("Observed 3, fixture complete.", usage={"input_tokens": 6}), handlers={})
    assert done["status"] == "completed"
    assert done["usage_total"] == {"input_tokens": 15, "output_tokens": 4,
                                   "cache_read_tokens": None, "cache_creation_tokens": None}
    assert done["usage_turn_counts"]["output_tokens"] == 1
    assert host.status(root) == done
    with pytest.raises(RuntimeError, match="completed"):
        host.request_turn(root)


def test_steering_invalidates_a_request_without_losing_history(tmp_path):
    root = begin(tmp_path)
    old = host.request_turn(root)
    host.steer(root, "Keep problem fixed; prioritize the unresolved wall diagnostic.")
    new = host.request_turn(root)
    assert new["request_id"] != old["request_id"]
    assert new["step"] == old["step"] == 1
    assert new["messages"][-1]["content"].startswith("Keep problem fixed")
    with pytest.raises(ValueError):
        host.submit_turn(root, request_id=old["request_id"], response=response("old decision"), handlers={})


def test_incomplete_and_cap_are_not_agent_completion(tmp_path):
    root = begin(tmp_path, max_steps=1)
    req = host.request_turn(root)
    executed = []
    out = host.submit_turn(root, request_id=req["request_id"],
                           response=response("Try", [call("inspect", "q")]), handlers={"inspect": lambda: executed.append(1)})
    assert out["status"] == "awaiting_final_report" and out["n_steps"] == 1 and executed == [1]
    assert out["usage_total"] is None
    closing = host.request_turn(root)
    assert closing["phase"] == "final_report" and closing["tools"] == []
    out = host.submit_turn(root, request_id=closing["request_id"], response=response("Try again", [call("inspect", "r")]),
                           handlers={"inspect": lambda: executed.append(2)})
    assert out["status"] == "incomplete_response" and out["report_origin"] == "supervisor"
    assert out["search_stop_reason"] == "step_cap" and out["report_turns_used"] == 1 and executed == [1]
    root2 = begin(tmp_path / "other")
    req = host.request_turn(root2)
    out = host.submit_turn(root2, request_id=req["request_id"], response=response("partial", stop_reason="length"),
                           handlers={})
    assert out["status"] == "incomplete_response"


def test_crash_after_side_effect_fails_closed(tmp_path):
    root = begin(tmp_path)
    req = host.request_turn(root)
    charged = []
    def interrupted():
        charged.append(1)
        raise KeyboardInterrupt()
    action = response("Commit", [call("inspect", "charge")])
    with pytest.raises(KeyboardInterrupt):
        host.submit_turn(root, request_id=req["request_id"], response=action, handlers={"inspect": interrupted})
    assert host.status(root)["status"] == "interrupted"
    with pytest.raises(RuntimeError, match="interrupted"):
        host.request_turn(root)
    with pytest.raises(ValueError):
        host.submit_turn(root, request_id=req["request_id"], response=action, handlers={"inspect": interrupted})
    assert charged == [1]


def test_schema_unknown_call_cannot_reach_unoffered_handler_or_forge_observation(tmp_path):
    root = begin(tmp_path)
    req = host.request_turn(root)
    invoked = []
    def reject(x):
        raise ValueError("not an allowed construction")
    host.submit_turn(root, request_id=req["request_id"],
                     response=response("probe", [call("secret", "a"), call("commit", "b", x=3)]),
                     handlers={"secret": lambda: invoked.append(True), "commit": reject})
    m = host.request_turn(root)["messages"]
    assert not invoked and "[error] unknown tool" in m[-2]["content"]
    assert "[error] ValueError: not an allowed construction" in m[-1]["content"]


def test_provider_path_executes_model_then_tool_then_model_and_denies_external_injection(tmp_path):
    protected = begin(tmp_path / "provider", transport="provider", budget=1)
    req = host.request_turn(protected)
    with pytest.raises(ValueError, match="SDK responses"):
        host.submit_turn(protected, request_id=req["request_id"], response=response("fake"), handlers={})
    root = begin(tmp_path / "fixture", budget=1)
    observed_histories = []
    class MockProvider:
        model = "fixture"
        def chat(self, history, tools, system):
            assert tools == SCHEMAS and system.startswith(host.default_system_prompt())
            assert "computational_steps_remaining" in system
            observed_histories.append(history)
            if len(observed_histories) == 1:
                return provider.ChatResponse("Test 9", [provider.ToolCall("q", "commit", {"x": 9})], "tool_calls")
            assert history[-1].role == "user" and "Wrap up" in history[-1].content
            assert history[-2].tool_call_id == "q" and json.loads(history[-2].content) == {"x": 9}
            return provider.ChatResponse("Fixture finished", [], "stop", {"input_tokens": 8})
    out = host.run_provider(root, MockProvider(), {"commit": lambda x: {"x": x}}, progress=lambda: 2)
    assert out["status"] == "completed" and len(observed_histories) == 2
    assert out["usage_total"]["output_tokens"] is None


@pytest.mark.parametrize("bad_observer", [lambda: -1, lambda: 1 / 0])
def test_observer_failure_does_not_grant_an_extra_turn(tmp_path, bad_observer):
    root = begin(tmp_path, max_steps=1)
    req = host.request_turn(root)
    with pytest.raises((ValueError, ZeroDivisionError)):
        host.submit_turn(root, request_id=req["request_id"], response=response("try", [call("inspect", "i")]),
                         handlers={"inspect": lambda: 1}, progress=bad_observer)
    assert host.status(root)["status"] == "interrupted"
    with pytest.raises(RuntimeError, match="interrupted"):
        host.request_turn(root)


def test_trace_tampering_denies_replay(tmp_path):
    root = begin(tmp_path)
    req = host.request_turn(root)
    host.submit_turn(root, request_id=req["request_id"], response=response("test", [call("inspect", "i")]),
                     handlers={"inspect": lambda: "a particular tool reply"})
    tr = root / "trace.jsonl"
    tr.write_text(tr.read_text().replace("a particular tool reply", "forged success"))
    with pytest.raises(ValueError, match="binding mismatch"):
        host.request_turn(root)


def test_provider_gets_one_text_only_turn_after_resource_cap(tmp_path):
    root = begin(tmp_path)
    executed = []
    class Client:
        model = "fixture"
        def chat(self, history, tools, system):
            if tools:
                assert not executed
                return provider.ChatResponse("", [provider.ToolCall("q","commit",{"x":9})],"tool_calls")
            assert executed == [9] and history[-1].tool_call_id == "q"
            return provider.ChatResponse("Checked 9.", [], "stop", {"output_tokens": 3})
    result=host.run_provider(root, Client(), {"commit":lambda x: executed.append(x)},
                             resource_state=lambda: {"exhausted":bool(executed),"pending_reservation":None})
    assert result["status"] == "completed" and result["search_stop_reason"] == "resource_budget_exhausted"
    assert result["report_turns_used"] == 1 and result["usage_total"]["output_tokens"] == 3 and executed == [9]
    events = [json.loads(s) for s in (root / "trace.jsonl").read_text().splitlines()]
    final = [e for e in events if e.get("phase") == "final_report" and e["kind"] == "assistant"]
    assert len(final) == 1 and final[0]["request_to_response_seconds"] >= 0
    assert sum(e["kind"] == "report_dispatched" for e in events) == 1
