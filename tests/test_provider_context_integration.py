"""Finite provider contexts must preserve the paid ledger and the bound final-report turn."""
import json
from functools import partial

import pytest

from agenticdd import cli, cycle
from agenticdd.llm import host, provider
from agenticdd.__main__ import main as marvin_cli
from test_discovery_cycle import CAPTURE, FIT, IntegerPolicy, IntegerProblem, example_data, specification


MODEL = "streamed-marvin"
URL = "http://context-test.invalid/v1"


@pytest.fixture
def endpoint(monkeypatch):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from agenticdd.llm.vendored.llm import openai_client

    def serve(respond, *, write_note=None, note_usage=None):
        from agenticdd.llm.research_note import SYSTEM

        def dispatch(request):
            body = json.loads(request.content)
            writing = body["messages"][0]["content"] == SYSTEM
            if writing:
                result = (write_note(body) if write_note else json.dumps(
                    {"hypotheses": [], "rejected_approaches": [], "next_experiment": ""}))
            else:
                result = respond(body)
            if isinstance(result, dict):
                return httpx.Response(400, json={"error": result})
            if isinstance(result, str):
                deltas = [{"content": result}]
                finish = "stop"
            else:
                ident, name, args = result
                wire = json.dumps(args)
                cut = len(wire) // 2
                deltas = [{"tool_calls": [{"index": 0, "id": ident, "type": "function",
                                           "function": {"name": name, "arguments": wire[:cut]}}]},
                          {"tool_calls": [{"index": 0, "function": {"arguments": wire[cut:]}}]}]
                finish = "tool_calls"
            packets = []
            for index, delta in enumerate(deltas):
                reason = finish if index == len(deltas) - 1 else None
                chunk = dict(id="fixture", object="chat.completion.chunk", model=body["model"], created=0,
                             choices=[dict(index=0, delta=delta, finish_reason=reason)])
                packets.append("data: " + json.dumps(chunk))
            if writing:
                usage = note_usage if note_usage is not None else dict(prompt_tokens=13, completion_tokens=7, total_tokens=20)
                packets.append("data: " + json.dumps(dict(
                    id="fixture", object="chat.completion.chunk", model=body["model"], created=0, choices=[], usage=usage)))
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="\n\n".join([*packets, "data: [DONE]", ""]))
        client = httpx.Client(transport=httpx.MockTransport(dispatch))
        monkeypatch.setattr(openai_client, "OpenAI", partial(openai.OpenAI, http_client=client, max_retries=0))
        return client
    return serve


def events(path):
    return [json.loads(row) for row in (path / "trace.jsonl").read_text().splitlines()]


def check_tool_pairs(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            pending.remove(message["tool_call_id"])
        else:
            assert not pending, "provider request splits a completed tool call from its receipt"
            pending.update(call["id"] for call in message.get("tool_calls", ()))
    assert not pending


CONTEXT_ERROR = {"type": "exceed_context_size_error", "code": 400, "n_prompt_tokens": 34192,
                 "n_ctx": 32768, "message": "request (34192 tokens) exceeds the available context size (32768 tokens)"}


@pytest.mark.parametrize("reject_on", [2, 3], ids=["research", "final-report"])
def test_streamed_context_error_retries_one_request_without_recharging_job(tmp_path, endpoint, reject_on):
    path = tmp_path / "host"
    tool = cli.schema("charge_once", "Record one enumerated packing.")
    host.create_session(path, user_prompt="Test packing family P-12.", tools=[tool], model=MODEL,
                        transport="provider", provider="openai-compatible", max_steps=2, append_only_limits=True)
    frozen_manifest = (path / "session.json").read_bytes()
    prefix = (path / "trace.jsonl").read_bytes()
    bodies = []
    paid = []
    record = {"receipt": "packing-1", "verified_count": 123, "individual_scores": list(range(1800))}

    def respond(body):
        bodies.append(body)
        if len(bodies) == 1:
            return ("initial-job", "charge_once", {})
        if len(bodies) == reject_on:
            return CONTEXT_ERROR
        if body["tools"]:
            return ("second-job", "charge_once", {})
        return "Reported both settled packings."

    def charge():
        paid.append(len(paid) + 1)
        return record

    with endpoint(respond):
        client = provider.get_client("openai-compatible", MODEL, base_url=URL)
        result = host.run_provider(path, client, {"charge_once": charge},
                                   context_window=32768, completion_reserve=6144,
                                   context_summary=lambda: {"packing": "P-12", "paid_jobs": len(paid),
                                                            "last_verified": 123})
    assert result["status"] == "completed" and result["report_origin"] == "marvin"
    assert result["n_steps"] == 2 and result["report_turns_used"] == 1
    assert len(bodies) == 4 and bodies[-1]["tools"] == []
    assert len(json.dumps(bodies[reject_on]["messages"])) < len(json.dumps(bodies[reject_on-1]["messages"]))
    assert all("P-12" in json.dumps(b["messages"]) for b in bodies)
    for body in bodies:
        check_tool_pairs(body["messages"])
    assert (path / "session.json").read_bytes() == frozen_manifest
    assert (path / "trace.jsonl").read_bytes().startswith(prefix)
    journal = events(path)
    assert [json.loads(e["content"]) for e in journal if e["kind"] == "tool"] == [record, record]
    assert len({e["request_id"] for e in journal if e["kind"] == "requested"}) == 3
    assert paid == [1, 2]


def test_unrelated_streamed_bad_request_is_not_retried(tmp_path, endpoint):
    openai = pytest.importorskip("openai")
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Inspect the lattice witnesses.", tools=[cli.TOOLS[0]], model=MODEL,
                        transport="provider", provider="openai-compatible")
    calls = []
    def reject(body):
        calls.append(body)
        return {"message": "The tool schema is invalid.", "code": "invalid_schema", "type": "invalid_request_error"}
    with endpoint(reject):
        client = provider.get_client("openai-compatible", MODEL, base_url=URL)
        with pytest.raises(openai.BadRequestError):
            host.run_provider(path, client, {}, context_window=32768, completion_reserve=6144)
    state = host.status(path)
    assert len(calls) == 1 and state["status"] == "awaiting_model" and state["n_steps"] == 0
    assert not any(e["kind"] in {"tool", "assistant"} for e in events(path))


class TwoRefitsPolicy(IntegerPolicy):
    def fit(self, task, objects, settings, seed, previous=None):
        if len(self.fits) == 2:
            self.capture_draw = 9
        return super().fit(task, objects, settings, seed, previous=previous)


def test_discovery_cli_projects_current_refit_advice_across_multiple_paid_rounds(tmp_path, monkeypatch, endpoint, capsys):
    task, policy = IntegerProblem(), TwoRefitsPolicy(capture_draw=0)
    contract = specification(budget=20000, baseline_trials=4, cheap_trials=1, capture_trials=4,
                             comparison_arms=[], terminal_utility=dict(kind="best_score", arm="nft", target=999,
                                                                     marginal_gain_threshold=1))
    cycle.create(tmp_path, contract, example_data(), task=task, policy=policy, development=True)
    for stage, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        cycle.advance(tmp_path, stage, settings, task=task, policy=policy,
                      expected_revision=cycle.inspect(tmp_path)["revision"])
    before = cycle.inspect(tmp_path)
    assert before["phase"] == "capture_failed"
    cli.attach(tmp_path, MODEL, "openai-compatible", 19, append_only_limits=True)
    monkeypatch.setattr(cli, "_runtime", lambda root: (task, policy))
    path = tmp_path / "host"
    original_manifest = (path / "session.json").read_bytes()
    bodies, advertised = [], []
    def respond(body):
        turn = len(bodies)
        bodies.append(body)
        state = cycle.inspect(tmp_path)
        if not body["tools"]:
            return "The recorded decision closes this campaign."
        if turn < 12:
            return f"inspect-{turn}", "inspect_discovery", {}
        revision = state["revision"]
        if state["phase"] == "search":
            return "stop", "advance_discovery", dict(action="stop", settings={
                "reason": "marginal_gain", "forecast_gain_per_cost": 0, "rationale": "Two recovery rounds completed."},
                expected_revision=revision, mode="live")
        advice = state["capture_recovery"]
        if not advice:
            return f"advice-{revision}", "suggest_capture_refit", {"expected_revision": revision}
        advertised.append((body, advice["advice_id"], revision))
        return f"paid-{revision}", "advance_discovery", {
            **advice["apply"], "mode": "live", "forecast": {"expected_gain": 0.5, "rationale": "Repeat the paired panel."}}

    with endpoint(respond):
        marvin_cli(["discovery", "run", str(tmp_path), "--base-url", URL,
                        "--context-window", "32768", "--completion-reserve", "6144"])
    final = json.loads(capsys.readouterr().out)
    assert final["status"] == "completed" and final["report_origin"] == "marvin"
    assert final["n_steps"] == 19 and final["report_turns_used"] == 1 and bodies[-1]["tools"] == []
    assert len(bodies) == 20
    # In a raw append-only payload the first paid receipt and all twelve identical inspects persist.
    assert "inspect-0" not in json.dumps(bodies[-1]["messages"])
    assert (path / "session.json").read_bytes() == original_manifest
    assert len([e for e in events(path) if e["kind"] == "tool"]) == 19
    assert "Two recovery rounds completed." in json.dumps(bodies[-1]["messages"])
    for body in bodies:
        check_tool_pairs(body["messages"])
    for body, advice_id, revision in advertised:
        view = json.dumps(body["messages"])
        assert advice_id in view and str(revision) in view
    hist = cycle.evidence(tmp_path)["history"]
    paid = [e for e in hist if e.get("submitted_advice_id")]
    assert [e["action"] for e in paid] == ["refit", "capture", "refit", "capture"]
    assert paid[0]["submitted_advice_id"] == paid[1]["submitted_advice_id"]
    assert paid[2]["submitted_advice_id"] == paid[3]["submitted_advice_id"] != paid[0]["submitted_advice_id"]
    settled = cycle.inspect(tmp_path)
    assert settled["phase"] == "stopped" and settled["stop_reason"]["reason"] == "marginal_gain"
    assert settled["spent"] == before["spent"] + sum(e["charged"] for e in paid)
    assert settled["remaining"] + settled["spent"] == contract["budget"]
