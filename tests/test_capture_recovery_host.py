"""Operator boundaries for capture recovery in contracted Marvin sessions."""
import json

import pytest

from agenticdd import cli
from agenticdd.llm import host
from agenticdd.llm.provider import ChatResponse, ToolCall


def test_marvin_can_request_a_refit_but_cannot_grant_units(tmp_path, monkeypatch):
    advice = {"settings": {"updates": 4}, "capture_settings": {"steps": 2}}
    monkeypatch.setattr(cli.cycle, "suggest_refit", lambda root, expected_revision: advice, raising=False)
    monkeypatch.setattr(cli.cycle, "state", lambda root: {"contract": {}})
    monkeypatch.setattr(cli, "_runtime", lambda root: (None, None))
    handlers = cli.handlers(tmp_path)
    for tools in (cli.TOOLS, cli.marvin_tools(), cli.marvin_tools(adviser=False)):
        names = {tool["name"] for tool in tools}
        assert "suggest_capture_refit" in names
        assert "review_budget" not in names
    assert "review_budget" not in handlers
    assert handlers["suggest_capture_refit"](expected_revision=7) == advice
    assert handlers["preview_discovery"]("refit", {}, 7) == advice


def test_operator_decision_is_delivered_once_to_paused_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    request = host.request_turn(path)
    host.submit_turn(path, request_id=request["request_id"], handlers={},
                     response={"content": "CLARIFICATION_REQUEST\nMore numerical units?", "tool_calls": []})
    seen = []
    def review(root, request_id, *, additional_units=None):
        assert (path / ".writer-owner").is_symlink()
        seen.append((request_id, additional_units))
        return {"phase": "capture_failed", "remaining": 900, "budget_review": None}
    monkeypatch.setattr(cli.cycle, "review_budget", review, raising=False)
    args = ["review-budget", str(tmp_path), "--request-id", "r4", "--additional-units", "450"]
    cli.main(args)
    cli.main(args)
    assert seen == [("r4", 450), ("r4", 450)]
    assert host.status(path)["status"] == "awaiting_model"
    transcript = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    assert len([e for e in transcript if e.get("budget_decision_id") == "r4"]) == 1
    assert any("450" in m["content"] for m in host.request_turn(path)["messages"] if m["role"] == "user")
    assert not list(tmp_path.glob("discovery.sqlite3"))


def test_held_provider_returns_before_a_second_inference(tmp_path):
    path = tmp_path/"host"
    tool = cli.schema("propose", "Request a numerical review")
    host.create_session(path, user_prompt="Test", model="fixture", transport="test_fixture",
                        tools=[tool, cli.schema("later", "Work submitted after the request")])
    pending = {}
    def propose():
        pending.update(request_id="r4", required=500, remaining=50)
        return dict(budget_review=pending)
    class Client:
        model = "fixture"
        calls = 0
        def chat(self, *args):
            self.calls += 1
            assert self.calls == 1
            return ChatResponse(content="", stop_reason="tool_use", tool_calls=[
                ToolCall(id="a", name="propose", arguments={}), ToolCall(id="b", name="later", arguments={})])
    client = Client()
    later = []
    result = host.run_provider(path, client, {"propose": propose, "later": lambda: later.append(1)},
                               budget_review=lambda: pending or None)
    assert later == []
    assert result["status"] == "awaiting_budget_review" and result["budget_review"] == pending
    assert result["n_steps"] == 1
    assert host.status(path, budget_review=lambda: pending)["status"] == "awaiting_budget_review"
    with pytest.raises(RuntimeError, match="budget review"):
        host.request_turn(path, budget_review=lambda: pending)
    assert client.calls == 1


def test_restart_delivers_committed_decision_before_reusing_an_old_request(tmp_path, monkeypatch):
    (tmp_path / "discovery.sqlite3").touch()
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    old = host.request_turn(path)
    decision = {"request_id": "interrupted-review", "additional_units": 17, "decision": "extend"}
    monkeypatch.setattr(cli.cycle, "inspect", lambda root: {"last_budget_decision": decision, "budget_review": None})
    request = cli.session_command(tmp_path, "request")
    assert request["request_id"] != old["request_id"]
    assert request == cli.session_command(tmp_path, "request")
    assert [m["role"] for m in request["messages"]][-1] == "user"
    assert "17 additional numerical units" in request["messages"][-1]["content"]


@pytest.mark.parametrize("phase", ["capture_failed", "capture_saturated", "capture_inconclusive"])
def test_plain_session_cannot_report_while_a_refit_is_required(tmp_path, monkeypatch, phase):
    path = tmp_path / "host"
    (tmp_path / "discovery.sqlite3").touch()
    monkeypatch.setattr(cli.cycle, "state", lambda root: {"contract": {}})
    monkeypatch.setattr(cli.cycle, "inspect", lambda root: {"phase": phase})
    monkeypatch.setattr(cli, "handlers", lambda root: {})
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    request = cli.session_command(tmp_path, "request")
    packet = tmp_path / "packet.json"
    packet.write_text(json.dumps({"request_id": request["request_id"], "response": {"content": "Done.", "tool_calls": []}}))
    with pytest.raises(ValueError, match="stop reason"):
        cli.session_command(tmp_path, "respond", packet=packet)


def test_decline_opens_one_report_turn_without_reopening_research(tmp_path):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    with host.session_writer(path):
        host.record_budget_decision(path, "declined", None)
        host.record_budget_decision(path, "declined", None)
    request = host.request_turn(path)
    assert request["phase"] == "final_report" and request["tools"] == []
    assert any("declined" in m["content"] for m in request["messages"] if m["role"] == "user")
    final = host.submit_turn(path, request_id=request["request_id"], handlers={},
                             response={"content": "The operator stopped the campaign.", "tool_calls": []})
    assert final["status"] == "completed" and final["n_steps"] == 0 and final["report_turns_used"] == 1


def test_completed_host_rejects_new_grant_before_settlement(tmp_path, monkeypatch):
    (tmp_path / "discovery.sqlite3").touch()
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    request = host.request_turn(path)
    host.submit_turn(path, request_id=request["request_id"], handlers={},
                     response={"content": "The session is complete.", "tool_calls": []})
    monkeypatch.setattr(cli.cycle, "inspect", lambda root: {"budget_review": {"request_id": "r5"}})
    called = []
    monkeypatch.setattr(cli.cycle, "review_budget", lambda *args, **kw: called.append(1) or {"remaining": 500})
    with pytest.raises(SystemExit):
        cli.main(["review-budget", str(tmp_path), "--request-id", "r5", "--additional-units", "500"])
    assert called == []


def test_status_identifies_undelivered_decision_after_clarification(tmp_path, monkeypatch):
    (tmp_path / "discovery.sqlite3").touch()
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=[cli.TOOLS[0]])
    req = host.request_turn(path)
    host.submit_turn(path, request_id=req["request_id"], handlers={},
                     response={"content": "CLARIFICATION_REQUEST\nMore units?", "tool_calls": []})
    decision = {"request_id": "waiting", "additional_units": 17, "decision": "extend"}
    monkeypatch.setattr(cli.cycle, "inspect", lambda root: {"last_budget_decision": decision, "budget_review": None})
    state = cli.session_command(tmp_path, "status")
    assert state["pending_budget_notice"] == "waiting"
    assert state["status"] == "awaiting_clarification"


@pytest.mark.parametrize("reply", ["Done.", "CLARIFICATION_REQUEST\nCan I stop or buy more units?"])
@pytest.mark.parametrize("phase,advice,expected", [
    ("capture_failed", None, "preview_discovery"),
    ("capture_saturated", {"settings": {"updates": 2}}, "refit"),
    ("capture", {"capture_settings": {"steps": 2}}, "capture"),
])
def test_provider_redirects_text_during_mandatory_recovery(tmp_path, monkeypatch, reply, phase, advice, expected):
    (tmp_path / "discovery.sqlite3").touch()
    path = tmp_path / "host"
    legacy_tools = [t for t in cli.TOOLS if t["name"] in ("advance_discovery", "preview_discovery")]
    host.create_session(path, user_prompt="Test", model="fixture", transport="provider",
                        provider="openai-compatible", tools=legacy_tools, max_steps=8)
    state = {"phase": phase, "revision": 3, "capture_recovery": advice}
    monkeypatch.setattr(cli.cycle, "inspect", lambda root: dict(state))
    def suggest(**settings):
        assert settings["action"] == "refit" and settings["settings"] == {}
        state["capture_recovery"] = {"settings": {"updates": 2}, "capture_settings": {"steps": 2}}
        return state["capture_recovery"]
    def advance(action, **settings):
        assert action == ("capture" if state["phase"] == "capture" else "refit")
        state["phase"] = "search" if action == "capture" else "capture"
        state["revision"] += 1
        if action == "capture":
            state["capture_recovery"] = None
        return dict(state)
    monkeypatch.setattr(cli, "handlers", lambda root: {"preview_discovery": suggest, "advance_discovery": advance})
    class Client:
        model = "fixture"
        calls = 0
        def chat(self, messages, tools, system):
            self.calls += 1
            if self.calls == 1:
                return ChatResponse(reply, [], "stop", {"output_tokens": 7})
            if self.calls == 2:
                assert messages[-2].role == "assistant" and messages[-2].content == reply
                assert messages[-1].role == "user" and expected in messages[-1].content
            if state["phase"] == "search":
                return ChatResponse("Capture passed.", [], "stop", {"output_tokens": 3})
            proposal = state["capture_recovery"]
            action = "capture" if state["phase"] == "capture" else "refit"
            recipe = (proposal or {}).get("capture_settings" if action == "capture" else "settings", {})
            call = ToolCall(str(self.calls), "advance_discovery" if proposal else "preview_discovery",
                            {"action": action, "settings": recipe, "expected_revision": state["revision"], "mode": "live"})
            return ChatResponse("", [call], "tool_use", {"output_tokens": 2})
    client = Client()
    monkeypatch.setattr(cli, "get_client", lambda *a, **kw: client)
    monkeypatch.setattr(host, "is_configured_client", lambda name, value: name == "openai-compatible" and value is client)
    result = cli.session_command(tmp_path, "run", base_url="http://fixture.invalid")
    calls = 3 if phase == "capture" else (5 if advice is None else 4)
    assert state["phase"] == "search" and result["status"] == "completed" and result["report_origin"] == "marvin"
    assert result["n_steps"] == calls and result["usage_total"]["output_tokens"] == 10 + 2 * (calls - 2)
    trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    assert len([e for e in trace if e["kind"] == "research_dispatched"]) == calls
    assert not any(e["kind"] == "clarification_requested" for e in trace)


@pytest.mark.parametrize("reason", ["step_cap", "resource_budget_exhausted"])
def test_premature_reply_preserves_independent_host_limits(tmp_path, reason):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="test_fixture",
                        tools=[cli.TOOLS[0]], max_steps=1 if reason == "step_cap" else 8)
    class Client:
        model = "fixture"
        calls = 0
        def chat(self, messages, tools, system):
            self.calls += 1
            assert bool(tools) == (self.calls == 1)
            assert self.calls <= 2
            return ChatResponse("Done.", [], "stop", {"output_tokens": 2})
    client = Client()
    def resources():
        return {"exhausted": client.calls > 0, "pending_reservation": None}
    result = host.run_provider(path, client, {}, report_ready=lambda: False,
                               resource_state=resources if reason == "resource_budget_exhausted" else None,
                               recovery_instruction=lambda: "Call suggest_capture_refit.")
    assert result["status"] == "incomplete_response" and result["search_stop_reason"] == reason
    assert result["n_steps"] == 1 and result["report_turns_used"] == 1
    assert result["usage_total"]["output_tokens"] == 4


def test_reconcile_delivers_interrupted_recovery_instruction_without_replaying_inference(tmp_path, monkeypatch):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="test_fixture", tools=[cli.TOOLS[0]])
    class Client:
        model = "fixture"
        def chat(self, *args):
            return ChatResponse("Done.", [], "stop", {"output_tokens": 7})
    append = host._append
    def interrupt(path, manifest, events, kind, **metadata):
        if metadata.get("host_instruction") == "capture_recovery":
            raise OSError("interrupted instruction")
        return append(path, manifest, events, kind, **metadata)
    with monkeypatch.context() as patch:
        patch.setattr(host, "_append", interrupt)
        with pytest.raises(OSError, match="interrupted instruction"):
            host.run_provider(path, Client(), {}, report_ready=lambda: False,
                              recovery_instruction=lambda: "Call suggest_capture_refit.")
    assert host.status(path)["status"] == "interrupted"
    state = host.reconcile_tools(path, reconcile=lambda: {}, recovered_result=lambda *args: {})
    assert state["recovered"] and state["status"] == "awaiting_model"
    assert state["usage_total"]["output_tokens"] == 7 and state["n_steps"] == 1
    request = host.request_turn(path)
    assert request["messages"][-1] == {"role": "user", "content": "Call suggest_capture_refit."}


def test_clarification_outside_capture_recovery_still_reaches_the_operator(tmp_path):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="test_fixture", tools=[cli.TOOLS[0]])
    class Client:
        model = "fixture"
        def chat(self, *args):
            return ChatResponse("CLARIFICATION_REQUEST\nWhich symmetry is intended?", [], "stop")
    result = host.run_provider(path, Client(), {}, report_ready=lambda: False,
                               recovery_instruction=lambda: cli._capture_recovery_instruction({"phase": "fit"}))
    assert result["status"] == "awaiting_clarification" and result["clarification"] == "Which symmetry is intended?"


@pytest.mark.parametrize("route,budget", [("advance_discovery", 20_000), ("advance_discovery", 35),
                                         ("preview_discovery", 20_000), ("suggest_capture_refit", 20_000)])
def test_persisted_manifest_selects_only_its_available_refit_advice_tool(tmp_path, monkeypatch, route, budget):
    from test_capture_recovery_protocol import fail_first_capture
    from test_discovery_cycle import IntegerProblem
    from agenticdd import cycle

    _, policy, failed = fail_first_capture(tmp_path, budget=budget)
    monkeypatch.setattr(cli, "_runtime", lambda root: (IntegerProblem(), policy))
    tools = [cli.schema("inspect_discovery", "Inspect"), cli.schema("advance_discovery", "Advance",
             cli.ACTION_FIELDS, tuple(cli.ACTION_FIELDS)), cli.schema("read_discovery_evidence", "Read evidence")]
    if route != "advance_discovery":
        tools.extend(t for t in cli.TOOLS if t["name"] == route)
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=tools)
    manifest = (path / "session.json").read_bytes()
    packet = tmp_path / "response.json"
    def dispatch(text, calls):
        request = cli.session_command(tmp_path, "request")
        packet.write_text(json.dumps({"request_id": request["request_id"], "response": {"content": text, "tool_calls": calls}}))
        return cli.session_command(tmp_path, "respond", packet=packet)
    def call(name, kwargs):
        result = dispatch("", [{"id": name, "name": name, "arguments": kwargs}])
        journal = [json.loads(row) for row in (path / "trace.jsonl").read_text().splitlines()]
        content = next(e["content"] for e in reversed(journal) if e["kind"] == "tool")
        return result, content

    _, inspected = call("inspect_discovery", {})
    assert json.loads(inspected)["required_tool"] == route
    assert route in json.loads(inspected)["refit_advice"]
    with pytest.raises(ValueError) as premature:
        dispatch("Done.", [])
    assert route in str(premature.value)
    args = {"action": "refit", "settings": {}, "expected_revision": failed["revision"]}
    if route != "advance_discovery":
        _, invalid = call("advance_discovery", args)
        assert invalid.startswith("[error]")
        assert cycle.inspect(tmp_path)["capture_recovery"] is None
    status, content = call(route, {"expected_revision": failed["revision"]} if route == "suggest_capture_refit" else args)
    proposal = json.loads(content)
    assert (path / "session.json").read_bytes() == manifest
    assert cycle.inspect(tmp_path)["spent"] == failed["spent"] and policy.previous == [None]
    if budget == 35:
        assert status["status"] == "awaiting_budget_review" and proposal["budget_review"]["remaining"] == 1
        return
    _, fit = call("advance_discovery", dict(args, settings=proposal["settings"]))
    assert json.loads(fit)["phase"] == "capture"
    assert cycle.inspect(tmp_path)["spent"] == failed["spent"] + proposal["settings"]["updates"]
    assert policy.previous == [None, "fit-1"]


def last_host_turn_with_budget_request(root, monkeypatch):
    from test_capture_recovery_protocol import fail_first_capture
    from test_discovery_cycle import IntegerProblem
    _, policy, failed = fail_first_capture(root, budget=35)
    monkeypatch.setattr(cli, "_runtime", lambda root: (IntegerProblem(), policy))
    host.create_session(root / "host", user_prompt="Test", model="fixture",
                        transport="external_host", tools=cli.TOOLS, max_steps=1)
    request = cli.session_command(root, "request")
    packet = root / "packet.json"
    call = {"id": "quote", "name": "suggest_capture_refit", "arguments": {"expected_revision": failed["revision"]}}
    packet.write_text(json.dumps({"request_id": request["request_id"], "response": {"content": "", "tool_calls": [call]}}))
    return cli.session_command(root, "respond", packet=packet)


def test_last_turn_quote_keeps_receipt_and_offers_only_final_report(tmp_path, monkeypatch):
    settled = last_host_turn_with_budget_request(tmp_path, monkeypatch)
    assert settled["status"] == "awaiting_final_report"
    assert settled["search_stop_reason"] == "step_cap" and settled["computational_steps_remaining"] == 0
    assert settled["budget_review"] == cli.cycle.inspect(tmp_path)["budget_review"]
    request = cli.session_command(tmp_path, "request")
    assert request["phase"] == "final_report" and request["tools"] == []


def test_last_turn_recovery_reports_the_committed_quote_after_losing_its_tool_receipt(tmp_path, monkeypatch):
    append = host._append
    def lose_tool_receipt(root, manifest, events, kind, **data):
        if kind == "tool":
            raise OSError("lost quote receipt")
        return append(root, manifest, events, kind, **data)

    with monkeypatch.context() as failure:
        failure.setattr(host, "_append", lose_tool_receipt)
        with pytest.raises(OSError, match="lost quote receipt"):
            last_host_turn_with_budget_request(tmp_path, failure)
    held = cli.cycle.inspect(tmp_path)
    review = held["budget_review"]
    recovered = cli.recover_campaign(tmp_path, held["revision"])
    assert recovered["recovered"] and recovered["search_stop_reason"] == "step_cap"
    assert cli.cycle.inspect(tmp_path) == held
    request = cli.session_command(tmp_path, "request")
    assert request["phase"] == "final_report" and request["tools"] == []
    notice, = (m["content"] for m in request["messages"] if review["request_id"] in m["content"])
    assert "pending" in notice and json.loads(notice.splitlines()[-1]) == review
    trace = [json.loads(row) for row in (tmp_path / "host" / "trace.jsonl").read_text().splitlines()]
    tool, = (event for event in trace if event["kind"] == "tool")
    assert json.loads(tool["content"])["executed_again"] is False
    boundary, = (event for event in trace if event["kind"] == "report_opened")
    assert boundary["recovered"] is True and boundary["budget_review"] == review


def test_last_turn_positive_grant_has_no_effect_but_decline_can_settle_and_report(tmp_path, monkeypatch):
    last_host_turn_with_budget_request(tmp_path, monkeypatch)
    initial = cli.cycle.inspect(tmp_path)
    review = initial["budget_review"]
    args = ["review-budget", str(tmp_path), "--request-id", review["request_id"]]
    with pytest.raises(SystemExit):
        cli.main([*args, "--additional-units", str(review["minimum_additional_units"])])
    assert cli.cycle.inspect(tmp_path) == initial
    cli.main([*args, "--decline"])
    finished = cli.cycle.inspect(tmp_path)
    assert finished["phase"] == "stopped" and finished["stop_reason"]["reason"] == "budget"
    assert finished["spent"] == initial["spent"] and finished["budget"] == initial["budget"]
    report = cli.session_command(tmp_path, "request")
    assert report["phase"] == "final_report" and report["tools"] == []
    packet = tmp_path / "report.json"
    packet.write_text(json.dumps({"request_id": report["request_id"], "response": {"content": "The last capture failed.", "tool_calls": []}}))
    final = cli.session_command(tmp_path, "respond", packet=packet)
    assert final["status"] == "completed" and final["search_stop_reason"] == "step_cap"
    assert final["report_origin"] == "marvin" and final["n_steps"] == 1


@pytest.mark.parametrize("entry", ["request", "provider", "status"])
def test_active_resource_exhaustion_takes_precedence_over_budget_review(tmp_path, entry):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="test_fixture", tools=[cli.TOOLS[0]])
    def resources():
        return {"pending_reservation": None, "exhausted": True, "remaining_active_seconds": 0.0, "tool_calls_remaining": 3}
    def pending():
        return {"request_id": "unresolved", "remaining": 1}
    kwargs = {"resource_state": resources, "budget_review": pending}
    if entry == "status":
        result = host.status(path, **kwargs)
        assert result["status"] == "awaiting_final_report" and result["budget_review"] == pending()
        assert result["search_stop_reason"] == "resource_budget_exhausted"
    elif entry == "request":
        request = host.request_turn(path, **kwargs)
        assert request["phase"] == "final_report" and request["tools"] == []
    else:
        class Client:
            model = "fixture"
            def chat(self, messages, tools, system):
                assert tools == []
                return ChatResponse("The host time allowance ended.", [], "stop")
        result = host.run_provider(path, Client(), {}, **kwargs)
        assert result["status"] == "completed" and result["n_steps"] == 0


def test_hold_on_last_clarification_turn_does_not_restore_model_steps(tmp_path):
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host",
                        tools=[cli.TOOLS[0]], max_steps=1)
    request = host.request_turn(path)
    host.submit_turn(path, request_id=request["request_id"], handlers={},
                     response={"content": "CLARIFICATION_REQUEST\nMore units?", "tool_calls": []})
    pending = lambda: {"request_id": "operator-hold"}
    assert host.status(path, budget_review=pending)["status"] == "awaiting_final_report"
    assert host.request_turn(path, budget_review=pending)["phase"] == "final_report"


def test_hard_cap_report_preserves_unanswered_review_and_can_be_declined_later(tmp_path, monkeypatch):
    ended = last_host_turn_with_budget_request(tmp_path, monkeypatch)
    review = ended["budget_review"]
    request = cli.session_command(tmp_path, "request")
    packet = tmp_path / "report.json"
    assert any(review["request_id"] in m["content"] and "pending" in m["content"] for m in request["messages"])
    packet.write_text(json.dumps({"request_id": request["request_id"], "response": {
        "content": "The turn cap ended this run. The request for more units is pending.", "tool_calls": []}}))
    finished = cli.session_command(tmp_path, "respond", packet=packet)
    assert finished["status"] == "completed" and finished["report_origin"] == "marvin"
    assert finished["search_stop_reason"] == "step_cap" and finished["budget_review"] == review
    numerical = cli.cycle.inspect(tmp_path)
    assert numerical["phase"] == "awaiting_budget_review" and numerical.get("stop_reason") is None
    assert numerical["budget_decisions"] == []
    journal = tmp_path / "host" / "trace.jsonl"
    closed_history = journal.read_bytes()
    args = ["review-budget", str(tmp_path), "--request-id", review["request_id"]]
    with pytest.raises(SystemExit):
        cli.main([*args, "--additional-units", str(review["minimum_additional_units"])])
    cli.main([*args, "--decline"])
    assert cli.cycle.inspect(tmp_path)["stop_reason"]["reason"] == "budget"
    assert journal.read_bytes() == closed_history
