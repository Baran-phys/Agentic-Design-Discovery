"""The production streaming adapter can buy an exact refit by its durable advice ID."""
import json
from functools import partial

import pytest

from agenticdd import cli, cycle, fit_adviser
from agenticdd.llm import host
from test_capture_recovery_protocol import ImprovingPolicy
from test_discovery_cycle import CAPTURE, FIT, IntegerProblem, example_data, specification


STORED_LR = 0.0017298112562031153
ECHOED_LR = 0.0017298112562031
MODEL = "DeepSeek-V4.1-Flash-1017"


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    task, policy = IntegerProblem(), ImprovingPolicy()
    contract = specification(
        budget=200, baseline_trials=4, cheap_trials=1, capture_trials=4,
        comparison_arms=[], terminal_utility=dict(kind="best_score", arm="nft", target=999,
                                                marginal_gain_threshold=1),
    )
    cycle.create(tmp_path, contract, example_data(), task=task, policy=policy, development=True)
    for action, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        cycle.advance(tmp_path, action, settings, task=task, policy=policy,
                      expected_revision=cycle.inspect(tmp_path)["revision"])
    assert cycle.inspect(tmp_path)["phase"] == "capture_failed"
    # Replay the rate observed on a cluster while retaining the real proposal writer, ID and tariff.
    monkeypatch.setattr(fit_adviser, "suggest", lambda state, max_updates: dict(FIT, lr=STORED_LR))
    monkeypatch.setattr(cli, "_runtime", lambda root: (task, policy))
    revision = cycle.inspect(tmp_path)["revision"]
    return tmp_path, policy, cycle.suggest_refit(tmp_path, revision)


@pytest.fixture
def stream(monkeypatch):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from agenticdd.llm.vendored.llm import openai_client

    turns = []
    def reply(request):
        calls = turns.pop(0)
        packets = []
        # Split each arguments string across SSE deltas, including inside the learning-rate digits.
        for index, (ident, name, args) in enumerate(calls):
            wire = json.dumps(args)
            cut = wire.index("0.001729") + 10 if "0.001729" in wire else len(wire) // 2
            packets.extend([
                {"tool_calls": [{"index": index, "id": ident, "type": "function",
                                 "function": {"name": name, "arguments": wire[:cut]}}]},
                {"tool_calls": [{"index": index, "function": {"arguments": wire[cut:]}}]},
            ])
        if not calls:
            packets.append({"content": "The bounded fixture ended."})
        events = []
        for i, delta in enumerate(packets):
            finish = ("tool_calls" if calls else "stop") if i == len(packets) - 1 else None
            event = dict(id="fixture", object="chat.completion.chunk", model=MODEL, created=0,
                         choices=[dict(index=0, delta=delta, finish_reason=finish)])
            events.append("data: " + json.dumps(event))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content="\n\n".join([*events, "data: [DONE]", ""]))
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(openai_client, "OpenAI", partial(openai.OpenAI, http_client=client, max_retries=0))
        yield turns


def stage(ident, action, settings, revision, *, paid=False):
    args = dict(action=action, settings=settings, expected_revision=revision, mode="live")
    if paid:
        args["forecast"] = {"expected_gain": 0.5, "rationale": "Recheck the fitted sampler."}
    return ident, "advance_discovery" if paid else "preview_discovery", args


def run(root):
    return cli.session_command(root, "run", base_url="http://fixture.invalid/v1")


def tool_results(root):
    events = (root / "host" / "trace.jsonl").read_text().splitlines()
    return {entry["tool_call_id"]: entry["content"] for entry in map(json.loads, events) if entry["kind"] == "tool"}


def test_streamed_refit_reference_preserves_exact_rate_and_rejects_overrides(campaign, stream):
    root, policy, advice = campaign
    rev, exact = advice["revision"], advice["settings"]
    ref = {"advice_id": advice["advice_id"]}
    cli.attach(root, MODEL, "openai-compatible", 2, append_only_limits=True)
    before = cycle.inspect(root)
    stream.extend([
        [("advice", "suggest_capture_refit", {"expected_revision": rev})],
        [stage("echo", "refit", dict(exact, lr=ECHOED_LR), rev),
         stage("full", "refit", exact, rev),
         stage("wrong-id", "refit", {"advice_id": "0"*64}, rev, paid=True),
         stage("old-revision", "refit", ref, rev-1, paid=True),
         stage("override", "refit", dict(ref, lr=ECHOED_LR), rev, paid=True),
         stage("wrong-stage", "capture", ref, rev, paid=True),
         stage("reference", "refit", ref, rev)],
        [],
    ])
    outcome = run(root)
    receipts = tool_results(root)
    assert json.loads(receipts["advice"])["settings"]["lr"] == STORED_LR
    assert all(receipts[key].startswith("[error]") for key in ("echo", "wrong-id", "old-revision", "override", "wrong-stage"))
    full = json.loads(receipts["full"])
    assert not receipts["reference"].startswith("[error]"), receipts["reference"]
    quoted = json.loads(receipts["reference"])
    assert quoted["settings"] == full["settings"] == dict(FIT, lr=STORED_LR)
    assert quoted["reservation_upper_bound"] == full["reservation_upper_bound"] and quoted["affordable"]
    assert cycle.inspect(root) == before and policy.previous == [None]
    assert outcome["search_stop_reason"] == "step_cap" and outcome["n_steps"] == 2


def test_recover_streamed_refit_and_recapture_without_a_second_charge(campaign, stream, monkeypatch):
    root, policy, advice = campaign
    rev = advice["revision"]
    ref = {"advice_id": advice["advice_id"]}
    cli.attach(root, MODEL, "openai-compatible", 6, append_only_limits=True)
    original_spend = cycle.inspect(root)["spent"]
    stream.extend([
        [("advice", "suggest_capture_refit", {"expected_revision": rev})],
        [stage("fit", "refit", ref, rev, paid=True)],
    ])
    append = host._append
    def lose_tool_reply(path, manifest, events, kind, **metadata):
        if kind == "tool" and metadata["tool_call_id"] == "fit":
            raise KeyboardInterrupt("lost settled refit reply")
        return append(path, manifest, events, kind, **metadata)
    with monkeypatch.context() as fault:
        fault.setattr(host, "_append", lose_tool_reply)
        with pytest.raises(KeyboardInterrupt, match="lost settled refit reply"):
            run(root)
    fitted = cycle.inspect(root)
    assert fitted["phase"] == "capture"
    assert fitted["spent"] == original_spend + FIT["updates"] and policy.previous == [None, "fit-1"]
    assert host.status(root / "host")["status"] == "interrupted"
    cli.recover_campaign(root, fitted["revision"])
    recovered = json.loads(tool_results(root)["fit"])
    assert recovered["executed_again"] is False
    assert recovered["recorded_stage"]["settings"] == dict(FIT, lr=STORED_LR)
    assert cycle.inspect(root) == fitted
    next_rev = fitted["revision"]
    stream.extend([
        [stage("replayed-fit", "refit", ref, rev, paid=True),
         stage("capture-preview", "capture", ref, next_rev),
         stage("capture", "capture", ref, next_rev, paid=True)],
        [stage("replayed-capture", "capture", ref, next_rev, paid=True),
         ("stop", "advance_discovery", {"action": "stop", "expected_revision": next_rev+1, "mode": "live",
                                       "settings": {"reason": "marginal_gain", "forecast_gain_per_cost": 0,
                                                    "rationale": "The recapture passed."}})],
        [],
    ])
    final = run(root)
    assert final["status"] == "completed" and final["report_origin"] == "marvin"
    receipts = tool_results(root)
    assert receipts["replayed-fit"].startswith("[error]") and receipts["replayed-capture"].startswith("[error]")
    assert json.loads(receipts["capture-preview"])["settings"] == CAPTURE
    assert json.loads(receipts["capture"])["phase"] == "search"
    history = cycle.evidence(root)["history"]
    paid = [row for row in history if row.get("submitted_advice_id") == advice["advice_id"]]
    assert [(row["action"], row["settings"]) for row in paid] == [("refit", dict(FIT, lr=STORED_LR)), ("capture", CAPTURE)]
    assert [row["marvin_call"]["tool_call_id"] for row in paid] == ["fit", "capture"]
    assert cycle.inspect(root)["spent"] == original_spend + sum(row["charged"] for row in paid)
    assert policy.previous == [None, "fit-1"]


@pytest.mark.parametrize("tools", [cli.marvin_tools(), cli.TOOLS], ids=["current", "legacy"])
def test_advertised_apply_is_valid_for_attached_tool_schema(campaign, tools):
    root, _, advice = campaign
    host.create_session(root / "host", user_prompt="Check the advice", tools=tools, model=MODEL,
                        transport="provider", provider="openai-compatible")
    actions = cli.handlers(root)
    schemas = {tool["name"]: tool["input_schema"] for tool in tools}

    def check_invocation(invocation):
        for name in ("preview_discovery", "advance_discovery"):
            schema = schemas[name]
            assert set(schema["required"]) - {"forecast"} <= invocation.keys()
            assert invocation.keys() <= schema["properties"].keys()
        if "mode" in invocation:
            assert invocation["mode"] == "live"
        return actions["preview_discovery"](**invocation)

    quote = actions["suggest_capture_refit"](expected_revision=advice["revision"])
    assert check_invocation(quote["apply"])["settings"]["lr"] == STORED_LR
    assert actions["inspect_discovery"]()["capture_recovery"]["apply"] == quote["apply"]
    actions["advance_discovery"](**quote["apply"])
    recapture = actions["inspect_discovery"]()["capture_recovery"]["apply"]
    assert check_invocation(recapture)["settings"] == CAPTURE
