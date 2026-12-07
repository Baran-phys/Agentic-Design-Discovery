"""Request identity, model roles and enforcement for append-only host limit notices."""

import json
from functools import partial

import pytest
from agenticdd.llm import host, provider
from agenticdd.__main__ import main

TOOLS = [dict(name="inspect", description="fixture", input_schema={"type": "object"})]


def test_legacy_request_digest_is_unchanged():
    manifest = dict(
        schema=host.SCHEMA,
        session_id="legacy",
        created=1.0,
        model="fixture",
        transport="provider",
        provider="openai-compatible",
        tools=TOOLS,
        budget=None,
        max_steps=2,
        lifecycle="bounded_report_v1",
        system="Base system.",
        user_prompt="start",
    )
    events = [
        dict(
            kind="user",
            index=0,
            ts=1.0,
            previous=host._digest(manifest),
            content="start",
            sha256="a" * 64,
        )
    ]
    assert (
        host._request(manifest, events)["request_id"]
        == "a9659b52a9ee7bc1f3cef5caa6425492e26121d0cd99d37e8af9090ee64d9323"
    )


def test_openai_compatible_sdk_sends_successive_host_notices_and_tool_free_report(
    tmp_path, monkeypatch
):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from agenticdd.llm.vendored.llm import openai_client

    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        number = len(bodies)
        delta = (
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call-{number}",
                        "type": "function",
                        "function": {"name": "inspect", "arguments": "{}"},
                    }
                ]
            }
            if number < 3
            else {"content": "done"}
        )
        packet = dict(
            id="stream",
            model="fixture",
            object="chat.completion.chunk",
            created=0,
            choices=[
                dict(
                    index=0,
                    delta=delta,
                    finish_reason="tool_calls" if number < 3 else "stop",
                )
            ],
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="data: " + json.dumps(packet) + "\n\ndata: [DONE]\n\n",
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(
            openai_client, "OpenAI", partial(openai.OpenAI, http_client=http)
        )
        client = provider.get_client(
            "openai-compatible", "fixture", base_url="http://fixture.invalid/v1"
        )
        path = tmp_path / "host"
        host.create_session(
            path,
            user_prompt="start",
            tools=TOOLS,
            model="fixture",
            transport="provider",
            provider="openai-compatible",
            system_prompt="Base system.",
            max_steps=2,
            append_only_limits=True,
        )
        initial = host.request_turn(path)
        assert host.request_turn(path) == initial
        executed = []
        result = host.run_provider(
            path, client, {"inspect": lambda: executed.append(True) or {"seen": True}}
        )
    assert (
        result["status"] == "completed"
        and result["n_steps"] == 2
        and result["report_turns_used"] == 1
        and len(executed) == 2
    )
    assert (
        len(bodies) == 3
        and bodies[0]["tools"] == bodies[1]["tools"]
        and bodies[2]["tools"] == []
    )
    requests = [
        json.loads(e)
        for e in (path / "trace.jsonl").read_text().splitlines()
        if json.loads(e)["kind"] == "requested"
    ]
    previous = []
    for i, body in enumerate(bodies):
        messages = body["messages"]
        assert messages[0] == {"role": "system", "content": "Base system."}
        assert messages[: len(previous)] == previous
        previous = messages
        notices = [m["content"] for m in messages[1:] if m["role"] == "system"]
        assert len(notices) == i + 1 and messages[-1]["role"] == "system"
        assert [
            json.loads(s.splitlines()[0].split("Current campaign limits: ", 1)[1])
            for s in notices
        ] == [r["limits"] for r in requests[: i + 1]]
    assert "text only" in bodies[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("provider_name", [None, "anthropic", "ollama", "openai"])
def test_contracted_create_rejects_unsupported_provider_before_any_campaign_work(
    tmp_path, provider_name, capsys
):
    root = tmp_path / "uncreated"
    args = [
        "create",
        str(root),
        "--contract",
        str(tmp_path / "unread-contract"),
        "--model",
        "fixture",
        "--append-only-limits",
    ]
    if provider_name is not None:
        args.extend(["--provider", provider_name])
    with pytest.raises(SystemExit):
        main(args)
    assert (
        "requires --provider openai-compatible" in capsys.readouterr().err
        and not root.exists()
    )


def test_contracted_create_preserves_opt_in_and_live_frontend(tmp_path, capsys):
    main(
        [
            "discovery",
            "example",
            "sign-determinant",
            str(tmp_path / "inputs"),
            "--train",
            "2",
            "--reference",
            "2",
        ]
    )
    files = json.loads(capsys.readouterr().out)
    root = tmp_path / "new"
    main(
        [
            "create",
            str(root),
            "--contract",
            files["contract"],
            "--data",
            files["data"],
            "--development",
            "--model",
            "fixture",
            "--provider",
            "openai-compatible",
            "--append-only-limits",
        ]
    )
    req = host.request_turn(root / "host")
    assert (
        req["messages"][-1]["role"] == "system"
        and req["system"] != req["messages"][-1]["content"]
    )


def test_issued_notice_replays_exact_budget_and_undelivered_notice_does_not_enter_history(
    tmp_path,
):
    path = tmp_path / "host"
    host.create_session(
        path,
        user_prompt="start",
        tools=TOOLS,
        model="fixture",
        transport="provider",
        provider="openai-compatible",
        append_only_limits=True,
    )

    def limits(seconds):
        return dict(
            remaining_active_seconds=seconds, tool_calls_remaining=2, exhausted=False
        )

    issued = host.request_turn(path, lambda: limits(60))
    assert host.request_turn(path, lambda: limits(20)) == issued
    host.steer(path, "Count the observed cases.")
    after = host.request_turn(path, lambda: limits(15))
    notices = [m for m in after["messages"] if m["role"] == "system"]
    assert [
        json.loads(m["content"].split("Current campaign limits: ")[1]) for m in notices
    ] == [after["limits"]]
    assert (
        after["limits"]["remaining_active_seconds"] == 15
        and after["request_id"] != issued["request_id"]
    )


def test_host_rejects_append_only_limits_without_compatible_transport(tmp_path):
    for transport, name in [
        ("test_fixture", "openai-compatible"),
        ("external_host", None),
        ("provider", "anthropic"),
    ]:
        root = tmp_path / transport
        with pytest.raises(ValueError, match="openai-compatible"):
            host.create_session(
                root,
                user_prompt="start",
                tools=TOOLS,
                model="fixture",
                transport=transport,
                provider=name,
                append_only_limits=True,
            )
        assert not root.exists()


@pytest.mark.parametrize(
    "options,diagnostic",
    [
        (["--model", "fixture", "--max-steps", "0"], "--max-steps"),
        (["--model", "fixture", "--unknown-create-option"], "unrecognized arguments"),
        (["--no-llm", "--provider", "openai-compatible"], "no-LLM"),
    ],
)
def test_contracted_create_parses_arguments_before_opening_a_malformed_brief(
    tmp_path, capsys, options, diagnostic
):
    contract = tmp_path / "contract.json"
    contract.write_text("invalid json")
    root = tmp_path / "uncreated"
    with pytest.raises(SystemExit):
        main(["create", str(root), "--contract=" + str(contract), *options])
    assert diagnostic in capsys.readouterr().err
    assert not root.exists()


def test_core_options_on_a_legacy_brief_are_rejected_before_creation(tmp_path, capsys):
    path = tmp_path / "legacy.json"
    path.write_text('{"discovery_protocol": 3}')
    root = tmp_path / "uncreated"
    with pytest.raises(SystemExit):
        main(
            [
                "create",
                str(root),
                "--contract",
                str(path),
                "--model",
                "fixture",
                "--seed",
                "0",
            ]
        )
    assert "--seed" in capsys.readouterr().err
    assert not root.exists()


def test_core_dispatch_uses_the_same_parsed_contract_and_marvin_options(
    tmp_path, monkeypatch
):
    from agenticdd import cli as discovery_cli
    from agenticdd.core import cli as v4_cli

    contract = {"discovery_protocol": 4}
    chosen = tmp_path / "chosen.json"
    reads = []

    def read_once(path):
        reads.append(path)
        return contract

    monkeypatch.setattr(discovery_cli, "_read", read_once)
    monkeypatch.setattr(
        v4_cli,
        "create_campaign",
        lambda args, brief, parser: (args.no_llm, args.seed, brief),
    )
    result = main(
        [
            "create",
            str(tmp_path / "uncreated"),
            "--contract",
            str(tmp_path / "superseded.json"),
            "--contract=" + str(chosen),
            "--no-llm",
            "--seed",
            "0",
        ]
    )
    assert reads == [chosen]
    assert result == (True, 0, contract)
