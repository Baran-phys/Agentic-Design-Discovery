"""Marvin must see the whole cube21 opening packet inside the serving window."""

from functools import partial
import json
from pathlib import Path

import pytest

from agenticdd.core import cli
from agenticdd.llm import host, provider_context
from test_marvin_cube21_release import cube21


@pytest.mark.parametrize(
    "measured",
    [26624, 26625, None],
    ids=["exact-fit", "over-limit", "no-native-counter"],
)
def test_opening_reaches_provider_only_with_evidence_of_room(
    tmp_path, monkeypatch, capsys, measured
):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from agenticdd.llm.vendored.llm import openai_client

    root = tmp_path / "cube21"
    brief = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "marvin-drafts"
        / "contract-cube21.md"
    )
    contract = cube21()
    contract["budget"].update(wall_seconds=2300, cpu_count=16, gpu_count=1)
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps(contract))
    cli.create(
        [
            str(root),
            "--development",
            "--rehearsal",
            "--seed",
            "163",
            "--device",
            "cuda",
            "--model",
            "DeepSeek-V4.1-Flash-1017",
            "--provider",
            "openai-compatible",
            "--brief",
            str(brief),
            "--contract",
            str(contract_path),
        ]
    )
    capsys.readouterr()
    logical = host.request_turn(root / "host")
    raw_messages = [
        {"role": "system", "content": logical["system"]},
        *logical["messages"],
    ]
    wire_tools = [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item["description"],
                "parameters": item["input_schema"],
            },
        }
        for item in logical["tools"]
    ]
    assert len(wire_tools) == 16
    assert brief.read_text() in "\n".join(row["content"] for row in raw_messages)
    _, original = provider_context.project(logical, None, {})
    assert original["estimated_input_tokens"] > 32768 - 6144
    calls = []

    def serve(request):
        body = json.loads(request.content)
        path = request.url.path
        calls.append((path, body))
        if path == "/local/v1/chat/completions/input_tokens":
            if measured is None:
                return httpx.Response(404, json={"error": "Unsupported"})
            return httpx.Response(
                200, json={"object": "response.input_tokens", "input_tokens": measured}
            )
        assert path == "/local/v1/chat/completions"
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "offline recording complete",
                    "code": "invalid_schema",
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as transport:
        monkeypatch.setattr(
            openai_client,
            "OpenAI",
            partial(openai.OpenAI, http_client=transport, max_retries=0),
        )
        expected_error = (
            openai.BadRequestError
            if measured == 26624
            else provider_context.ContextLimitError
        )
        with pytest.raises(expected_error):
            cli.session(
                root,
                "run",
                base_url="http://127.0.0.1:8080/local/v1",
                context_window=32768,
                completion_reserve=6144,
            )
    assert calls and calls[0][0] == "/local/v1/chat/completions/input_tokens"
    chats = [body for path, body in calls if path.endswith("chat/completions")]
    if measured == 26624:
        assert len(chats) == 1
        assert calls[0][1] == chats[0]
        assert calls[0][1]["messages"] == chats[0]["messages"] == raw_messages
        assert calls[0][1]["tools"] == chats[0]["tools"] == wire_tools
        trace = [
            json.loads(row)
            for row in (root / "host" / "trace.jsonl").read_text().splitlines()
        ]
        dispatched = [r for r in trace if r["kind"] == "research_dispatched"]
        assert (
            len(dispatched) == 1
            and dispatched[0]["request_id"] == logical["request_id"]
        )
        assert dispatched[0]["context_view"]["estimated_input_tokens"] == measured
    else:
        assert not chats
    assert host.status(root / "host")["n_steps"] == 0


def test_unknown_window_then_native_counter_cannot_retry_a_larger_opening(tmp_path):
    """The failed opening had no optional history. Appending a summary makes it larger."""
    from test_provider_context import Rejection, TOOLS

    path = tmp_path / "host"
    host.create_session(
        path,
        user_prompt="the immutable goal " * 1500,
        tools=TOOLS,
        model="fixture",
        transport="test_fixture",
    )
    sizes = []

    class Client:
        model = "fixture"

        def count_input_tokens(self, messages, tools, system):
            return 500 + sum(len(m.content) for m in messages) // 4

        def chat(self, messages, tools, system):
            sizes.append(self.count_input_tokens(messages, tools, system))
            raise Rejection({"error": {"code": "context_length_exceeded"}})

    with pytest.raises(provider_context.ContextLimitError):
        host.run_provider(
            path, Client(), {}, context_summary=lambda: {"status": "fresh"}
        )
    assert len(sizes) == 1, f"Native input counts of attempted requests: {sizes}"
