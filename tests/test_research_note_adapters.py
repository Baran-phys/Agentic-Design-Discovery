"""Auxiliary note generation uses each bound adapter with a per-call output limit."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agenticdd.llm import provider
from test_provider_context_integration import MODEL, URL, endpoint


SOURCE = [provider.Message(role="user", content="Earlier observations")]
SYSTEM = "Write a qualitative research note."


@pytest.mark.parametrize(("name", "extra", "limits"), [
    ("openai", {}, {"max_completion_tokens": 64}),
    ("openai-compatible", {}, {"max_tokens": 64}),
    ("ollama", {}, {"max_tokens": 64}),
    ("openai-compatible", {"max_tokens": 29}, {"max_tokens": 29}),
    ("openai-compatible", {"max_completion_tokens": 12}, {"max_completion_tokens": 12}),
    ("openai", {"max_tokens": 29, "max_completion_tokens": 36}, {"max_completion_tokens": 29}),
])
def test_note_limit_and_private_options_reach_openai_wire(endpoint, name, extra, limits):
    seen = []

    def respond(body):
        seen.append(body)
        return "A note"

    # Private serving options can include chat-template, sampler and tool defaults.
    options = dict(extra, seed=7, chat_template_kwargs={"enable_thinking": False},
                   tool_choice="auto")
    with endpoint(respond):
        client = provider.get_client(name, MODEL, base_url=URL, api_key="fixture", extra_body=options)
        note = provider.write_research_note(client, name, SOURCE, SYSTEM, 64)
        client.chat(SOURCE, [], SYSTEM)
    assert note == provider.ChatResponse("A note", [], "stop")
    auxiliary, ordinary = seen
    assert auxiliary["model"] == ordinary["model"] == MODEL
    assert auxiliary["messages"] == ordinary["messages"]
    assert auxiliary["tools"] == []
    assert {k: v for k, v in auxiliary.items() if k in {"max_tokens", "max_completion_tokens"}} == limits
    assert {k: v for k, v in ordinary.items() if k in {"max_tokens", "max_completion_tokens"}} == extra
    if name != "ollama":
        assert auxiliary["chat_template_kwargs"] == {"enable_thinking": False}
        assert auxiliary["seed"] == 7
        assert "tool_choice" not in auxiliary
        assert ordinary["tool_choice"] == "auto"


@pytest.mark.parametrize(("requested", "effective"), [(64, 64), (8192, 4096)])
def test_anthropic_note_keeps_client_and_ordinary_cap(monkeypatch, requested, effective):
    pytest.importorskip("anthropic")
    client = provider.get_client("anthropic", MODEL, api_key="fixture")
    seen = []

    @contextmanager
    def stream(*, model, max_tokens, system, messages, tools):
        seen.append((model, max_tokens, system, messages, tools))
        message = SimpleNamespace(content=[SimpleNamespace(type="text", text="A note")],
                                  stop_reason="end_turn", usage=SimpleNamespace(input_tokens=6, output_tokens=2))
        yield SimpleNamespace(get_final_message=lambda: message)

    monkeypatch.setattr(client._client.messages, "stream", stream)
    result = provider.write_research_note(client, "anthropic", SOURCE, SYSTEM, requested)
    client.chat(SOURCE, [], SYSTEM)
    assert result.content == "A note" and result.tool_calls == [] and result.usage["output_tokens"] == 2
    assert seen == [(MODEL, bound, SYSTEM, [{"role": "user", "content": SOURCE[0].content}], [])
                    for bound in (effective, 4096)]


def test_default_tools_and_multiple_choices_cannot_override_note_request(endpoint):
    seen = []

    def respond(body):
        seen.append(body)
        return "A note"

    tool = {"type": "function", "function": {"name": "simulate", "parameters": {"type": "object"}}}
    response_format = {"type": "json_schema", "json_schema": {"name": "ordinary", "strict": True,
                       "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                                  "required": ["answer"], "additionalProperties": False}}}
    options = dict(tools=[tool], n=4, best_of=4, n_predict=24, tool_choice="required",
                   response_format=response_format, stop=["}"])
    with endpoint(respond):
        client = provider.get_client("openai-compatible", MODEL, base_url=URL, extra_body=options)
        provider.write_research_note(client, "openai-compatible", SOURCE, SYSTEM, 64)
        client.chat(SOURCE, [], SYSTEM)
    auxiliary, ordinary = seen
    assert auxiliary["tools"] == [] and auxiliary.get("n", 1) == 1
    assert auxiliary["max_tokens"] == 24 and "n_predict" not in auxiliary
    assert not {"response_format", "best_of", "stop"}.intersection(auxiliary)
    assert ordinary["response_format"] == response_format and ordinary["best_of"] == 4 and ordinary["stop"] == ["}"]
    assert ordinary["n_predict"] == 24 and ordinary["tools"] == [tool] and ordinary["n"] == 4


def test_zero_configured_completion_cap_prevents_note_dispatch(endpoint):
    with endpoint(lambda body: pytest.fail("A zero completion allowance reached the provider")):
        client = provider.get_client("openai-compatible", MODEL, base_url=URL, extra_body={"max_tokens": 0})
        with pytest.raises(ValueError, match="configured completion limit"):
            provider.write_research_note(client, "openai-compatible", SOURCE, SYSTEM, 64)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_note_limit_fails_before_dispatch(limit):
    with pytest.raises(ValueError, match="positive integer"):
        provider.write_research_note(None, "openai", SOURCE, SYSTEM, limit)
