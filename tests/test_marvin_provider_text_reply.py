"""A model that answers in plain text must not end a campaign that the host itself runs."""
import json

import pytest

from agenticdd.core import cli, runtime
from agenticdd.llm import host
from agenticdd.llm.provider import ChatResponse, ToolCall
from test_marvin_cube21_release import cube21


class Enough(Exception):
    pass


def test_a_text_reply_without_a_tool_call_is_answered_and_the_run_goes_on(tmp_path, monkeypatch, capsys):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(cube21()))
    root = tmp_path / "c"
    cli.create([str(root), "--contract", str(contract), "--rehearsal", "--development",
                "--model", "chatty-local-model", "--provider", "openai-compatible"])
    capsys.readouterr()

    from agenticdd.llm.provider import get_client

    client = get_client("openai-compatible", "chatty-local-model", base_url="http://localhost:1/v1", api_key="none")
    seen = []

    def chat(messages, tools=None, system=None, **kwargs):
        seen.append(messages)
        if len(seen) == 1:  # small models often start with prose
            return ChatResponse("Let me think about this packing problem first.", [], "stop", {"output_tokens": 9})
        if len(seen) == 2:
            return ChatResponse("", [ToolCall("call_1", "inspect_discovery", {})], "tool_calls", {"output_tokens": 5})
        raise Enough

    client.chat = chat
    client.seen = seen
    monkeypatch.setattr(cli, "get_client", lambda *args, **kwargs: client)
    with pytest.raises(Enough):
        cli.session(root, "run", base_url="http://localhost:1/v1")
    assert len(client.seen) == 3  # the run went on after the text reply
    second = repr(client.seen[1])
    assert "tool call" in second and "has not ended" in second  # the host said what it expects
    third = repr(client.seen[2])
    assert "inspect_discovery" in third
    assert runtime.inspect(root)["phase"] == "prior"  # nothing was spent or ended
