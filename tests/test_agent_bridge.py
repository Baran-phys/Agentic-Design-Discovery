"""The command with which a coding agent plays Marvin (hand-over transport)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agenticdd.core import cli
from test_marvin_cube21_release import cube21


def bridge(root, *args):
    p = subprocess.run([sys.executable, "-m", "agenticdd.agent_bridge", str(root), *map(str, args)],
                       capture_output=True, text=True, timeout=300)
    return p.stdout + p.stderr


@pytest.fixture
def campaign(tmp_path, capsys):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(cube21()))
    brief = tmp_path / "brief.md"
    brief.write_text("# Pack 21 equal spheres in the unit cube.\n")
    root = tmp_path / "c"
    cli.create([str(root), "--contract", str(contract), "--brief", str(brief), "--rehearsal", "--development",
                "--model", "a-coding-agent"])
    capsys.readouterr()
    return root


def test_an_agent_reads_the_request_replies_with_tool_calls_and_gets_the_results(campaign, tmp_path):
    root = campaign
    home = Path(str(root.resolve()) + ".agent")
    first = bridge(root, "next")
    assert "system.md" in first and "tools.json" in first and "Pack 21 equal spheres" in first
    assert "You are Marvin" in (home / "system.md").read_text()
    tools = {t["name"] for t in json.loads((home / "tools.json").read_text())}
    assert {"inspect_discovery", "advance_discovery", "read_problem", "ask_mathematician"} <= tools
    assert "HOST MESSAGES" in bridge(root, "next") and "system.md" not in bridge(root, "next")  # nothing new is repeated

    reply = tmp_path / "r001.json"
    reply.write_text(json.dumps({"content": "I read the object format first.",
                                 "tool_calls": [{"name": "read_problem", "arguments": {"section": "object"}},
                                                {"name": "inspect_discovery", "arguments": {}}]}))
    answer = bridge(root, "reply", reply)
    assert "tool [read_problem]" in answer and "centers_ticks" in answer
    assert "tool [inspect_discovery]" in answer and '"phase":"prior"' in answer.replace(" ", "")

    reply.write_text(json.dumps({"content": "The prior stage takes no design from me.",
                                 "tool_calls": [{"name": "advance_discovery",
                                                 "arguments": {"action": "prior", "settings": {}, "expected_revision": 0}}]}))
    assert '"phase":"pilot"' in bridge(root, "reply", reply).replace(" ", "")
    log = [json.loads(line) for line in (home / "transcript.jsonl").read_text().splitlines()]
    assert [e["turn"] for e in log if e["kind"] == "reply"] == [0, 1]
    assert "system.md" in bridge(root, "again")  # the whole request can be shown once more


def test_a_malformed_reply_and_a_refused_reply_are_reported_and_the_exchange_goes_on(campaign, tmp_path):
    root = campaign
    bridge(root, "next")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert "Could not read" in bridge(root, "reply", bad)
    text_only = tmp_path / "text.json"
    text_only.write_text(json.dumps({"content": "Final report: done.", "tool_calls": []}))
    refused = bridge(root, "reply", text_only)  # the campaign has not ended: no report yet
    assert "REFUSED" in refused and "stop reason" in refused
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"content": "", "tool_calls": [{"name": "inspect_discovery", "arguments": {}}]}))
    assert "tool [inspect_discovery]" in bridge(root, "reply", good)


def test_a_question_to_the_mathematician_is_shown_and_answered(campaign, tmp_path):
    root = campaign
    bridge(root, "next")
    ask = tmp_path / "ask.json"
    ask.write_text(json.dumps({"content": "I need a decision.", "tool_calls": [{"name": "ask_mathematician", "arguments": {
        "question": "May I use the cubic lattice as a prior?", "evidence": "none yet", "default_if_no_answer": "no"}}]}))
    shown = bridge(root, "reply", ask)
    if "PAUSED" not in shown:
        shown = bridge(root, "next")
    assert "PAUSED" in shown and "cubic lattice" in shown and "answer" in shown
    delivered = bridge(root, "answer", "Yes, use it.")
    assert "Answer delivered" in delivered and "Yes, use it." in delivered


def test_an_accepted_final_report_is_shown_as_the_end_and_not_as_an_error(tmp_path, monkeypatch, capsys):
    from agenticdd import agent_bridge

    root = tmp_path / "c"
    root.mkdir()

    def host(command, *args):
        if command == "request":
            return {"error": "Traceback ...\nRuntimeError: no model turn available: completed"}
        if command == "status":
            return {"status": "completed", "report_origin": "marvin", "final_message": "FINAL REPORT ...", "n_steps": 35}
        return {"phase": "qualified", "pause": None}

    monkeypatch.setattr(agent_bridge, "_cli", host)
    agent_bridge.show(root)
    shown = capsys.readouterr().out
    assert "accepted your final report" in shown and "HOST ERROR" not in shown and "Traceback" not in shown


def test_summary_gives_the_end_of_a_campaign_in_plain_numbers(tmp_path, monkeypatch, capsys):
    from agenticdd import agent_bridge

    root = tmp_path / "c"
    (root / "figures" / "revision-3").mkdir(parents=True)
    (root / "figures" / "revision-12").mkdir()
    for name in ("capture.png", "boosting.png"):
        (root / "figures" / "revision-12" / name).write_bytes(b"png")

    def host(command, *args):
        if command == "status":
            return {"status": "completed", "final_message": "FINAL REPORT: best 4285526088018.", "n_steps": 35}
        return {"phase": "qualified", "stop_reason": "capture_and_live_minimum", "elapsed_seconds": 1500.0,
                "best_by_stage": {"pilot": {"score": 362224820223}, "acquire": {"score": 4212902453775},
                                  "live": {"score": 4285526088018}},
                "reward_display": {"label": "smallest triangle area", "divide_by": 200000000000000}}

    monkeypatch.setattr(agent_bridge, "_cli", host)
    agent_bridge.summary(root)
    shown = capsys.readouterr().out
    assert "qualified" in shown and "4285526088018" in shown and "0.0214276" in shown
    assert "data stage" in shown and "FlowTTD" in shown and "FINAL REPORT: best 4285526088018." in shown
    assert str(root / "figures" / "revision-12" / "boosting.png") in shown  # the latest figures


def last(output):
    return output.strip().splitlines()[-1]


def test_every_output_of_the_channel_ends_with_the_next_action(campaign, tmp_path):
    """The last line always names what the agent does next, so that it neither idles nor ends its turn."""
    root = campaign
    reply = tmp_path / "r.json"
    reply.write_text(json.dumps({"content": "", "tool_calls": [{"name": "inspect_discovery", "arguments": {}}]}))
    assert last(bridge(root, "reply", reply)).startswith("NEXT: next")  # nothing was requested yet

    first = bridge(root, "next")
    # The line names the channel command exactly as it was started here, so that it can be run as printed.
    assert last(first).startswith("NEXT: reply") and f"{sys.executable} -m agenticdd.agent_bridge {root} reply" in last(first)
    assert last(bridge(root, "reply", reply)).startswith("NEXT: reply")  # the tool result is shown; Marvin replies again

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert last(bridge(root, "reply", bad)).startswith("NEXT: reply")
    text_only = tmp_path / "text.json"
    text_only.write_text(json.dumps({"content": "Final report: done.", "tool_calls": []}))
    refused = bridge(root, "reply", text_only)
    assert "REFUSED" in refused and last(refused).startswith("NEXT: reply")

    ask = tmp_path / "ask.json"
    ask.write_text(json.dumps({"content": "I need a decision.", "tool_calls": [{"name": "ask_mathematician", "arguments": {
        "question": "May I use the cubic lattice as a prior?", "evidence": "none yet", "default_if_no_answer": "no"}}]}))
    shown = bridge(root, "reply", ask)
    if "PAUSED" not in shown:
        shown = bridge(root, "next")
    assert last(shown).startswith("NEXT: answer") and "ask your user" in last(shown)
    assert last(bridge(root, "answer", "Yes, use it.")).startswith("NEXT: reply")
    assert last(bridge(root, "summary")).startswith("NEXT: next")  # the campaign has not ended


def test_the_next_action_while_the_host_works_and_at_the_end(tmp_path, monkeypatch, capsys):
    import os

    from agenticdd import agent_bridge

    root = tmp_path / "c"
    root.mkdir()
    home = agent_bridge._home(root)
    agent_bridge._save(home, {**agent_bridge._state(home), "pending": os.getpid()})  # a call that is still running
    agent_bridge.wait(root, seconds=0)
    assert last(capsys.readouterr().out) == f"NEXT: wait   (run: {agent_bridge._me()} {root} wait)"

    agent_bridge._save(home, {**agent_bridge._state(home), "pending": None})
    ended = {"status": "completed", "final_message": "FINAL REPORT", "n_steps": 3}

    def host(command, *args):
        if command == "request":
            return {"error": "RuntimeError: no model turn available: completed"}
        if command == "status":
            return ended
        return {"phase": "qualified", "stop_reason": "capture_and_live_minimum", "pause": None, "best_by_stage": {}}

    monkeypatch.setattr(agent_bridge, "_cli", host)
    agent_bridge.show(root)
    assert last(capsys.readouterr().out) == f"NEXT: summary   (run: {agent_bridge._me()} {root} summary)"
    agent_bridge.summary(root)
    assert last(capsys.readouterr().out).startswith("NEXT: report")

    ended = {"status": "failed", "search_stop_reason": "hard_wall_deadline"}
    agent_bridge.show(root)
    assert last(capsys.readouterr().out).startswith("NEXT: summary")

    monkeypatch.setattr(agent_bridge, "_cli", lambda command, *args: {"error": "the ledger is locked"} if command == "request" else {})
    agent_bridge.show(root)
    assert last(capsys.readouterr().out).startswith("NEXT: stop")


def test_the_channel_names_itself_by_the_full_path_of_the_installed_command(monkeypatch, tmp_path):
    """Each shell call of an agent starts fresh; a bare command name works only if the environment is on the PATH."""
    from agenticdd import agent_bridge

    command = tmp_path / "bin" / "agenticdd-marvin"
    command.parent.mkdir()
    command.write_text("#!/bin/sh\n")
    monkeypatch.setattr(sys, "argv", [str(command), "ROOT", "next"])
    assert agent_bridge._me() == str(command)
    monkeypatch.setattr(sys, "argv", ["/somewhere/agenticdd/agent_bridge.py", "ROOT", "next"])
    assert agent_bridge._me() == f"{sys.executable} -m agenticdd.agent_bridge"

@pytest.mark.parametrize("has_receipt", [False, True])
def test_summary_uses_only_validated_receipt(tmp_path, monkeypatch, capsys, has_receipt):
    from agenticdd import agent_bridge
    for revision in (2, 99):
        folder = tmp_path / "figures" / f"revision-{revision}"
        folder.mkdir(parents=True)
        (folder / "boosting.png").write_bytes(b"synthetic")
    def reply(op, root):
        if op == "status":
            return {"status": "completed", "final_message": "unsafe old report"}
        return dict(protocol=6, phase="target_reached", revision=2, report_warning="evidence withheld",
                    report_figures=dict(directory="figures/revision-2", revision=2) if has_receipt else None)
    monkeypatch.setattr(agent_bridge, "_cli", reply)
    agent_bridge.summary(tmp_path)
    output = capsys.readouterr().out
    assert "revision-99" not in output and "unsafe old report" not in output
    assert ("revision-2" in output) == has_receipt
    assert "evidence withheld" in output
