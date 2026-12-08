"""An open-ended rehearsal: after the minimum of FlowTTD the campaign stays open until Marvin reports or the clock ends."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agenticdd.core import cli, runtime
from agenticdd.marvin import lifecycle
from test_marvin_cube21_release import cube21


def bridge(root, *args):
    p = subprocess.run([sys.executable, "-m", "agenticdd.agent_bridge", str(root), *map(str, args)],
                       capture_output=True, text=True, timeout=300)
    return p.stdout + p.stderr


def test_only_a_rehearsal_can_be_open_ended_and_the_rule_is_one_function():
    assert lifecycle.ends_at_minimum({"mode": "rehearsal"}) and lifecycle.ends_at_minimum({"mode": "qualification"})
    assert not lifecycle.ends_at_minimum({"mode": "rehearsal", "open_ended": True})
    assert not lifecycle.ends_at_minimum({"mode": "discovery"})


def test_open_ended_is_refused_outside_a_rehearsal(tmp_path, capsys):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(cube21()))
    with pytest.raises((SystemExit, ValueError)):
        cli.create([str(tmp_path / "c"), "--contract", str(contract), "--development", "--tutorial", "--no-llm", "--open-ended"])


def test_after_the_minimum_the_campaign_stays_open_until_marvin_reports(tmp_path, capsys):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(cube21()))
    brief = tmp_path / "brief.md"
    brief.write_text("# Pack 21 equal spheres in the unit cube.\n")
    root = tmp_path / "c"
    cli.create([str(root), "--contract", str(contract), "--brief", str(brief), "--rehearsal", "--development",
                "--model", "a-coding-agent", "--open-ended"])
    capsys.readouterr()
    start = runtime.inspect(root)
    assert start["open_ended"] and start["mode"] == "rehearsal"
    floor = None

    def past_the_minimum(state):
        nonlocal floor
        floor = state["floors"]["flowttd.live_iterations_min"]["bound"] if floor is None else floor
        return state["live_iterations"] >= floor

    # The host's own no-model driver takes the campaign to the FlowTTD minimum.
    at_minimum = cli._deterministic(root, until=past_the_minimum)
    assert at_minimum["live_iterations"] >= floor
    assert at_minimum["phase"] == "live" and at_minimum["stop_reason"] is None  # not closed, as it would be otherwise
    assert {"live", "acquire", "recipe"} <= set(at_minimum["actions"])  # more FlowTTD, back to the data, new settings

    # One more block runs, with the usual block length and not the single iteration that was left to the minimum.
    block = runtime.preview(root, "live", {}, at_minimum["revision"])["settings"]["iterations"]
    assert block > 1
    more = cli._deterministic(root, until=lambda state: state["live_iterations"] > at_minimum["live_iterations"])
    assert more["live_iterations"] == at_minimum["live_iterations"] + block and more["phase"] == "live"

    # Marvin ends the campaign with its report; any other reply without a tool call changes nothing.
    assert "HOST MESSAGES" in bridge(root, "next")
    chatter = tmp_path / "chatter.json"
    chatter.write_text(json.dumps({"content": "I think the radius could be larger.", "tool_calls": []}))
    refused = bridge(root, "reply", chatter)
    assert "REFUSED" in refused and "FINAL REPORT" in refused
    assert runtime.inspect(root)["phase"] == "live"
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"content": "FINAL REPORT\nI stop here: the last two blocks added nothing.", "tool_calls": []}))
    opened = bridge(root, "reply", report)  # the search ends; the host opens the report stage, as after any other end
    end = runtime.inspect(root)
    assert end["phase"] == "qualified" and end["stop_reason"] == "marvin_report", opened
    assert end["live_iterations"] == more["live_iterations"] and end["actions"] == []
    assert "Report figures" in opened and "NEXT: reply" in opened
    report.write_text(json.dumps({"content": "FINAL REPORT\nThe best verified value is ...", "tool_calls": []}))
    accepted = bridge(root, "reply", report)
    assert "accepted your final report" in accepted, accepted
