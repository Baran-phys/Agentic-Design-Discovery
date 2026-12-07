"""Both Marvin CLI routes must bound requests using the actual serving limits."""
import json

import pytest

from agenticdd import cli, cycle
from agenticdd.llm import host
from agenticdd import __main__ as v2
from test_capture_recovery_advice_stream import campaign


@pytest.mark.parametrize("discovery_subcommand", [False, True])
def test_contract_run_preserves_exact_current_advice_and_budget(campaign, monkeypatch, capsys, discovery_subcommand):
    root, _, advice = campaign
    cli.attach(root, "fixture", "openai-compatible", max_steps=10)
    before = cycle.inspect(root)
    monkeypatch.setattr(cli, "get_client", lambda *args, **kwargs: object())

    def run(session, client, actions, *, context_summary, context_window, completion_reserve, **kwargs):
        assert (context_window, completion_reserve) == (32768, 6144)
        summary = context_summary()
        for key in ("revision", "remaining", "spent", "capture", "baseline", "comparison", "available_actions"):
            assert summary[key] == before[key]
        assert summary["capture_recovery"]["apply"]["settings"] == {"advice_id": advice["advice_id"]}
        assert summary["arms"]["nft"]["checkpoint"] == before["arms"]["nft"]["checkpoint"]
        report = summary["report_certificate"]
        certificate = cycle.state(root)["certificates"][report["certificate_index"]]
        assert report["ledger"] == "campaign"
        assert {k: report[k] for k in ("score", "stage", "arm", "object", "witness")} == {
            k: certificate[k] for k in ("score", "stage", "arm", "object", "witness")}
        assert report["score"] == before["utility"]
        assert "utility_trajectory" not in summary
        return {"tested": True}

    monkeypatch.setattr(host, "run_provider", run)
    args = ["run", str(root), "--context-window", "32768", "--completion-reserve", "6144"]
    v2.main((["discovery"] if discovery_subcommand else []) + args)
    assert json.loads(capsys.readouterr().out)["tested"]
    assert cycle.inspect(root) == before




def test_paired_move_run_keeps_separate_allowance_and_pending_request(tmp_path, monkeypatch, capsys):
    from contextlib import closing
    from agenticdd import move_study
    from agenticdd.contract import digest

    snapshot = {"checkpoint": "1", "parents": []}
    config = dict(budget=200, pairs=2, allowance=50, evidence=None, recipe={}, snapshot=snapshot,
                  snapshot_hash=digest(snapshot), contract={}, contract_hash=digest({}), package_hash="wheel")
    move_study.create_database(tmp_path, config, "checkpoint", {})
    cli.attach(tmp_path, "fixture", "openai-compatible", max_steps=10)
    with closing(move_study._db(tmp_path)) as db, db:
        db.execute("INSERT INTO trials (id,proposal,stream) VALUES (?,?,?)", ("pair-1", b"{}", "s1"))
    before = move_study.inspect(tmp_path)
    monkeypatch.setattr(cli, "get_client", lambda *a, **kw: object())

    def run(session, client, actions, *, context_summary, **kwargs):
        state = context_summary()
        assert state["remaining"] == before["remaining"] == 100
        assert state["reserved"] == 100 and state["pending"]["request_id"] == "pair-1"
        assert state["snapshot_hash"] == before["snapshot_hash"]
        assert state["trial_count"] == 1 and "trials" not in state
        return {"tested": True}

    monkeypatch.setattr(host, "run_provider", run)
    v2.main(["run", str(tmp_path), "--context-window", "8192"])
    assert json.loads(capsys.readouterr().out)["tested"]
    assert move_study.inspect(tmp_path) == before
