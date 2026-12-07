"""Public recover command reconciles Marvin transcript with the move ledger."""
import json

import pytest

from agenticdd import move_cli, move_study
from agenticdd.contract import digest
from agenticdd.llm import host


@pytest.mark.parametrize("interrupt_after_reservation", [True, False])
def test_move_recovery_resumes_only_the_started_reserved_request(
    tmp_path, monkeypatch, capsys, interrupt_after_reservation
):
    snapshot = {"checkpoint": "1", "parents": []}
    cfg = {
        "budget": 100, "pairs": 1, "allowance": 50, "evidence": None, "recipe": {},
        "snapshot": snapshot, "snapshot_hash": digest(snapshot), "contract": {}, "contract_hash": digest({}),
        "package_hash": "package",
    }
    move_study.create_database(tmp_path, cfg, "test-checkpoint", {"a.py": "# public"})
    path = tmp_path / "host"
    move_cli.session(tmp_path, "external", None, 6, False)
    proposal = {"hypothesis": "h", "prediction": "p", "evidence": ["a.py"], "program": {"edits": []}}
    streams = []

    def interrupted(root, config, body, stream):
        streams.append(stream)
        if len(streams) == 1:
            raise KeyboardInterrupt
        return {"control": {"charged": 40}, "proposal": {"charged": 40}, "charged": 80,
                "complete": True, "paired_gain_difference": 0}

    def before_reservation(**arguments):
        raise KeyboardInterrupt

    monkeypatch.setattr(move_study, "_quote", lambda *args: {})
    monkeypatch.setattr(move_study, "_execute", interrupted)
    handlers = move_cli.handlers(tmp_path)
    if not interrupt_after_reservation:
        handlers["run_move_trial"] = before_reservation
    request = host.request_turn(path)
    calls = [
        {"id": key, "name": "run_move_trial", "arguments": {"proposal": proposal, "request_id": key}}
        for key in ("first", "never-started")
    ]
    with pytest.raises(KeyboardInterrupt):
        host.submit_turn(path, request_id=request["request_id"],
                         response={"content": "", "tool_calls": calls}, handlers=handlers)
    assert host.status(path)["status"] == "interrupted"
    assert move_study.inspect(tmp_path)["reserved"] == (100 if interrupt_after_reservation else 0)

    move_cli.main(["recover", str(tmp_path)])
    recovery = json.loads(capsys.readouterr().out)
    assert recovery["recovered"]
    assert host.status(path)["status"] == "awaiting_model"
    observed = [m for m in host.request_turn(path)["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in observed] == ["first", "never-started"]
    assert json.loads(observed[1]["content"])["executed"] is False
    state = move_study.inspect(tmp_path)
    assert state["reserved"] == 0
    if interrupt_after_reservation:
        assert len(streams) == 2 and streams[0] == streams[1]
        assert state["charged"] == 80
        assert [x["request_id"] for x in state["trials"]] == ["first"]
        assert move_study.receipt(tmp_path, "first")["result"]["charged"] == 80
    else:
        assert streams == [] and state["charged"] == 0 and not state["trials"]
    move_cli.main(["recover", str(tmp_path)])
    assert move_study.inspect(tmp_path) == state
