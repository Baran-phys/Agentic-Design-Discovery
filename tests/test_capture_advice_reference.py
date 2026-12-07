"""Pay the host's exact supervised recovery quote through immutable tool schemas."""
import json

import pytest

from agenticdd import cli, cycle, fit_adviser
from agenticdd.llm import host
from test_capture_recovery_protocol import fail_first_capture
from test_discovery_cycle import CAPTURE, FIT, IntegerProblem


def quoted(root, monkeypatch):
    advance, policy, failed = fail_first_capture(root)
    exact = dict(FIT, lr=0.0017298112562031153)
    monkeypatch.setattr(fit_adviser, "suggest", lambda state, max_updates: exact)
    monkeypatch.setattr(cli, "_runtime", lambda root: (IntegerProblem(), policy))
    quote = cycle.suggest_refit(root, failed["revision"])
    return advance, policy, failed, quote


def test_preview_and_pay_by_id_bind_exact_settings_and_current_revision(tmp_path, monkeypatch):
    advance, policy, failed, quote = quoted(tmp_path, monkeypatch)
    ref = {"advice_id": quote["advice_id"]}
    revision = failed["revision"]
    task = IntegerProblem()

    def preview(action, settings, rev=revision, mode="live"):
        return cycle.preview(tmp_path, action, settings, expected_revision=rev, mode=mode, policy=policy, task=task)

    for invalid in [dict(quote["settings"], lr=0.0017298112562031), dict(ref, lr=quote["settings"]["lr"]),
                    {"advice_id": "unrecognized"}]:
        with pytest.raises(ValueError):
            preview("refit", invalid)
        with pytest.raises(ValueError):
            advance("refit", invalid, expected_revision=revision)
    with pytest.raises(ValueError):
        preview("capture", ref)
    with pytest.raises(ValueError):
        preview("refit", ref, mode="snapshot")
    with pytest.raises(ValueError):
        preview("refit", ref, rev=revision-1)
    assert cycle.inspect(tmp_path)["spent"] == failed["spent"]

    bound = preview("refit", ref)
    assert bound["settings"] == quote["settings"] and bound["submitted_advice_id"] == ref["advice_id"]
    assert bound["reservation_upper_bound"] == preview("refit", quote["settings"])["reservation_upper_bound"]
    assert quote["apply"]["settings"] == ref and quote["apply"]["expected_revision"] == revision
    fitted = advance("refit", ref, expected_revision=revision)
    assert fitted["spent"] - failed["spent"] == quote["settings"]["updates"]
    captured_quote = preview("capture", ref, rev=fitted["revision"])
    assert captured_quote["settings"] == CAPTURE
    resumed = cycle.suggest_refit(tmp_path, fitted["revision"])
    assert resumed["apply"] == dict(action="capture", settings=ref, expected_revision=fitted["revision"])
    done = advance("capture", ref, expected_revision=fitted["revision"])
    st = cycle.state(tmp_path)
    assert done["phase"] == "search" and st["arms"]["nft"]["fit_lineage"][-1]["settings"] == quote["settings"]
    for entry, config in zip(st["history"][-2:], (quote["settings"], CAPTURE)):
        assert entry["settings"] == config and entry["submitted_advice_id"] == quote["advice_id"]
        assert entry["refit_advice"]["advice_id"] == quote["advice_id"]
    assert policy.previous == [None, "fit-1"]
    for action, rev in [("capture", fitted["revision"]), ("refit", done["revision"])]:
        with pytest.raises(ValueError):
            advance(action, ref, expected_revision=rev)
    assert cycle.inspect(tmp_path) == done


@pytest.mark.parametrize("stage", ["refit", "capture"])
@pytest.mark.parametrize("loss", ["host_receipt", "worker"])
def test_interrupted_alias_reconciles_the_original_charge(tmp_path, monkeypatch, stage, loss):
    advance, policy, failed, quote = quoted(tmp_path, monkeypatch)
    revision = failed["revision"]
    if stage == "capture":
        revision = advance("refit", quote["settings"], expected_revision=revision)["revision"]
    path = tmp_path / "host"
    host.create_session(path, user_prompt="Test", model="fixture", transport="external_host", tools=cli.TOOLS)
    request = cli.session_command(tmp_path, "request")
    packet = tmp_path / "reply.json"
    args = {"action":stage, "settings":{"advice_id":quote["advice_id"]}, "expected_revision":revision}
    packet.write_text(json.dumps({"request_id":request["request_id"], "response":{"content":"", "tool_calls":[
        {"id":"paid", "name":"advance_discovery", "arguments":args}]}}))
    append = host._append
    def lose_tool(root, manifest, events, kind, **data):
        if kind == "tool":
            raise OSError("lost host receipt")
        return append(root, manifest, events, kind, **data)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("lost worker")
    with monkeypatch.context() as lost:
        if loss == "host_receipt":
            lost.setattr(host, "_append", lose_tool)
        else:
            lost.setattr(policy, "fit" if stage == "refit" else "sample", interrupt)
        with pytest.raises((OSError, KeyboardInterrupt), match="lost"):
            cli.session_command(tmp_path, "respond", packet=packet)
    settled = cycle.inspect(tmp_path)
    assert settled["revision"] == revision + 1
    if loss == "worker":
        assert settled["pending"]["submitted_advice_id"] == quote["advice_id"]
        assert "apply" not in settled["capture_recovery"]
        assert settled["capture_recovery"]["next_action"] == stage
    cli.recover_campaign(tmp_path, settled["revision"])
    journal = [json.loads(row) for row in (path / "trace.jsonl").read_text().splitlines()]
    result, = (json.loads(e["content"]) for e in journal if e["kind"] == "tool")
    assert result["executed_again"] is (loss == "worker")
    assert result["recorded_stage"]["submitted_advice_id"] == quote["advice_id"]
    assert result["recorded_stage"]["settings"] == (CAPTURE if stage == "capture" else quote["settings"])
    final = cycle.inspect(tmp_path)
    assert final["spent"] == settled["spent"] and final["pending"] is None
    assert final["phase"] == ("capture" if stage == "refit" else "search")
    assert sum(e.get("id") == result["recorded_stage"]["id"] for e in cycle.state(tmp_path)["history"]) == 1


def test_unaffordable_advised_capture_can_only_resume_after_grant(tmp_path, monkeypatch):
    advance, policy, failed = fail_first_capture(tmp_path, budget=59)
    monkeypatch.setattr(fit_adviser, "suggest", lambda state, max_updates: dict(FIT, updates=1))
    quote = cycle.suggest_refit(tmp_path, failed["revision"])
    ref = {"advice_id": quote["advice_id"]}
    fitted = advance("refit", ref, expected_revision=failed["revision"])
    def broken(*args, **kwargs):
        raise RuntimeError("lost capture")
    with monkeypatch.context() as loss:
        loss.setattr(policy, "sample", broken)
        with pytest.raises(RuntimeError, match="lost capture"):
            advance("capture", ref, expected_revision=fitted["revision"])
    spent = cycle.inspect(tmp_path)
    held = advance("capture", ref, expected_revision=spent["revision"])
    assert held["phase"] == "awaiting_budget_review" and held["remaining"] == 0
    assert "apply" not in held["capture_recovery"]
    with pytest.raises(ValueError):
        advance("capture", ref, expected_revision=held["revision"])
    assert cycle.inspect(tmp_path) == held
    approved = cycle.review_budget(tmp_path, held["budget_review"]["request_id"], additional_units=24)
    assert approved["spent"] == held["spent"]
    completed = advance(**approved["capture_recovery"]["apply"])
    assert completed["phase"] == "search" and completed["remaining"] == 0
    assert policy.previous == [None, "fit-1"]


@pytest.mark.parametrize("tools,mode_required", [(cli.TOOLS,False), (cli.marvin_tools(),True)])
def test_operator_quote_matches_attached_stage_schema(tmp_path, monkeypatch, capsys, tools, mode_required):
    _, _, failed, _ = quoted(tmp_path, monkeypatch)
    host.create_session(tmp_path / "host", user_prompt="Test", model="fixture",
                        transport="external_host", tools=tools)
    cli.main(["suggest-refit", str(tmp_path), "--revision", str(failed["revision"])])
    invocation = json.loads(capsys.readouterr().out)["apply"]
    assert invocation.get("mode") == ("live" if mode_required else None)
    for tool in tools:
        if tool["name"] in ("preview_discovery","advance_discovery"):
            schema = tool["input_schema"]
            assert set(schema["required"]) <= invocation.keys() <= schema["properties"].keys()
    assert cli.handlers(tmp_path)["preview_discovery"](**invocation)["settings"]["lr"] == 0.0017298112562031153
