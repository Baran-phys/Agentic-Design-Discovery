"""Frozen-trial observations use the committed public draw ledger."""

import json

import pytest

from agenticdd import cli, cycle
from agenticdd.llm import host
from test_discovery_cycle import (
    CAPTURE,
    FIT,
    IntegerPolicy,
    IntegerProblem,
    example_data,
)
from test_public_hit_settlement import advance, contract_for, signed_fixture


def test_snapshot_action_pages_span_only_completed_public_draws(monkeypatch, tmp_path):
    def event(ident, revision, draws):
        return dict(
            id=ident,
            revision=revision,
            mode="snapshot",
            action="search",
            outcome="search",
            result={
                "receipts": [
                    {"raw": draw, "verified_score": draw, "internal": "sealed"}
                    for draw in draws
                ]
            },
        )

    failed = dict(event("failed", 1, [190]), outcome="failed")
    state = dict(
        history=[
            event("first", 0, [10, 11]),
            failed,
            dict(event("live", 2, [200]), mode="live"),
            event("second", 3, [20, 21, 22]),
        ],
        pending=event("pending", 4, [300]),
        data={"reference": ["sealed"]},
        arms={},
    )
    monkeypatch.setattr(cycle, "state", lambda root: state)
    observed = cli.page(tmp_path, "actions", "snapshot", offset=1, limit=3)
    assert (
        observed["kind"],
        observed["arm"],
        observed["offset"],
        observed["total"],
    ) == ("actions", "snapshot", 1, 5)
    assert [
        (
            row["trial_id"],
            row["revision"],
            row["trial_offset"],
            row["trial_total"],
            row["raw"],
        )
        for row in observed["rows"]
    ] == [("first", 0, 1, 2, 11), ("second", 3, 0, 3, 20), ("second", 3, 1, 3, 21)]
    assert "sealed" not in json.dumps(observed)
    assert cli.page(tmp_path, "actions", "snapshot", offset=5)["rows"] == []
    for kind, arm in [("archive", "snapshot"), ("actions", "campaign")]:
        with pytest.raises(ValueError):
            cli.page(tmp_path, kind, arm)


def test_marvin_reads_paid_snapshot_without_changing_spend_or_archives(
    tmp_path, monkeypatch
):
    CS = pytest.importorskip("ConfigSpace")
    pytest.importorskip("smac")
    research = dict(
        space=CS.ConfigurationSpace({"radius": (0.1, 0.5)}).to_serialized_dict(),
        horizon=3,
        default_recipe={"radius": 0.25},
        max_live_iterations=2,
        utility="contract_gain",
        minimum_valid_fraction=1.0,
    )
    task, policy = IntegerProblem(), IntegerPolicy()
    signed_fixture(monkeypatch, task)
    cycle.create(
        tmp_path,
        contract_for(500, research=research),
        example_data(),
        task=task,
        policy=policy,
    )
    for action, settings in [("baseline", {}), ("fit", FIT), ("capture", CAPTURE)]:
        advance(tmp_path, task, policy, action, settings)
    advance(tmp_path, task, policy, "search", {"radius": 0.25}, "snapshot")
    cli.attach(tmp_path, "fixture", None, 4)
    monkeypatch.setattr(cli, "_runtime", lambda path: (task, policy))
    before = cycle.evidence(tmp_path)
    session = tmp_path / "host"
    request = host.request_turn(session)
    assert "snapshot" in next(
        tool["description"]
        for tool in request["tools"]
        if tool["name"] == "read_discovery_evidence"
    )
    call = dict(
        id="read",
        name="read_discovery_evidence",
        arguments=dict(kind="actions", arm="snapshot", limit=2),
    )
    host.submit_turn(
        session,
        request_id=request["request_id"],
        response=dict(content="", tool_calls=[call]),
        handlers=cli.handlers(tmp_path),
    )
    observed = json.loads(host.request_turn(session)["messages"][-1]["content"])
    event = before["history"][-1]
    assert observed["total"] == len(event["result"]["receipts"]) == 3
    for index, row in enumerate(observed["rows"]):
        assert row["trial_id"] == event["id"] and row["trial_offset"] == index
        assert (
            row["verified_score"]
            == event["result"]["receipts"][index]["verified_score"]
        )
        assert row["repaired"] == event["result"]["receipts"][index]["repaired"]
    assert len(observed["rows"]) == 2
    assert cycle.evidence(tmp_path) == before
