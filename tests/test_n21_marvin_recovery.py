import json

import pytest

from agenticdd import cli, recipe_study
from agenticdd.llm import host


@pytest.mark.parametrize("requested_radius", [0.08, 0.080000000000022])
def test_recover_interrupted_marvin_turn_preserves_paid_reservation(tmp_path, requested_radius):
    root = tmp_path / "study"
    recipe_study.initialize(root, {"trials": 2, "seed": 9, "profile_sha256": "example"})
    cli.attach(root, "external", None, 10)
    session = root / "host"
    request = host.request_turn(session)
    def interrupt(radius, expected_revision):
        state = recipe_study.read(root / recipe_study.STATE)
        state["history"].append({"number": 1, "radius": recipe_study.radius_value(radius),
                                 "status": "reserved", "marvin_call": host.current_tool_call()})
        recipe_study.write(root / recipe_study.STATE, state)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        host.submit_turn(session, request_id=request["request_id"], handlers={"evaluate_discovery_recipe": interrupt},
                         response={"content": "", "tool_calls": [{"id": "test", "name": "evaluate_discovery_recipe",
                                   "arguments": {"radius": requested_radius, "expected_revision": 0}}]})
    assert host.status(session)["status"] == "interrupted"
    with pytest.raises(ValueError):
        cli.recover_recipes(root, 0)
    recovered = cli.recover_recipes(root, 1)
    assert recovered["recovered"]
    assert recipe_study.snapshot(root)["history"][0]["status"] == "failed"
    assert recipe_study.snapshot(root)["spent"] == 1
    fresh = host.request_turn(session)
    assert fresh["request_id"] != request["request_id"]
    tool, = (m for m in fresh["messages"] if m["role"] == "tool")
    observation = json.loads(tool["content"])
    assert observation["recorded_trial"]["radius"] == 0.08
    assert observation["recorded_trial"]["status"] == "failed"
    assert observation["executed_again"] is False


def test_stale_interrupted_tool_cannot_claim_an_earlier_identical_recipe(tmp_path):
    root = tmp_path / "study"
    recipe_study.initialize(root, {"trials": 2, "seed": 9, "profile_sha256": "example"})
    cli.attach(root, "external", None, 10)
    session = root / "host"
    request = host.request_turn(session)
    earlier = {"number": 1, "status": "complete", "radius": 0.08, "utility": 1.5,
               "marvin_call": {"request_id": "an-earlier-request", "tool_call_id": "reused-id"}}
    state = recipe_study.read(root / recipe_study.STATE)
    state["history"].append(earlier)
    recipe_study.write(root / recipe_study.STATE, state)

    def interrupt_before_reserving(**kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        host.submit_turn(session, request_id=request["request_id"],
                         handlers={"evaluate_discovery_recipe": interrupt_before_reserving},
                         response={"content": "", "tool_calls": [
                             {"id": "reused-id", "name": "evaluate_discovery_recipe",
                              "arguments": {"radius": 0.08, "expected_revision": 0}}]})
    cli.recover_recipes(root, 1)
    tool, = (m for m in host.request_turn(session)["messages"] if m["role"] == "tool")
    observation = json.loads(tool["content"])
    assert "recorded_trial" not in observation
    assert observation["executed_again"] is False
    assert recipe_study.snapshot(root)["history"] == [earlier]
