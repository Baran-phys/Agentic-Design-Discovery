import pytest
import json
import sqlite3

CS = pytest.importorskip("ConfigSpace")
pytest.importorskip("smac")

from agenticdd import cycle, development, rescore
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, specification


class FixedCandidatePolicy(IntegerPolicy):
    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
        if parent is not None:
            return 104  # The registered repair returns 105.
        return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)


@pytest.mark.parametrize("base,selected,allowed", [(110, 100, False), (100, 110, False), (100, 104, True)])
def test_snapshot_live_and_native_rescore_use_both_constraints(tmp_path, monkeypatch, base, selected, allowed):
    space = CS.ConfigurationSpace({"radius": (.1, .9), "sampler": "pcfm", "constraint_index": (0, 1)})
    default_recipe = {"radius": .25, "sampler": "pcfm", "constraint_index": 0}
    contract = specification(
        constraints={"minimum": base}, constraint_options=[{"minimum": base}, {"minimum": selected}],
        discovery_reward="qualifying_new_class",
        terminal_utility={"kind": "new_classes", "arm": "nft", "marginal_gain_threshold": .01},
        research={"space": space.to_serialized_dict(), "default_recipe": default_recipe, "horizon": 2,
                  "utility": "qualifying_class_fraction", "minimum_valid_fraction": 1., "max_live_iterations": 2},
    )
    task, policy = IntegerProblem(), FixedCandidatePolicy()
    data = {"train": [{"root": "t", "object": 200}], "reference": [{"root": "r", "object": 210}]}
    root = tmp_path / "campaign"
    cycle.create(root, contract, data, task=task, policy=policy, development=True)
    forecast = {"expected_gain": .1, "rationale": "measure the qualifying draw"}

    def advance(action, settings, mode="live"):
        cycle.advance(root, action, settings, task=task, policy=policy, expected_revision=cycle.inspect(root)["revision"],
                      mode=mode, forecast=forecast)

    advance("baseline", {})
    advance("fit", FIT)
    advance("capture", dict(CAPTURE, sampler="pcfm", constraints={"minimum": selected}))
    # Override the capture's choice for one snapshot and then return to it.
    advance("search", default_recipe, "snapshot")
    advance("search", dict(default_recipe, constraint_index=1), "snapshot")
    advance("search", dict(SEARCH, iterations=1))
    state = cycle.evidence(root)
    snapshots = [event for event in state["history"] if event.get("mode") == "snapshot"]
    assert snapshots[0]["result"]["gate_pass"] == (base <= 105)
    assert snapshots[1]["result"]["gate_pass"] is allowed
    assert snapshots[1]["result"]["utility"] == (.5 if allowed else 0)
    assert all(row["admissible"] is allowed for row in state["arms"]["nft"]["rows"])

    monkeypatch.setattr(rescore, "get_task", lambda spec: task)
    for version in ("current", "legacy"):
        if version == "legacy":
            # Existing ledgers encode these choices in capture settings and snapshot recipes.
            for event in snapshots:
                for row in event["result"]["receipts"]:
                    row.pop("sampler_constraints", None)
            for arm in state["arms"].values():
                for row in arm["rows"]:
                    row.pop("sampler_constraints", None)
            monkeypatch.setattr(cycle, "evidence", lambda root: state)
            # Only the trial conducted under the signed default has a reusable pre-fix outcome.
            rows = development.history(state, *development.spaces(state))
            assert [row["recipe"] for row in rows] == [default_recipe]
        path = tmp_path / (version + ".json")
        rescore.rescore(root, contract, path)
        rows = rescore.read_view(path)["rows"]
        for event, minimum, qualifies in [(snapshots[0], base, base <= 105), (snapshots[1], selected, allowed)]:
            trial = [row for row in rows if row["stage"] == "snapshot" and row["panel"] == event["revision"]]
            assert len(trial) == 2
            assert all(row["qualifies"] is qualifies for row in trial)
            assert all(row["sampler_constraints"] == {"minimum": minimum} for row in trial)
        live = [row for row in rows if row["stage"] == "search"]
        assert live and all(row["qualifies"] is allowed for row in live)
        assert all(row["sampler_constraints"] == {"minimum": selected} for row in live)


@pytest.mark.parametrize("receipt", ["current", "legacy", "changed_prior", "changed_origin"])
def test_certificate_uses_the_capture_at_each_live_iteration(tmp_path, monkeypatch, receipt):
    from agenticdd import admission
    space = CS.ConfigurationSpace({"radius": (.1, .9), "sampler": "pcfm", "constraint_index": (0, 1)})
    contract = specification(
        constraints={"minimum": 100}, constraint_options=[{"minimum": 100}, {"minimum": 110}],
        discovery_reward="qualifying_new_class",
        terminal_utility={"kind": "new_classes", "arm": "nft", "marginal_gain_threshold": .01},
        research={"space": space.to_serialized_dict(), "default_recipe": dict(space.get_default_configuration()),
                  "horizon": 2, "utility": "qualifying_class_fraction",
                  "minimum_valid_fraction": 1., "max_live_iterations": 2},
    )
    task, policy = IntegerProblem(), FixedCandidatePolicy()
    data = {"train": [{"root": "t", "object": 200}], "reference": [{"root": "r", "object": 210}]}
    cycle.create(tmp_path, contract, data, task=task, policy=policy, development=True)
    forecast = {"expected_gain": .1, "rationale": "measure the qualifying draw"}

    def advance(action, settings):
        return cycle.advance(tmp_path, action, settings, task=task, policy=policy,
                             expected_revision=cycle.inspect(tmp_path)["revision"], forecast=forecast)

    advance("baseline", {})
    advance("fit", FIT)
    advance("capture", dict(CAPTURE, sampler="pcfm", constraints={"minimum": 110}))
    assert advance("search", dict(SEARCH, iterations=1))["certificates"] == 0
    advance("capture", dict(CAPTURE, sampler="pcfm", constraints={"minimum": 100}))
    assert advance("search", dict(SEARCH, iterations=1))["certificates"] > 0
    # Exercise the admitted replay path with this deterministic test problem's independent checker.
    # Installed checker execution and signature verification have separate wheel integration tests.
    monkeypatch.setattr(admission, "resolve", lambda contract, receipt: task)
    monkeypatch.setattr(admission, "independent_replay", lambda spec, site, objects: [
        {"valid": True, "score": abs(obj), "key": str(abs(obj))} for obj in objects])
    with sqlite3.connect(tmp_path / "discovery.sqlite3") as db:
        state = json.loads(db.execute("SELECT body FROM campaign WHERE id=1").fetchone()[0])
        state["admission"] = {"installation": "fixture"}
        certificate = state["certificates"][0]
        assert certificate["iteration"] == 1
        db.execute("UPDATE campaign SET body=? WHERE id=1", (json.dumps(state),))
        for row_id, raw in db.execute("SELECT id,body FROM actions WHERE arm=?", (certificate["arm"],)):
            row = json.loads(raw)
            if receipt == "legacy":
                row.pop("sampler_constraints")
            elif receipt == "changed_prior" and row["iteration"] == 0:
                row["sampler_constraints"] = {"minimum": 100}
            elif receipt == "changed_origin" and row["iteration"] == 1:
                row["sampler_constraints"] = {"minimum": 101}
            db.execute("UPDATE actions SET body=? WHERE id=?", (json.dumps(row), row_id))
    if receipt.startswith("changed"):
        with pytest.raises(ValueError, match="sampler constraints"):
            cycle.replay_certificate(tmp_path, 0)
    else:
        assert cycle.replay_certificate(tmp_path, 0)["verified"]
