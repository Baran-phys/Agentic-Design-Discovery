"""Rescoring replays retained objects and binds comparisons to their full contracts."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from agenticdd import cycle, problems, rescore, stages
from agenticdd.contract import digest
from test_discovery_cycle import IntegerPolicy


def make_campaign(root):
    c = problems.example_contract("sign-determinant")
    c.update(baseline_trials=3, cheap_trials=1)
    t = problems.get_task(c["task"])
    data = problems.generate_data(t, c["repair"], train=2, reference=1, seed=7)
    cycle.create(root, c, data, task=t, policy=IntegerPolicy())
    cycle.advance(root, "baseline", {}, task=t, policy=IntegerPolicy(), expected_revision=0)
    return c


def test_rescore_replays_revision_and_never_reruns_repair(tmp_path, monkeypatch):
    root, output = tmp_path / "run", tmp_path / "view.json"
    old = make_campaign(root)
    original = cycle.evidence(root)
    new = deepcopy(old)
    new.update(version="changed", quality_bar=32, equivalence="labelled")
    new["task"]["equivalence"] = "labelled"
    monkeypatch.setattr(problems.SignDeterminant, "repair", lambda *args: pytest.fail("repair rerun"))
    rescore.rescore(root, new, output)
    view = rescore.read_view(output)
    assert view["contract_hash"] == digest(new)
    assert view["source"]["contract_hash"] == digest(old)
    assert view["source"]["revision"] == original["revision"]
    assert view["summary"]["records"] == 3 + len(original["baseline"]["rows"])
    item = next(row for row in view["rows"] if row["stage"] == "baseline")
    raw = original["baseline"]["rows"][item["offset"]]
    result = problems.get_task(new["task"]).verify(raw["repaired_input"])
    assert item["raw_sha256"] == digest(raw["raw"])
    assert item["repaired_sha256"] == digest(raw["repaired_input"])
    assert item["key"] == result["key"]
    assert item["qualifies"] == (result["score"] >= 32)
    assert cycle.evidence(root) == original
    identical = output.read_bytes()
    rescore.rescore(root, new, output)
    assert output.read_bytes() == identical
    assert rescore.compare_views(output, output)["contract_hash"] == digest(new)
    second = tmp_path / "other.json"
    new.update(version="third", quality_bar=48)
    rescore.rescore(root, new, second)
    with pytest.raises(ValueError, match="different contract"):
        rescore.compare_views(output, second)
    with pytest.raises((FileExistsError, ValueError)):
        rescore.rescore(root, new, output)
    assert output.read_bytes() == identical
    broken = json.loads(output.read_text())
    broken["view"]["rows"][0]["score"] = -100
    output.unlink()
    output.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="digest"):
        rescore.read_view(output)


def test_refuse_different_problem_and_spoofed_version(tmp_path):
    root = tmp_path / "campaign"
    c = make_campaign(root)
    for altered, message in [(dict(c, quality_bar=32), "version"),
                             (dict(c, version="new", repair={"steps": 2}), "repair")]:
        with pytest.raises(ValueError, match=message):
            rescore.rescore(root, altered, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_preserve_rejected_repair_even_when_verifier_discards_input():
    class Task:
        def repair(self, raw, settings, seed):
            return {"candidate": raw + 5}

        def verify(self, candidate):
            return {"valid": False, "witness": {"error": "out of domain"}}

    c = {"repair": {}, "invalid_reward": -1, "version":"fixture"}
    result = stages.repaired(Task(), c, 5, 0, retain_input=True)
    assert result["repaired_input"] == {"candidate": 10}
    assert result["valid"] is False
    assert result["contract_version"] == "fixture"
    assert result["contract_hash"] == digest(c)


def test_snapshot_draws_are_rescored_without_entering_the_live_archive(tmp_path, monkeypatch):
    root, output = tmp_path / "campaign", tmp_path / "view"
    c = make_campaign(root)
    state = cycle.evidence(root)
    trial = state["baseline"]["rows"][0]
    state["history"].append(dict(mode="snapshot", revision=3, result={"receipts": [
        {"raw":trial["raw"], "repaired": trial["object"], "valid":True, "verified_score":trial["score"]}
    ]}))
    monkeypatch.setattr(cycle, "evidence", lambda root: state)
    rescore.rescore(root, c, output)
    row = next(r for r in rescore.read_view(output)["rows"] if r["stage"]=="snapshot")
    assert row["panel"] == 3 and row["score"] == trial["score"]


def test_revised_contract_for_admitted_campaign_needs_a_matching_approval(tmp_path, monkeypatch):
    root, output = tmp_path / "campaign", tmp_path / "view"
    c = make_campaign(root)
    state = cycle.evidence(root)
    state["admission"] = {"wheel":str(tmp_path / "installed.whl"), "approval":{"wheel_sha256":"original"}}
    monkeypatch.setattr(cycle, "evidence", lambda root: state)
    with pytest.raises((ValueError, FileNotFoundError), match="approval|admission"):
        rescore.rescore(root, dict(c, version="new"), output)
    assert not output.exists()
