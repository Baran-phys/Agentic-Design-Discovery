"""Verify the collection-level discovery reward through the host's public cycle."""

import pytest

from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, cycle_module, specification, start, step


class ContactClasses(IntegerProblem):
    def admissible(self, obj, constraints):
        return super().admissible(obj, constraints) and obj != 119

    def verify(self, obj):
        if obj == 999:
            return {"valid": False, "witness": "outside domain"}
        row = super().verify(obj)
        if obj in (101, 107):
            row["key"] = "A"
        return row


class FixedArrivals(IntegerPolicy):
    # Three observations of class A, one new class at the quality bar, one
    # below bar, a held-out source, an inadmissible object, an invalid object,
    # and a training source. Repair adds one to each of these raw actions.
    raw = (100, 106, 106, 99, 98, 129, 118, 998, 119)

    def sample_many(self, task, checkpoint, parent, radius, seeds, sampler, steps, constraints, *, zero=False):
        if parent is None:
            return [self.sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)
                    for seed in seeds]
        assert len(seeds) == len(self.raw)
        return list(self.raw)


def run_collection(root, task):
    policy = FixedArrivals()
    data = {"train": [{"root": "fit1", "object": 120}, {"root": "fit2", "object": 122}],
            "reference": [{"root": "ref1", "object": 130}, {"root": "ref2", "object": 132}]}
    advance, _, _ = start(root, task=task, policy=policy, data=data, discovery_reward="qualifying_new_class")
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE),
                             ("search", dict(SEARCH, groups=2, group_size=len(policy.raw), iterations=2))):
        step(root, advance, action, settings)


def test_snapshot_reward_is_order_independent_and_endpoint_counts_distinct_classes(tmp_path, monkeypatch):
    from agenticdd import diagnostics

    root = tmp_path / "campaign"
    task = ContactClasses()
    run_collection(root, task)
    api = cycle_module()
    state = api.evidence(root)
    for name in ("nft", "frozen", "shuffled", "zero_gradient"):
        arm = state["arms"][name]
        first, second = arm["discovery_collections"]
        rows = arm["rows"]
        assert len(rows) == 36
        assert {row["parent_key"] for row in rows[:18]} <= {"120", "122"}
        assert {row["snapshot_sha256"] for row in rows[:18]} == {first["snapshot_sha256"]}
        assert first["snapshot_sha256"] != second["snapshot_sha256"]
        assert [row["reward"] for row in rows[:18]] == [1, 1, 1, 1, 0, 0, 0, 0, 0] * 2
        assert [row["verified_score"] for row in rows[:18]] == [101, 107, 107, 100, 99, 130, 119, -1, 120] * 2
        assert [row["reward"] for row in rows[18:]] == [0] * 18
        assert [row["label"] for row in rows[18:]] == [.5] * 18
        assert first["groups"] == first["mixed_groups"] == 2 and first["all_tie_groups"] == 0
        assert second["groups"] == second["all_tie_groups"] == 2 and second["mixed_groups"] == 0
        assert first["positive_draws"] == 8 and first["distinct_qualifying_classes"] == 2
        assert first["duplicate_positive_draws"] == 6 and first["duplicate_fraction_of_positive_draws"] == .75
        assert second["positive_draws"] == 0 and second["duplicate_fraction_of_positive_draws"] is None
        assert [(row["group"], row["occurrence"], row["key"]) for row in rows if row["archive_admitted"]] == [
            (0, 1, "A"), (0, 3, "100")]
        assert set(arm["promoted"]) == {"A", "100"} and arm["archive"]["A"]["score"] == 107
        assert set(arm["quality_cost"]) == {"A", "100"}
        for offset in range(0, 36, 9):
            group = rows[offset:offset + 9]
            assert sum(row["label"] for row in group) == pytest.approx(4.5)
            assert sorted(row["label"] for row in group) == sorted(row["earned_label"] for row in group)
    for name in ("frozen", "zero_gradient"):
        assert state["arms"][name]["checkpoint"] == state["arms"][name]["reference"]
    assert state["arms"]["nft"]["checkpoint"] != state["arms"]["nft"]["reference"]
    frozen, sham = (state["arms"][name]["rows"] for name in ("frozen", "zero_gradient"))
    assert [(r["parent"], r["raw"], r["reward"]) for r in frozen] == [(r["parent"], r["raw"], r["reward"]) for r in sham]
    assert state["certificates"] and api.replay_certificate(root, 0, task=task)["verified"]
    monkeypatch.setattr(diagnostics, "get_task", lambda _: task)
    page = diagnostics.diagnose(root, "nft")
    assert page["repaired"]["quality_hits"] == 7 * 4
    assert page["repaired"]["invalid"] == 4


def test_inadmissible_high_scoring_baseline_draw_cannot_stop_discovery_or_change_certificate(tmp_path):
    from agenticdd.contract import seed_for

    first = seed_for(specification(discovery_reward="qualifying_new_class"), "baseline", 0)

    class InadmissibleFirst(ContactClasses):
        def random_start(self, seed):
            return 118 if seed == first else 0

    root = tmp_path / "campaign"
    task = InadmissibleFirst()
    run_collection(root, task)
    state = cycle_module().evidence(root)
    assert state["baseline"]["first_quality_trial"] is None
    assert state["baseline"]["first_novel_quality_trial"] is None
    assert state["baseline"]["right_censored"]
    assert cycle_module().replay_certificate(root, 0, task=task)["verified"]


@pytest.mark.parametrize("field,changed", [("reward", 0), ("snapshot_sha256", "0" * 64)])
def test_replay_checks_registered_reward_and_its_snapshot(tmp_path, field, changed):
    import json
    import sqlite3

    root = tmp_path / "campaign"
    task = ContactClasses()
    run_collection(root, task)
    api = cycle_module()
    certificate = api.evidence(root)["certificates"][0]
    with sqlite3.connect(root / "discovery.sqlite3") as db:
        for row_id, body in db.execute("SELECT id,body FROM actions WHERE arm=?", (certificate["arm"],)):
            row = json.loads(body)
            if all(row[k] == certificate[k] for k in ("iteration", "group", "occurrence")):
                row[field] = changed
                db.execute("UPDATE actions SET body=? WHERE id=?", (json.dumps(row), row_id))
                break
        else:
            pytest.fail("No row matched the certificate")
    with pytest.raises(ValueError):
        api.replay_certificate(root, 0, task=task)
