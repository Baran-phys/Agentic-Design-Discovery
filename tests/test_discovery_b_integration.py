"""Exercise signed-target campaign semantics using the public host and replay APIs."""

from functools import partial
import json
from pathlib import Path
import sqlite3

import pytest

from agenticdd import cycle
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification, step


def create_case(root, kind, target, *, task=None, policy=None, data=None, **changes):
    task = task or IntegerProblem()
    policy = policy or IntegerPolicy()
    contract = specification(
        terminal_utility=dict(kind=kind, target=target, arm="nft", marginal_gain_threshold=0),
        **changes,
    )
    initial = cycle.create(
        root, contract, data or example_data(), task=task, policy=policy, development=True
    )
    return initial, partial(cycle.advance, root, task=task, policy=policy), task


class KnownBaseline(IntegerProblem):
    def random_start(self, seed):
        return 11  # The repair produces 12, already in the public training set.


def test_cheap_public_duplicate_cannot_close_a_collection(tmp_path):
    _, advance, _ = create_case(
        tmp_path, "new_classes", 2, task=KnownBaseline(),
        discovery_reward="qualifying_new_class", quality_bar=10, baseline_trials=4, cheap_trials=2,
    )
    result = step(tmp_path, advance, "baseline")
    assert result["phase"] == "fit"
    assert result["utility"] == 0
    assert len(cycle.evidence(tmp_path)["baseline"]["rows"]) == 4


def test_search_cannot_reward_a_class_already_certified_by_zero_field(tmp_path):
    class RepeatCaptureClasses(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            if zero:
                return 30 if seed % 2 else 0
            if parent is None:
                return 19
            return 30 if seed % 2 else 19

    _, advance, task = create_case(tmp_path, "new_classes", 10, policy=RepeatCaptureClasses(),
                                   quality_bar=10, baseline_trials=2, cheap_trials=1, comparison_arms=["frozen"])
    step(tmp_path, advance, "baseline")
    step(tmp_path, advance, "fit", FIT)
    capture = step(tmp_path, advance, "capture", CAPTURE)
    assert capture["phase"] == "search" and capture["utility"] == 2
    before = cycle.state(tmp_path)
    for arm in ("nft", "frozen"):
        assert "31" not in before["arms"][arm]["archive"]
        replay = cycle.replay_certificate(tmp_path, 1, arm=arm, task=task)
        assert (replay["stage"], replay["arm"], replay["key"]) == ("capture", "zero_field", "31")

    result = step(tmp_path, advance, "search", dict(SEARCH, iterations=1))
    for arm in ("nft", "frozen"):
        rows = cycle.evidence(tmp_path)["arms"][arm]["rows"]
        assert {r["key"] for r in rows} == {"20", "31"}
        assert all(r["reward"] == 0 and not r["archive_admitted"] for r in rows)
    assert result["utility"] == 2 and result["arms"]["nft"]["updates"] == 0
    assert result["phase"] == "search"


def test_collection_counts_each_class_once_across_baseline_and_capture(tmp_path):
    _, advance, _ = create_case(
        tmp_path, "new_classes", 2, capture_score=1, quality_bar=1,
        discovery_reward="qualifying_new_class", baseline_trials=4, cheap_trials=2,
    )
    after_baseline = step(tmp_path, advance, "baseline")
    assert after_baseline["phase"] == "fit"
    assert after_baseline["utility"] == 1  # Four repaired copies of the class of 1.
    step(tmp_path, advance, "fit", FIT)
    after_capture = step(tmp_path, advance, "capture", CAPTURE)
    assert after_capture["phase"] == "target_reached"
    assert after_capture["utility"] == 2  # The fitted policy adds the class of 10.


def test_target_reached_late_in_the_baseline_still_finishes_the_campaign(tmp_path):
    from agenticdd.contract import seed_for

    class LateHit(IntegerProblem):
        def random_start(self, seed):
            return 101 if seed == self.winning_seed else 0

    task = LateHit()
    _, advance, _ = create_case(tmp_path, "first_witness", 1, baseline_trials=5, cheap_trials=1, task=task)
    task.winning_seed = seed_for(cycle.evidence(tmp_path)["contract"], "baseline", 3)
    summary = step(tmp_path, advance, "baseline")
    assert summary["phase"] == "target_reached"
    assert summary["utility"] == 1
    evidence = cycle.evidence(tmp_path)
    assert len(evidence["baseline"]["rows"]) == 4
    assert cycle.replay_certificate(tmp_path, 0, task=task)["verified"]
    assert summary["stop_reason"]["stage"] == "baseline"


def test_sealed_record_is_excluded_but_public_source_can_finish_before_baseline(tmp_path):
    public = tmp_path / "public"
    _, _, task = create_case(public, "best_score", 18, quality_bar=18)
    closed = cycle.inspect(public)
    assert closed["phase"] == "target_reached"
    assert closed["utility"] == 18
    trajectory = closed["utility_trajectory"]
    assert len(trajectory) == 1
    assert (trajectory[0]["action"], trajectory[0]["utility"], trajectory[0]["spent"]) == ("create", 18, closed["spent"])
    assert any(
        cycle.replay_certificate(public, i, task=task)["verified"]
        for i, cert in enumerate(cycle.evidence(public)["certificates"]) if cert["score"] == 18
    )
    sealed = tmp_path / "sealed"
    create_case(sealed, "best_score", 20, quality_bar=18)
    assert cycle.inspect(sealed)["phase"] == "baseline"
    assert cycle.inspect(sealed)["utility"] == 18


def test_underfunded_source_certification_never_runs_past_its_signed_cap(tmp_path):
    class CountVerifications(IntegerProblem):
        def __init__(self):
            super().__init__()
            self.verifications = 0

        def verify(self, obj):
            self.verifications += 1
            return super().verify(obj)

    task = CountVerifications()
    with pytest.raises(ValueError, match="[Bb]udget"):
        create_case(tmp_path, "best_score", 100, budget=4, task=task)
    assert task.verifications <= 4  # One tariff unit for every verifier invocation.


class CoarseClasses(IntegerProblem):
    def verify(self, obj):
        row = super().verify(obj)
        if row["score"] >= 100:
            row["key"] = "12"
        return row


def test_record_can_improve_inside_a_known_class(tmp_path):
    _, advance, task = create_case(
        tmp_path, "best_score", 105, task=CoarseClasses(), baseline_trials=4, cheap_trials=1
    )
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH)):
        result = step(tmp_path, advance, action, settings)
    assert result["phase"] == "target_reached"
    evidence = cycle.evidence(tmp_path)
    record = max(evidence["certificates"], key=lambda cert: cert["score"])
    assert record["key"] == evidence["data"]["train"][0]["key"]
    assert record["score"] == result["utility"]
    assert cycle.replay_certificate(tmp_path, evidence["certificates"].index(record), task=task)["verified"]


def test_verified_live_record_replays_after_the_baseline_comparison_horizon(tmp_path):
    _, advance, task = create_case(tmp_path, "best_score", 105, baseline_trials=4, cheap_trials=1)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH)):
        result = step(tmp_path, advance, action, settings)
    assert result["phase"] == "target_reached"
    evidence = cycle.evidence(tmp_path)
    candidates = [(i, cert) for i, cert in enumerate(evidence["certificates"]) if cert["score"] >= 105]
    assert candidates
    for index, cert in candidates:
        assert cert["cost"] > evidence["baseline"]["cost_bound"]
        assert cycle.replay_certificate(tmp_path, index, task=task)["verified"]


def test_replay_checks_the_originating_search_score_against_the_raw_repair(tmp_path):
    _, advance, task = create_case(tmp_path, "best_score", 105, baseline_trials=4, cheap_trials=1)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH)):
        step(tmp_path, advance, action, settings)
    evidence = cycle.evidence(tmp_path)
    index, cert = next((i, c) for i, c in enumerate(evidence["certificates"]) if c["stage"] == "search")
    with sqlite3.connect(tmp_path / "discovery.sqlite3") as db:
        row_id, body = db.execute(
            "SELECT id,body FROM actions WHERE arm=? ORDER BY id LIMIT 1 OFFSET ?",
            (cert["arm"], cert["offset"]),
        ).fetchone()
        row = json.loads(body)
        row["verified_score"] += 1
        db.execute("UPDATE actions SET body=? WHERE id=?", (json.dumps(row), row_id))
    with pytest.raises(ValueError):
        cycle.replay_certificate(tmp_path, index, task=task)


def test_public_capture_witness_survives_failed_population_gate(tmp_path):
    _, advance, task = create_case(
        tmp_path, "best_score", 150, policy=IntegerPolicy(capture_draw=149),
        capture_score=40, quality_bar=100, baseline_trials=4, cheap_trials=1,
    )
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        result = step(tmp_path, advance, action, settings)
    assert result["phase"] == "target_reached"
    assert result["utility"] == 150
    evidence = cycle.evidence(tmp_path)
    assert evidence["capture"][-1]["source_rate"] == 0
    candidates = [(i, cert) for i, cert in enumerate(evidence["certificates"]) if cert["score"] == 150]
    assert candidates
    assert all(cycle.replay_certificate(tmp_path, i, task=task)["verified"] for i, _ in candidates)


@pytest.mark.parametrize("field", ["contract_version", "checkpoint"])
def test_capture_certificate_binds_the_contract_version_and_generating_checkpoint(tmp_path, field):
    _, advance, task = create_case(
        tmp_path, "best_score", 150, policy=IntegerPolicy(capture_draw=149),
        capture_score=40, quality_bar=100, baseline_trials=4, cheap_trials=1,
    )
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        step(tmp_path, advance, action, settings)
    with sqlite3.connect(tmp_path / "discovery.sqlite3") as db:
        state = json.loads(db.execute("SELECT body FROM campaign WHERE id=1").fetchone()[0])
        index, cert = next((i, c) for i, c in enumerate(state["certificates"]) if c["stage"] == "capture")
        cert[field] = "incorrect-attribution"
        db.execute("UPDATE campaign SET body=? WHERE id=1", (json.dumps(state),))
    with pytest.raises(ValueError):
        cycle.replay_certificate(tmp_path, index, task=task)


def test_initial_capture_is_an_available_parent_for_matched_arms(tmp_path):
    _, advance, _ = create_case(
        tmp_path, "best_score", 200, comparison_arms=["frozen"], policy=IntegerPolicy(capture_draw=149),
        baseline_trials=4, cheap_trials=1,
    )
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        result = step(tmp_path, advance, action, settings)
    assert result["phase"] == "search"
    evidence = cycle.evidence(tmp_path)
    for name in ("nft", "frozen"):
        archive = evidence["arms"][name]["archive"]
        assert archive["150"]["object"] == 150
        assert {"15", "27"}.isdisjoint(archive)  # Sealed reference objects.
    assert evidence["arms"]["nft"]["archive"] == evidence["arms"]["frozen"]["archive"]


def test_refit_capture_witness_stays_in_the_originating_archive(tmp_path):
    class SplitCapture(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            self.capture_draw = 49 if checkpoint == "fit-1" else 239
            return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)

    _, advance, _ = create_case(
        tmp_path, "best_score", 400, comparison_arms=["frozen"], policy=SplitCapture(),
        baseline_trials=4, cheap_trials=1,
    )
    for action, settings in (
        ("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH),
        ("refit", FIT), ("capture", CAPTURE),
    ):
        step(tmp_path, advance, action, settings)
    evidence = cycle.evidence(tmp_path)
    assert "240" in evidence["arms"]["nft"]["archive"]
    assert "240" not in evidence["arms"]["frozen"]["archive"]
    assert "50" in evidence["arms"]["frozen"]["archive"]
    assert sum(c["key"] == "240" for c in evidence["certificates"]) == 1


def test_cli_can_verify_a_completed_first_witness_campaign(tmp_path, capsys):
    from agenticdd.__main__ import main

    def cli(*args):
        main(["discovery", *map(str, args)])
        return json.loads(capsys.readouterr().out)

    files = cli("example", "sign-determinant", tmp_path / "source", "--train", 2, "--reference", 2)
    filename = Path(files["contract"])
    contract = json.loads(filename.read_text())
    contract.update(
        capture_score=0, quality_bar=0, invalid_reward=-1,
        terminal_utility=dict(kind="first_witness", target=1, arm="nft", marginal_gain_threshold=0),
    )
    filename.write_text(json.dumps(contract))
    run = tmp_path / "run"
    initial = cli("create", run, filename, files["data"], "--development")
    assert initial["phase"] == "target_reached"
    assert cli("inspect", run)["utility"] == 1
    replay = cli("verify", run, 0)
    assert replay["verified"]


def test_score_contract_excludes_inadmissible_rows_from_capture_and_refit(tmp_path):
    class Restricted(IntegerProblem):
        def admissible(self, obj, constraints):
            return super().admissible(obj, constraints) and abs(obj) < 100

    denied = tmp_path / 'gate'
    _, advance, _ = create_case(denied, 'best_score', 200, task=Restricted(), policy=IntegerPolicy(capture_draw=149))
    for stage, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        result = step(denied, advance, stage, settings)
    assert result['capture']['arms']['nft']['rate'] == 0
    assert 'search' not in result['available_actions']
    root = tmp_path / 'search'
    _, advance, _ = create_case(root, 'best_score', 200, task=Restricted())
    for stage, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        result = step(root, advance, stage, settings)
    arm = cycle.evidence(root)['arms']['nft']
    assert not arm['promoted'] and max(row['score'] for row in arm['archive'].values()) < 100
    assert result['utility'] == 18
