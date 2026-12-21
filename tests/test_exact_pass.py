"""The exact pass: check the best public designs, best first, until enough are confirmed."""

import sqlite3

import pytest

from agenticdd.core import exact, ledger


def book(scores, sealed=()):
    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    for i, score in enumerate(scores):
        add(db, i, score, i in sealed)
    return db


def add(db, i, score, sealed=False):
    ledger.append(db, dict(stage="live", recipe="r", sealed=sealed, valid=True, key=f"k{i}", score=score,
                           object={"id": i}), batch_start=True)


def checker(delta=1, refute=(), invalid=(), calls=None):
    def check(obj):
        if calls is not None:
            calls.append(obj["id"])
        if obj["id"] in invalid:
            return {"valid": False}
        fast = SCORES[obj["id"]]
        return {"valid": True, "key": f"k{obj['id']}", "score": fast - 1 if obj["id"] in refute else fast + delta}
    return check


SCORES = {0: 5, 1: 9, 2: 7, 3: 9, 4: 1, 5: 20}


def test_enabled_reads_the_task():
    assert not exact.enabled(object(), 6)
    assert exact.enabled(type("Task", (), {"fast_reward": True})(), 6)


def test_verdict():
    row = dict(valid=True, key="a", score=5)
    assert exact.verdict(row, {"valid": True, "key": "a", "score": 5}) == ("confirmed", None)
    assert exact.verdict(row, {"valid": True, "key": "a", "score": 8}) == ("confirmed", None)
    assert exact.verdict(row, {"valid": True, "key": "a", "score": 4}) == ("refuted", "lower")
    assert exact.verdict(row, {"valid": True, "key": "b", "score": 5}) == ("refuted", "key")
    assert exact.verdict(row, {"valid": False}) == ("refuted", "invalid")


def test_the_best_design_is_checked_once_and_confirmed():
    db, calls = book([5, 9, 7]), []
    got = exact.sweep(db, checker(calls=calls), revision=4)
    assert calls == [1]
    assert got == dict(checked=1, confirmed=1, refuted=0, best=dict(key="k1", fast=9, exact=10),
                       largest_shortfall=0, owed=False)
    assert exact.sweep(db, checker(calls=calls), revision=5) == got and calls == [1]


def test_refuted_designs_are_passed_over_until_one_is_confirmed():
    db, calls = book([5, 9, 7]), []
    got = exact.sweep(db, checker(refute={1}, invalid={2}, calls=calls), revision=1)
    assert calls == [1, 2, 0]
    assert got["best"] == dict(key="k0", fast=5, exact=6)
    assert (got["checked"], got["confirmed"], got["refuted"], got["largest_shortfall"], got["owed"]) == (3, 1, 2, 1, False)
    assert exact.refuted_keys(db) == ["k1", "k2"]


def test_the_limit_leaves_a_check_owed_and_the_next_pass_continues():
    db, calls = book([5, 9, 7]), []
    got = exact.sweep(db, checker(refute={1, 2}, calls=calls), revision=1, limit=1)
    assert calls == [1] and got["owed"] and got["best"] is None
    got = exact.sweep(db, checker(refute={1, 2}, calls=calls), revision=2, limit=5)
    assert calls == [1, 2, 0] and not got["owed"] and got["best"]["key"] == "k0"


def test_a_new_best_is_checked_and_ties_go_by_key():
    db, calls = book([5, 9, 7]), []
    exact.sweep(db, checker(calls=calls), revision=1)
    add(db, 3, 9)
    exact.sweep(db, checker(calls=calls), revision=2)
    assert calls == [1]  # k1 is still the first of the two designs with reward 9
    add(db, 5, 20)
    got = exact.sweep(db, checker(calls=calls), revision=3)
    assert calls == [1, 5] and got["best"] == dict(key="k5", fast=20, exact=21)


def test_sealed_designs_are_never_checked():
    db, calls = book([5, 9, 7], sealed={1}), []
    got = exact.sweep(db, checker(calls=calls), revision=1)
    assert calls == [2] and got["best"]["key"] == "k2"


def test_the_report_pass_confirms_the_five_best():
    db, calls = book([5, 9, 7, 9, 1, 20]), []
    got = exact.sweep(db, checker(refute={5}, calls=calls), revision=1,
                      limit=exact.CHECKS_AT_REPORT, wanted=exact.REPORTED)
    assert calls == [5, 1, 3, 2, 0, 4]
    assert (got["confirmed"], got["refuted"], got["owed"]) == (5, 1, False)


def test_the_best_confirmed_design_is_ranked_by_its_exact_value():
    db = book([5, 9, 7])
    big = lambda obj: {"valid": True, "key": f"k{obj['id']}", "score": 100 if obj["id"] == 2 else SCORES[obj["id"]]}
    got = exact.sweep(db, big, revision=1, limit=3, wanted=3)
    assert got["best"] == dict(key="k2", fast=7, exact=100)


def test_a_checker_that_raises_refutes_the_design():
    db = book([5, 9])

    def broken(obj):
        if obj["id"] == 1:
            raise RuntimeError("no")
        return {"valid": True, "key": "k0", "score": 5}

    got = exact.sweep(db, broken, revision=1)
    assert got["refuted"] == 1 and got["best"]["key"] == "k0"
    assert db.execute("SELECT reason FROM exact_checks WHERE objkey='k1'").fetchone()[0].startswith("error: RuntimeError")


def test_no_table_means_no_refuted_keys():
    db = sqlite3.connect(":memory:")
    ledger.initialize(db)
    assert exact.refuted_keys(db) == []


def test_the_window_holds_when_many_bests_were_refuted():
    scores = list(range(1, 13))
    db, calls = book(scores), []

    def check(obj):
        calls.append(obj["id"])
        good = obj["id"] < 2
        return {"valid": True, "key": f"k{obj['id']}", "score": scores[obj["id"]] + (0 if good else -1)}

    for revision in range(1, 5):
        got = exact.sweep(db, check, revision=revision)
    assert calls == list(range(11, 0, -1)) and got["best"]["key"] == "k1" and not got["owed"]
    assert exact.sweep(db, check, revision=9) == got and len(calls) == 11


def test_the_pass_stops_when_the_clock_is_out():
    db, calls = book([5, 9, 7]), []
    got = exact.sweep(db, checker(calls=calls), revision=1, remaining=lambda: 0.0)
    assert calls == [] and got["owed"] and got["best"] is None


def test_a_design_whose_class_became_sealed_is_not_named():
    db = book([5, 9, 7])
    assert exact.sweep(db, checker(), revision=1)["best"]["key"] == "k1"
    db.execute("UPDATE classes SET sealed=1 WHERE key='k1'")
    got = exact.summary(db)
    assert got["best"] is None and got["confirmed"] == 0 and got["owed"]
    assert exact.sweep(db, checker(), revision=2)["best"]["key"] == "k2"

@pytest.mark.parametrize("bad", ["false", 1, True, None, "true", []])
def test_malformed_reply_never_confirms(bad):
    row = dict(key="a", score=3)
    check = dict(valid=bad, key="a", score=3 if bad is not True else 3.5)
    assert exact.verdict(row, check)[0] == "refuted"
    assert exact.verdict(row, bad)[0] == "refuted"


def test_activation_requires_a_literal_declaration_and_protocol_six():
    task = type("Task", (), {"fast_reward": True})()
    for version in (2, 3, 4, 5):
        assert not exact.enabled(task, version)
    assert exact.enabled(task, 6)
    task.fast_reward = "false"
    assert not exact.enabled(task, 6)
    assert exact.verdict(dict(key="x", score="1/2"), dict(valid=True, key="x", score="2/3")) == ("confirmed", None)



@pytest.mark.parametrize("extra", [float("nan"), {1}])
def test_unserializable_evidence_cannot_be_confirmed(extra):
    assert exact.verdict(dict(key="x", score=3), dict(key="x", score=4, valid=True, extra=extra))[0] == "refuted"



def test_shortfall_remains_exact_for_rational_scores():
    db = book([1])
    summary = exact.sweep(db, lambda obj: dict(valid=True, key="k0", score="1/3"), revision=1)
    assert summary["largest_shortfall"] == "2/3"



def test_empty_class_key_cannot_be_qualified():
    assert exact.verdict(dict(key="", score=3), dict(key="", score=3, valid=True))[0] == "refuted"

def test_repeated_checks_contribute_to_median_without_overwriting_history(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path / "timings.db") as db:
        state = dict(exact_timing={"seconds": 1}, contract={"verifier": {"median_seconds_per_exact_check": 1}})
        for duration in [1, 2, 2, 100]:
            exact.record(db, dict(key="same", score=3), dict(score=4), "confirmed", None, duration, 1)
        assert exact.estimate_seconds(state, db) == 2
        assert db.execute("SELECT COUNT(*) FROM exact_checks").fetchone()[0] == 1
        state["contract"]["verifier"]["median_seconds_per_exact_check"] = 10
        assert exact.estimate_seconds(state, db) == 10


def test_time_limit_does_not_refute_an_unfinished_check():
    import subprocess
    db = book([9, 8])
    def expired(_):
        raise subprocess.TimeoutExpired("synthetic replay", 1)
    result = exact.sweep(db, expired, 1)
    assert result["owed"] and result["checked"] == result["refuted"] == 0
    assert exact.refuted_keys(db) == []
