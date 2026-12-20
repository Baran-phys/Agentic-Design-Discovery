"""Exact checks for a problem that declares a fast reward.

The search uses a cautious reward. The backend checks target candidates, leading
public designs after completed actions and the final results under the campaign
clock. Confirmation requires literal validity, the same class and a checked value
at least as large as the fast reward.
"""

import json
import math
import sqlite3
import time
from contextlib import closing
from fractions import Fraction
from pathlib import Path

from agenticdd.contract import encoded, score_value
from agenticdd.core import ledger

CHECKS_PER_ACTION = 3
CHECKS_AT_REPORT = 16
REPORTED = 5
RESERVE_FACTOR = 2
RESERVE_CAP = 0.10


def reserve(wall, seconds):
    """Additional protected seconds and affordable new checks. None means unmeasured."""
    if seconds is None:
        return 0, None
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid seconds per exact check")
    price = RESERVE_FACTOR * Fraction(str(seconds))
    cap = Fraction(str(RESERVE_CAP)) * Fraction(str(wall))
    if price * CHECKS_AT_REPORT <= cap:
        return float(price * CHECKS_AT_REPORT), CHECKS_AT_REPORT
    return float(cap), cap // price


def capacity_reason(count):
    return f"Only {count} final exact checks fit in the reserve, fewer than {REPORTED}. Increase the campaign clock."


def timing(contract):
    seconds = contract["verifier"].get("median_seconds_per_exact_check")
    _, count = reserve(contract["budget"]["wall_seconds"], seconds)
    if count is not None and count < REPORTED:
        raise ValueError(capacity_reason(count))
    return dict(seconds=seconds, capacity=count)


def slowest(state, db):
    seconds = state["exact_timing"]["seconds"]
    if _exists(db):
        high, = db.execute("SELECT MAX(seconds) FROM exact_checks").fetchone()
        if high is not None:
            seconds = max(seconds or 0, high)
    return seconds


def refresh(state, db):
    seconds = slowest(state, db)
    _, count = reserve(state["contract"]["budget"]["wall_seconds"], seconds)
    state["exact_timing"].update(seconds=seconds, capacity=count)
    if count is not None and count < REPORTED:
        state.update(phase="budget_review", stop_reason=capacity_reason(count))
        return False
    return True


def minimum_check_clock(seconds, checks=REPORTED):
    return math.ceil(RESERVE_FACTOR * checks * Fraction(str(seconds or 0)) / Fraction(str(RESERVE_CAP)))


def minimum_wall(profile, seconds, before, post):
    """Solve both clock constraints with the capped extra reserve, including five checks."""
    price = RESERVE_FACTOR * (seconds or 0)
    required = minimum_check_clock(seconds)
    for cost, protected in ((before + post, 0), (before, profile["post_share_min"])):
        for fixed, share in ((profile["reserve_min_seconds"], 0), (0, profile["reserve_share"])):
            available = 1 - protected - share
            # The smaller of the two prices applies. Either inequality suffices.
            uncapped = (cost + fixed + price * CHECKS_AT_REPORT) / available
            capped = (cost + fixed) / (available - RESERVE_CAP) if available > RESERVE_CAP else math.inf
            required = max(required, min(uncapped, capped))
    return required


def enabled(task, protocol):
    return protocol == 6 and getattr(task, "fast_reward", False) is True


def _exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='exact_checks'").fetchone() is not None


def _table(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS exact_checks(objkey TEXT PRIMARY KEY, fast TEXT, exact TEXT, "
        "verdict TEXT NOT NULL, reason TEXT, seconds REAL, revision INTEGER)"
    )


def verdict(row, check):
    if not isinstance(check, dict) or check.get("valid") is not True:
        return "refuted", "invalid"
    if not isinstance(row.get("key"), str) or not row["key"] or check.get("key") != row["key"]:
        return "refuted", "key"
    try:
        encoded(check)
        if score_value(check.get("score")) < score_value(row.get("score")):
            return "refuted", "lower"
    except (ValueError, TypeError, RecursionError, OverflowError):
        return "refuted", "score"
    return "confirmed", None


def evaluate(row, replay):
    started = time.perf_counter()
    try:
        answer = replay(row["object"])
        outcome, reason = verdict(row, answer)
    except Exception as error:
        answer, outcome = None, "refuted"
        reason = f"error: {type(error).__name__}: {error}"[:300]
    return answer, outcome, reason, time.perf_counter() - started


def stored(db, packet, key, contract):
    """Cross-check a fast certificate against the committed check without replay."""
    check = packet.get("independent")
    if not _exists(db) or verdict(packet, check)[0] != "confirmed":
        return False
    if key != packet["key"] or score_value(packet["score"]) < score_value(contract["target"]):
        return False
    row = db.execute(
        "SELECT fast, exact FROM exact_checks WHERE objkey=? AND verdict='confirmed'",
        (packet["key"],),
    ).fetchone()
    return bool(row and json.loads(row[0]) == packet["score"] and json.loads(row[1]) == check["score"])


def public_summary(status):
    result = {k: status[k] for k in ("checked", "confirmed", "refuted", "largest_shortfall", "owed") if k in status}
    best = status.get("best")
    result["best"] = {k: best[k] for k in ("fast", "exact")} if best else None
    return result


def record(db, row, check, outcome, reason, seconds, revision):
    _table(db)
    exact = check["score"] if outcome == "confirmed" or reason == "lower" else None
    db.execute(
        "INSERT INTO exact_checks VALUES(?,?,?,?,?,?,?) ON CONFLICT(objkey) DO UPDATE SET "
        "fast=excluded.fast, exact=excluded.exact, verdict=excluded.verdict, reason=excluded.reason, "
        "seconds=MAX(seconds,excluded.seconds), revision=excluded.revision",
        (row["key"], json.dumps(row["score"]), json.dumps(exact), outcome, reason, seconds, revision),
    )


def sweep(db, check, revision, *, limit=CHECKS_PER_ACTION, wanted=1, remaining=None, commit_each=False, final_wall=None):
    """Check public designs, best first, until `wanted` are confirmed or `limit` checks were run.

    `remaining` returns the seconds left on the clock; no check starts once it is used up.
    """
    _table(db)
    known = dict(db.execute("SELECT objkey, verdict FROM exact_checks"))
    made = confirmed = 0
    for row in ledger.eligible(db, limit=len(known) + limit + wanted):
        if confirmed >= wanted:
            break
        outcome = known.get(row["key"])
        if outcome is None:
            if made >= limit or (remaining is not None and remaining() <= 0):
                break
            answer, outcome, reason, seconds = evaluate(row, check)
            record(db, row, answer, outcome, reason, seconds, revision)
            if commit_each:
                db.commit()
            made += 1
            if final_wall is not None:
                # A slow check can lower the affordable total, including the checks already made.
                limit = min(limit, reserve(final_wall, seconds)[1])
        confirmed += outcome == "confirmed"
    return summary(db, wanted)


def _owed(db, known, wanted, excluded):
    confirmed = 0
    for row in ledger.eligible(db, limit=len(known) + wanted + len(excluded)):
        if row["key"] in excluded:
            continue
        if confirmed >= wanted:
            return False
        outcome = known.get(row["key"])
        if outcome is None:
            return True
        confirmed += outcome == "confirmed"
    return False


def _number(value):
    return int(value) if value == int(value) else str(value)


def needs_redaction(db, private):
    """Check the small set of committed verdicts without reranking all designs."""
    return any(key in private or sealed for key, sealed in db.execute(
        "SELECT e.objkey,c.sealed FROM exact_checks e LEFT JOIN classes c ON c.key=e.objkey"
    ))


def summary(db, wanted=1, *, excluded=()):
    if not _exists(db):
        _table(db)
    # A design whose class was sealed after its check is never named.
    rows = db.execute(
        "SELECT e.objkey, e.fast, e.exact, e.verdict, e.reason FROM exact_checks e "
        "LEFT JOIN classes c ON c.key=e.objkey WHERE COALESCE(c.sealed,0)=0"
    ).fetchall()
    private = ledger.session_private_keys(db).union(excluded)
    rows = [row for row in rows if row[0] not in private]
    confirmed = [(score_value(json.loads(exact)), key, fast, exact) for key, fast, exact, v, _ in rows if v == "confirmed"]
    best = min(confirmed, key=lambda item: (-item[0], item[1])) if confirmed else None
    short = [score_value(json.loads(fast)) - score_value(json.loads(exact))
             for _, fast, exact, v, reason in rows if v == "refuted" and reason == "lower"]
    return dict(
        checked=len(rows),
        confirmed=len(confirmed),
        refuted=len(rows) - len(confirmed),
        best=dict(key=best[1], fast=json.loads(best[2]), exact=json.loads(best[3])) if best else None,
        largest_shortfall=_number(max(short, default=0)),
        owed=_owed(db, {key: v for key, _, _, v, _ in rows}, wanted, excluded),
    )


def known(db, key):
    """The recorded verdict of a design, or None."""
    if not _exists(db):
        return None
    row = db.execute("SELECT verdict FROM exact_checks WHERE objkey=?", (key,)).fetchone()
    return row[0] if row else None


def refuted_keys(db):
    if not _exists(db):
        return []
    return [key for key, in db.execute("SELECT objkey FROM exact_checks WHERE verdict='refuted' ORDER BY objkey")]


def refuted_keys_of(root):
    from agenticdd.core.runtime import DATABASE

    with closing(sqlite3.connect(f"file:{Path(root) / DATABASE}?mode=ro", uri=True)) as db:
        return refuted_keys(db)
