"""Exact checks for a problem that declares a fast reward.

The search uses a cautious reward. The backend checks target candidates, leading
public designs after completed actions and the final results under the campaign
clock. Confirmation requires literal validity, the same class and a checked value
at least as large as the fast reward.
"""

import json
import math
import sqlite3
import statistics
import subprocess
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


def estimate_seconds(state, db):
    """Use completed timings only. The old verdict table stored per-class maxima."""
    initial = state["contract"]["verifier"].get("median_seconds_per_exact_check")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='exact_durations'").fetchone():
        samples = [v for v, in db.execute("SELECT seconds FROM exact_durations")]
        if samples:
            return max(initial or 0, statistics.median(samples))
    return initial if initial is not None else state.get("exact_timing", {}).get("seconds")


def refresh(state, db):
    from agenticdd.core.runtime import TERMINAL

    timing = state["exact_timing"]
    first = timing["seconds"] is None or timing.get("admission_pending")
    wall = state["contract"]["budget"]["wall_seconds"]
    seconds = estimate_seconds(state, db)
    timing.update(seconds=seconds, capacity=reserve(wall, seconds)[1])
    if first and seconds is not None and state["phase"] == "interrupted":
        timing["admission_pending"] = True
    if first and seconds is not None and state["phase"] not in TERMINAL:
        timing.pop("admission_pending", None)
        measured, = db.execute("SELECT seconds FROM exact_durations ORDER BY rowid LIMIT 1").fetchone()
        count = reserve(wall, measured)[1]
        if count < REPORTED:
            state.update(phase="budget_review", stop_reason=capacity_reason(count))
            return False
    return True


def minimum_check_clock(seconds, checks=REPORTED):
    return math.ceil(RESERVE_FACTOR * checks * Fraction(str(seconds or 0)) / Fraction(str(RESERVE_CAP)))


def minimum_wall(profile, seconds, before, post, *, admission_seconds=None):
    """Solve both clock constraints with the capped extra reserve, pricing admission separately."""
    price = RESERVE_FACTOR * (seconds or 0)
    required = minimum_check_clock(admission_seconds)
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
    except subprocess.TimeoutExpired:
        raise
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
    db.execute("CREATE TABLE IF NOT EXISTS exact_durations(seconds REAL NOT NULL)")
    db.execute("INSERT INTO exact_durations VALUES (?)", (seconds,))
    exact = check["score"] if outcome == "confirmed" or reason == "lower" else None
    db.execute(
        "INSERT INTO exact_checks VALUES(?,?,?,?,?,?,?) ON CONFLICT(objkey) DO UPDATE SET "
        "fast=excluded.fast, exact=excluded.exact, verdict=excluded.verdict, reason=excluded.reason, "
        "seconds=MAX(seconds,excluded.seconds), revision=excluded.revision",
        (row["key"], json.dumps(row["score"]), json.dumps(exact), outcome, reason, seconds, revision),
    )


def affordable(state, db, remaining):
    if remaining is None:
        return True
    estimate = estimate_seconds(state, db) if state else None
    left = remaining()
    return left > 0 and left >= (estimate or 0)


def sweep(db, check, revision, *, limit=CHECKS_PER_ACTION, wanted=1, remaining=None, commit_each=False,
          final_wall=None, state=None):
    """Use one shared limit for deferred targets and leading public designs."""
    from agenticdd.core import certificates

    _table(db)
    known = dict(db.execute("SELECT objkey, verdict FROM exact_checks"))
    claims = certificates.pending(db)
    queued = {row["key"] for row in claims}
    made = confirmed = 0

    def execute(row, claim):
        nonlocal made, limit
        if made >= limit or not affordable(state, db, remaining):
            return False
        try:
            evidence = evaluate(row, check)
        except subprocess.TimeoutExpired:
            return False
        if claim:
            certificates.settle(db, row, evidence)
        else:
            record(db, row, *evidence, revision)
        if commit_each:
            db.commit()
        made += 1
        known[row["key"]] = evidence[1]
        if final_wall is not None:
            seconds = estimate_seconds(state, db) if state else evidence[3]
            limit = min(limit, reserve(final_wall, seconds)[1])
        return True

    if final_wall is not None:
        for candidate in claims:
            if not execute(candidate, True):
                return summary(db, wanted)
        queued.clear()
    # Ordinary passes leave deferred targets to the protected final pass.
    for row in ledger.eligible(db, limit=len(known) + limit + wanted + len(queued)):
        if confirmed >= wanted:
            break
        if row["key"] in queued:
            continue
        if row["key"] not in known and not execute(row, False):
            break
        confirmed += known[row["key"]] == "confirmed"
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
    return any(key in private or (sealed and not ledger.direct_origin(db, key)) for key, sealed in db.execute(
        "SELECT e.objkey,c.sealed FROM exact_checks e LEFT JOIN classes c ON c.key=e.objkey"
    ))


def reconcile(state, db, *, excluded=None):
    """Refresh from committed public evidence without starting checks or charging."""
    from agenticdd.core.runtime import TERMINAL

    if state["phase"] == "interrupted" or state["exact_timing"].get("admission_pending"):
        refresh(state, db)
    if excluded is None:
        _, blocked = ledger.certificate_overview(db, state)
        excluded = ledger.historical_exclusions(db, state, blocked)
    state["refuted_keys"] = refuted_keys(db)
    state["exact"] = summary(db, REPORTED if state["phase"] in TERMINAL else 1, excluded=excluded)


def summary(db, wanted=1, *, excluded=()):
    from agenticdd.core import certificates

    # Only the independently established public origin may survive a later private draw.
    rows = db.execute(
        "SELECT e.objkey, e.fast, e.exact, e.verdict, e.reason, c.sealed FROM exact_checks e "
        "LEFT JOIN classes c ON c.key=e.objkey"
    ).fetchall() if _exists(db) else []
    private = ledger.session_private_keys(db).union(excluded)
    rows = [row[:-1] for row in rows if row[0] not in private
            and (not row[-1] or ledger.direct_origin(db, row[0]))]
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
        owed=bool(certificates.pending(db)) or _owed(db, {key: v for key, _, _, v, _ in rows}, wanted, excluded),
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
