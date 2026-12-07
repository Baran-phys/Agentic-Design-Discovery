"""Public occurrence ledger and predictable top-quarter yield diagnostics."""

import json
import math
from fractions import Fraction

from agenticdd.contract import encoded, score_value
from agenticdd.core.capture import wire


# The pre-release ledger has REAL affinity. Every integer strictly inside this
# range survives a round trip.
_FLOAT_INTEGER_LIMIT = 2**53


def _storage(score):
    if score.denominator == 1 and abs(score) < _FLOAT_INTEGER_LIMIT:
        return int(score)
    # SQLite leaves a slash-containing string untouched, even with REAL affinity.
    return f"{score.numerator}/{score.denominator}"


def _stored_value(db, score, row_id):
    if isinstance(score, str):
        return Fraction(score)
    if abs(score) < _FLOAT_INTEGER_LIMIT:
        return int(score)
    # A previous runtime may have rounded a large score in the index. The
    # original verifier value is still present in the immutable occurrence.
    (packet,) = db.execute(
        "SELECT row_json FROM occurrences WHERE id=?", (row_id,)
    ).fetchone()
    return score_value(json.loads(packet)["score"])


def _needs_exact_rank(db):
    # Two indexed probes. SQLite orders TEXT above all numeric values.
    return db.execute(
        "SELECT EXISTS(SELECT 1 FROM classes WHERE sealed=0 AND score>=?) "
        "OR EXISTS(SELECT 1 FROM classes WHERE sealed=0 AND score<=?)",
        (_FLOAT_INTEGER_LIMIT, -_FLOAT_INTEGER_LIMIT),
    ).fetchone()[0]


def initialize(db):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS occurrences (
        id INTEGER PRIMARY KEY, stage TEXT NOT NULL, recipe TEXT NOT NULL, sealed INTEGER NOT NULL,
        admitted INTEGER NOT NULL, score REAL NOT NULL, row_json BLOB NOT NULL);
      CREATE TABLE IF NOT EXISTS classes (key TEXT PRIMARY KEY, score REAL, row_id INTEGER, sealed INTEGER);
      CREATE INDEX IF NOT EXISTS rank ON classes(sealed,score DESC,key);
      CREATE TABLE IF NOT EXISTS cutoffs (singleton INTEGER PRIMARY KEY, score REAL, key TEXT);
      CREATE TABLE IF NOT EXISTS stage_best (stage TEXT PRIMARY KEY, score REAL NOT NULL, row_id INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS iterations (stage TEXT, revision INTEGER, idx INTEGER, packet BLOB, PRIMARY KEY(stage,revision,idx));
      CREATE TABLE IF NOT EXISTS charges (stage TEXT, recipe TEXT, wall REAL, cpu REAL, gpu REAL);
    """)


def cutoff(db):
    count = db.execute("SELECT COUNT(*) FROM classes WHERE sealed=0").fetchone()[0]
    if not count:
        return None
    offset = (count - 1) // 4
    if _needs_exact_rank(db):
        row = eligible(db)[offset]
        return row["score"], row["key"]
    return db.execute(
        "SELECT score,key FROM classes WHERE sealed=0 ORDER BY score DESC,key LIMIT 1 OFFSET ?",
        (offset,),
    ).fetchone()


def append(db, row, *, batch_start=False):
    if batch_start:
        boundary = cutoff(db)
        db.execute(
            "INSERT OR REPLACE INTO cutoffs VALUES(1,?,?)",
            (_storage(Fraction(boundary[0])), boundary[1]) if boundary else (None, None),
        )
    boundary = db.execute("SELECT score,key FROM cutoffs WHERE singleton=1").fetchone()
    key, score = row["key"], score_value(row["score"])
    stored = _storage(score)
    bound, tie_key = boundary or (None, None)
    if isinstance(bound, str):
        bound = Fraction(bound)
    elif bound is not None and abs(bound) >= _FLOAT_INTEGER_LIMIT:
        (row_id,) = db.execute(
            "SELECT row_id FROM classes WHERE key=?", (tie_key,)
        ).fetchone()
        bound = _stored_value(db, bound, row_id)
    old = (
        db.execute("SELECT sealed FROM classes WHERE key=?", (key,)).fetchone()
        if key
        else None
    )
    row["sealed"] = bool(row["sealed"] or (old and old[0]))
    admitted = bool(
        row["valid"]
        and not row["sealed"]
        and not old
        and (
            bound is None or score > bound or (score == bound and key <= tie_key)
        )
    )
    cur = db.execute(
        "INSERT INTO occurrences(stage,recipe,sealed,admitted,score,row_json) VALUES(?,?,?,?,?,?)",
        (row["stage"], row["recipe"], row["sealed"], admitted, stored, encoded(row)),
    )
    if row["valid"] and not row["sealed"]:
        previous = _previous_best(db, row["stage"])
        if previous is None or score > previous:
            db.execute(
                "INSERT OR REPLACE INTO stage_best VALUES(?,?,?)",
                (row["stage"], stored, cur.lastrowid),
            )
    if row["valid"] and not old:
        db.execute(
            "INSERT INTO classes VALUES(?,?,?,?)",
            (key, stored, cur.lastrowid, row["sealed"]),
        )
    return cur.lastrowid


def _previous_best(db, stage):
    previous = db.execute(
        "SELECT score,row_id FROM stage_best WHERE stage=?", (stage,)
    ).fetchone()
    if previous is None:
        return None
    stored, row_id = previous
    if not isinstance(stored, float) or abs(stored) < _FLOAT_INTEGER_LIMIT:
        return _stored_value(db, stored, row_id)
    # An old rounded maximum may represent several distinct verifier scores.
    # Repair this stage once, preserving the first occurrence of an exact tie.
    rows = db.execute(
        "SELECT id,row_json FROM occurrences WHERE stage=? AND score=? AND sealed=0 "
        "ORDER BY id", (stage, stored),
    )
    best, first = max(
        ((score_value(row["score"]), -i) for i, packet in rows
         for row in (json.loads(packet),) if row["valid"])
    )
    db.execute(
        "UPDATE stage_best SET score=?,row_id=? WHERE stage=?", (_storage(best), -first, stage)
    )
    return best


def eligible(db, limit=None):
    query = (
        "SELECT o.row_json FROM classes c JOIN occurrences o ON o.id=c.row_id "
        "WHERE c.sealed=0 ORDER BY c.score DESC,c.key"
    )
    exact = _needs_exact_rank(db)
    rows = (
        db.execute(query) if exact or limit is None
        else db.execute(query + " LIMIT ?", (limit,))
    )
    result = [
        {k: row[k] for k in ("key", "score", "object", "valid")}
        for (packet,) in rows
        for row in (json.loads(packet),)
    ]
    if exact:
        result.sort(key=lambda row: (-score_value(row["score"]), row["key"]))
        return result[:limit]
    return result


def _interval(mean, n, alpha):
    # Hoeffding for bounded conditional observations, union bound over all looks.
    an = alpha * 6 / (math.pi**2 * n * n)
    radius = math.sqrt(math.log(2 / an) / (2 * n))
    return [max(0.0, mean - radius), min(1.0, mean + radius)]


def yields(db, bounds, k):
    streams = {}
    lo, hi = map(score_value, bounds) if bounds is not None else (None, None)
    for stage, recipe, hit, score, row_id in db.execute(
        "SELECT stage,recipe,admitted,score,id FROM occurrences WHERE sealed=0 ORDER BY id"
    ):
        stream = streams.setdefault(
            (stage, recipe),
            dict(draws=0, top_entries=0, complete_blocks=0, block=[], maxima=0),
        )
        stream["draws"] += 1
        stream["top_entries"] += hit
        stream["block"].append(_stored_value(db, score, row_id))
        if len(stream["block"]) == k:
            stream["maxima"] += max(stream["block"])
            stream["complete_blocks"] += 1
            stream["block"].clear()
    charges = {
        (s, r): (w, c, g)
        for s, r, w, c, g in db.execute(
            "SELECT stage,recipe,SUM(wall),SUM(cpu),SUM(gpu) FROM charges GROUP BY stage,recipe"
        )
    }
    results = []
    for i, ((stage, recipe), record) in enumerate(streams.items(), 1):
        alpha = 0.05 / (2 * i * (i + 1))
        n, m = record["draws"], record["complete_blocks"]
        rate = record["top_entries"] / n
        record["partial_block_draws"] = len(record.pop("block"))
        total = record.pop("maxima")
        best = Fraction(total, m) if m else None
        interval = (
            _interval((best - lo) / (hi - lo), m, alpha)
            if m and bounds is not None
            else None
        )
        wall, cpu, gpu = charges.get((stage, recipe), (0.0, 0.0, 0.0))
        results.append(
            dict(
                **record,
                stage=stage,
                recipe=recipe,
                seconds=wall,
                cpu_seconds=cpu,
                gpu_seconds=gpu,
                top_fraction=rate,
                top_entries_per_second=record["top_entries"] / wall if wall else None,
                yield_cs=_interval(rate, n, alpha),
                best_of_k=wire(best) if m else None,
                k=k,
                best_of_k_cs=[_interval_endpoint(lo, hi, x) for x in interval]
                if interval
                else None,
            )
        )
    for (stage, recipe), (wall, cpu, gpu) in charges.items():
        if (stage, recipe) not in streams:
            results.append(
                dict(
                    stage=stage,
                    recipe=recipe,
                    draws=0,
                    top_entries=0,
                    seconds=wall,
                    cpu_seconds=cpu,
                    gpu_seconds=gpu,
                    top_fraction=None,
                    top_entries_per_second=0.0 if wall else None,
                    k=k,
                    best_of_k=None,
                    complete_blocks=0,
                    partial_block_draws=0,
                    yield_cs=None,
                    best_of_k_cs=None,
                )
            )
    return results


def _interval_endpoint(lo, hi, unit):
    if unit == 0:
        return wire(lo)
    if unit == 1:
        return wire(hi)
    estimate = lo + Fraction(unit) * (hi - lo)
    try:
        rounded = float(estimate)
    except OverflowError:
        return wire(estimate)
    return rounded if lo <= rounded <= hi else wire(estimate)


def best_by_stage(db):
    has_cache = db.execute("SELECT 1 FROM sqlite_master WHERE name='stage_best'").fetchone()
    rounded = has_cache and db.execute(
        "SELECT 1 FROM stage_best WHERE typeof(score)='real' AND abs(score)>=? LIMIT 1",
        (_FLOAT_INTEGER_LIMIT,),
    ).fetchone()
    if has_cache and not rounded:
        return {
            stage: {k: row[k] for k in ("score", "key", "object", "recipe", "origin")}
            for stage, packet in db.execute(
                "SELECT b.stage,o.row_json FROM stage_best b JOIN occurrences o ON o.id=b.row_id"
            )
            for row in (json.loads(packet),)
        }
    values = {}
    for stage, packet in db.execute(
        "SELECT stage,row_json FROM occurrences WHERE sealed=0 ORDER BY id"
    ):
        row = json.loads(packet)
        if row["valid"] and (
            stage not in values or score_value(row["score"]) > score_value(values[stage]["score"])
        ):
            values[stage] = {
                k: row[k] for k in ("score", "key", "object", "recipe", "origin")
            }
    return values


def record_iterations(db, stage, revision, metrics):
    db.executemany(
        "INSERT INTO iterations VALUES(?,?,?,?)",
        [(stage, revision, i, encoded(row)) for i, row in enumerate(metrics)],
    )


def iteration_page(db, stage, offset, limit):
    if (
        stage not in ("live", "trial")
        or type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 1024
    ):
        raise ValueError("invalid iteration page")
    return [
        json.loads(row[0])
        for row in db.execute(
            "SELECT packet FROM iterations WHERE stage=? ORDER BY revision,idx LIMIT ? OFFSET ?",
            (stage, limit, offset),
        )
    ]
