"""Public occurrence ledger and predictable top-quarter yield diagnostics."""

import json
import math
import sqlite3
from contextlib import contextmanager
from fractions import Fraction

from agenticdd.contract import digest, encoded, score_value
from agenticdd.core import compact_ledger
from agenticdd.core.capture import wire
from agenticdd.core.compact_ledger import bind, figure_rows, insert_occurrence, pilot_counts, source_owner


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


_PRIVATE_SPLITS = ("holdout", "probe_holdout", "reference_pool", "validation_pool", "elite_reference")


def private_keys(data):
    return {r["key"] for split in _PRIVATE_SPLITS for r in data.get(split, []) if "key" in r}


def session_private_keys(db, *, public_owners_only=False):
    """Read only the private keys, including direct proposals without a class."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='session'").fetchone():
        return set()
    # Look up each private key in the class index. Reversing this join can
    # cause SQLite to parse the whole session once per public design.
    owners = (
        "CROSS JOIN classes c ON c.key=json_extract(r.value,'$.key') AND c.sealed=0 "
        if public_owners_only else ""
    )
    return {key for key, in db.execute(
        "SELECT DISTINCT json_extract(r.value,'$.key') FROM session s, json_each(s.state,'$.results.acquire') p "
        "CROSS JOIN json_each(p.value) r " + owners +
        "WHERE json_extract(s.state,'$.contract.discovery_protocol')=6 "
        "AND p.key IN (?,?,?,?,?) AND p.type='array' AND r.type='object'", _PRIVATE_SPLITS
    ) if key is not None}


class IneligibleCertificate(ValueError):
    def __init__(self):
        super().__init__("ineligible certificate in protocol 6 ledger")


def _identity(packet):
    return digest({k: v for k, v in packet.items() if k != "independent"})


def record_direct(db, packet):
    """Bind the submitted object to the public prefix without adding a training row."""
    db.execute("CREATE TABLE IF NOT EXISTS direct_origins (objkey TEXT PRIMARY KEY, "
               "prefix INTEGER NOT NULL, identity TEXT NOT NULL)")
    db.execute("INSERT OR IGNORE INTO direct_origins(objkey,prefix,identity) SELECT ?,COALESCE(MAX(id),0),? FROM occurrences",
               (packet["key"], _identity(packet)))


def direct_origin(db, key, packet=None):
    try:
        return _direct_origin(db, key, packet)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        # Missing or contradictory legacy evidence cannot establish public ownership.
        return False


def _direct_origin(db, key, packet):
    """Only a provably earlier direct submission can precede a private first draw."""
    if packet is None:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='certificates'").fetchone():
            return False
        stored = db.execute("SELECT packet FROM main.certificates WHERE objkey=?", (key,)).fetchone()
        if not stored:
            return False
        try:
            packet = json.loads(stored[0])
        except (ValueError, TypeError):
            return False
    if (not isinstance(packet, dict) or packet.get("key") != key or packet.get("stage") != "propose_design"
            or packet.get("occurrence", False) is not None or packet.get("design_origin") != "marvin"
            or packet.get("recipe") != "direct" or packet.get("object") != packet.get("raw_object")
            or packet.get("raw_valid") is not True):
        return False
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='occurrence_packets'").fetchone():
        # A compact reader never projects a private packet. Only the original
        # direct receipt can record the first later valid private owner.
        proof = db.execute(
            "SELECT d.identity FROM direct_origins d JOIN classes c ON c.key=d.objkey "
            "JOIN occurrences o ON o.id=c.row_id WHERE d.objkey=? AND c.sealed=1 AND o.sealed=1 "
            "AND d.first_private_id=o.id AND d.prefix<o.id", (key,)
        ).fetchone()
        return proof is not None and proof[0] == _identity(packet)
    owner = db.execute(
        "SELECT c.row_id, json_extract(o.row_json,'$.origin.block_revision') "
        "FROM classes c JOIN occurrences o ON o.id=c.row_id WHERE c.key=? AND c.sealed=1 AND o.sealed=1 "
        "AND json_extract(o.row_json,'$.key')=c.key AND json_extract(o.row_json,'$.valid')=1",
        (key,)).fetchone()
    if not owner:
        return False
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='direct_origins'").fetchone():
        proof = db.execute("SELECT prefix,identity FROM direct_origins WHERE objkey=?", (key,)).fetchone()
        if proof:
            return proof[0] < owner[0] and proof[1] == _identity(packet)
    # Older ledgers have no prefix receipt. Require corroborating chronology and
    # a matching successful proposal event, including its recorded reward.
    rev = packet.get("revision")
    if type(rev) is not int or type(owner[1]) is not int or not 0 < rev < owner[1]:
        return False
    event = db.execute("SELECT packet FROM events WHERE revision=?", (rev,)).fetchone()
    if not event:
        return False
    state = json.loads(db.execute("SELECT state FROM session WHERE id=1").fetchone()[0])
    action = json.loads(event[0])
    result = action.get("result", {})
    origin = packet.get("origin", {})
    check = packet.get("independent") or {}
    return (key in state.get("marvin_submitted_keys", ()) and rev <= state["revision"]
            and action.get("action") == "propose_design" and action.get("revision") == rev
            and result.get("valid") is True and result.get("added") is False and result.get("staged") is False
            and result.get("reason") in ("below the elite threshold", "marvin training fraction would exceed the cap")
            and result.get("source") == origin.get("source") and result.get("evaluation_reason") == origin.get("reason")
            and list(result.get("rewards", {}).values()) == [packet.get("score")]
            and packet.get("contract_sha256") == digest(state["contract"])
            and check.get("valid") is True and check.get("key") == key
            and score_value(check["score"]) >= score_value(packet["score"]) >= score_value(state["contract"]["target"]))


def require_public_key(db, key, private):
    owner = db.execute("SELECT sealed FROM classes WHERE key=?", (key,)).fetchone()
    if key in private or (owner and owner[0] and not direct_origin(db, key)):
        raise IneligibleCertificate()
    return owner


def check_certificate(db, key, private):
    """Check ownership before reading a historical packet or replaying its witness."""
    owner = require_public_key(db, key, private)
    # A direct proposal below the training threshold can still hit the target.
    # It has no occurrence. All other certificates must point at a public draw.
    try:
        stored, stage, oid, kind = db.execute(
            "SELECT json_extract(packet,'$.key'),json_extract(packet,'$.stage'),"
            "json_extract(packet,'$.occurrence'),json_type(packet,'$.occurrence') "
            "FROM main.certificates WHERE objkey=?", (key,)
        ).fetchone()
    except sqlite3.OperationalError as exc:
        raise IneligibleCertificate() from exc
    if stored != key:
        raise IneligibleCertificate()
    if stage == "propose_design" and kind == "null":
        if compact_ledger.bound(db):
            proof = db.execute(
                "SELECT d.identity,c.packet FROM direct_origins d "
                "JOIN main.certificates c ON c.objkey=d.objkey WHERE d.objkey=?", (key,)
            ).fetchone()
            if not proof or proof[0] != _identity(json.loads(proof[1])):
                raise IneligibleCertificate()
        return
    if not owner or kind != "integer" or type(oid) is not int or oid <= 0:
        raise IneligibleCertificate()
    public = db.execute(
        "SELECT row_json FROM occurrences WHERE id=? AND sealed=0", (oid,)
    ).fetchone()
    if not public:
        raise IneligibleCertificate()
    row = json.loads(public[0])
    if row.get("key") != key or row.get("sealed") is not False or row.get("valid") is not True:
        raise IneligibleCertificate()


@contextmanager
def certificate_reader(db, read_state):
    """Protect indexed reads on this disposable reader without shifting offsets.

    Filtering the table would let the same index designate another certificate.
    Check only when SQLite projects the packet, including for operator replay.
    """
    denied = None

    def eligible(key):
        nonlocal denied
        try:
            # The nested read observes the packet SELECT's SQLite snapshot.
            state = read_state(db)
            check_certificate(db, key, private_keys(state["results"].get("acquire", {})))
        except IneligibleCertificate as exc:
            denied = exc
            raise
        return 1

    db.create_function("certificate_eligible", 1, eligible)
    db.execute("""
        CREATE TEMP VIEW certificates AS
        SELECT id, objkey, CASE WHEN certificate_eligible(objkey) THEN packet END AS packet
        FROM main.certificates
    """)
    try:
        yield
    except sqlite3.OperationalError:
        # SQLite masks Python exceptions from scalar functions.
        if denied is not None:
            raise denied from None
        raise


def certificate_overview(db, state):
    """Keep the original positions even when a historical entry must be withheld."""
    if state["contract"].get("discovery_protocol") != 6:
        return [json.loads(p) for p, in db.execute("SELECT packet FROM certificates ORDER BY id")], set()
    private = None
    blocked, packets = set(), []
    for key, in db.execute("SELECT objkey FROM main.certificates ORDER BY id"):
        if private is None:
            private = private_keys(state["results"].get("acquire", {}))
        try:
            check_certificate(db, key, private)
        except IneligibleCertificate:
            blocked.add(key)
            packets.append({"error": "ineligible certificate"})
        else:
            packet, = db.execute("SELECT packet FROM main.certificates WHERE objkey=?", (key,)).fetchone()
            packets.append(json.loads(packet))
    return packets, blocked


def historical_exclusions(db, state, blocked=()):
    """Keys once visible in public rows that can no longer be published."""
    if state["contract"].get("discovery_protocol") != 6:
        return set()
    excluded = set(blocked)
    private = private_keys(state["results"].get("acquire", {}))
    if private:
        excluded.update(key for key, in db.execute(
            "SELECT c.key FROM json_each(?) p CROSS JOIN classes c ON c.key=p.value WHERE c.sealed=0",
            (json.dumps(sorted(private)),),
        ))
    excluded.update(key for key, in db.execute(
        "SELECT c.key FROM classes c JOIN occurrences o ON o.id=c.row_id WHERE c.sealed=1 AND o.sealed=0"
    ))
    key = ((state.get("exact") or {}).get("best") or {}).get("key")
    if key is not None:
        try:
            require_public_key(db, key, private)
        except IneligibleCertificate:
            excluded.add(key)
    return excluded


def public_filter(excluded):
    """Keep normal ledger queries on their original path."""
    if not excluded:
        return "", ()
    return (
        " AND COALESCE(json_extract(row_json,'$.key'),'') NOT IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(excluded)),),
    )


def initialize(db, *, storage=None):
    compact_ledger.initialize(db, storage=storage)
    db.executescript("""
      CREATE TABLE IF NOT EXISTS classes (key TEXT PRIMARY KEY, score REAL, row_id INTEGER, sealed INTEGER);
      CREATE INDEX IF NOT EXISTS rank ON classes(sealed,score DESC,key);
      CREATE TABLE IF NOT EXISTS cutoffs (singleton INTEGER PRIMARY KEY, score REAL, key TEXT);
      CREATE TABLE IF NOT EXISTS stage_best (stage TEXT PRIMARY KEY, score REAL NOT NULL, row_id INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS iterations (stage TEXT, revision INTEGER, idx INTEGER, packet BLOB, PRIMARY KEY(stage,revision,idx));
      CREATE TABLE IF NOT EXISTS charges (stage TEXT, recipe TEXT, wall REAL, cpu REAL, gpu REAL);
    """)


def cutoff(db, *, conflicts=None):
    if conflicts is None:
        conflicts = session_private_keys(db, public_owners_only=True)
    count = db.execute("SELECT COUNT(*) FROM classes WHERE sealed=0").fetchone()[0] - len(conflicts)
    if not count:
        return None
    offset = (count - 1) // 4
    if _needs_exact_rank(db) or conflicts:
        row = eligible(db, limit=offset + 1, conflicts=conflicts)[offset]
        return row["score"], row["key"]
    return db.execute(
        "SELECT score,key FROM classes WHERE sealed=0 ORDER BY score DESC,key LIMIT 1 OFFSET ?",
        (offset,),
    ).fetchone()


def append(db, row, *, batch_start=False, conflicts=None, storage=None):
    if batch_start:
        boundary = cutoff(db, conflicts=conflicts)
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
    cur = insert_occurrence(db, row, admitted, stored, storage)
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
        if storage and row["sealed"]:
            db.execute("UPDATE direct_origins SET first_private_id=? "
                       "WHERE objkey=? AND first_private_id IS NULL", (cur.lastrowid, key))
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


def eligible(db, limit=None, *, occurrences=False, conflicts=None):
    compact = compact_ledger.bound(db)
    columns = "o.row_json,o.id,c.key" if compact else "o.row_json,o.id"
    query = f"SELECT {columns} FROM classes c JOIN occurrences o ON o.id=c.row_id WHERE c.sealed=0"
    if compact:
        query += " AND o.sealed=0"
    if conflicts is None:
        conflicts = session_private_keys(db, public_owners_only=True)
    params = ()
    if conflicts:
        query += " AND c.key NOT IN (SELECT value FROM json_each(?))"
        params = (json.dumps(sorted(conflicts)),)
    query += " ORDER BY c.score DESC,c.key"
    exact = _needs_exact_rank(db)
    rows = (
        db.execute(query, params) if exact or limit is None
        else db.execute(query + " LIMIT ?", (*params, limit))
    )
    result = []
    for item in rows:
        row = json.loads(item[0])
        if compact and (row["key"] != item[2] or row["valid"] is not True or row["sealed"] is not False):
            raise ValueError("compact class and representative disagree")
        public = {k: row[k] for k in ("key", "score", "object", "valid")}
        if occurrences:
            public["_occurrence"] = item[1]
        result.append(public)
    if exact:
        result.sort(key=lambda row: (-score_value(row["score"]), row["key"]))
        return result[:limit]
    return result


def representatives(db, saved, eligible_rows, barred):
    """Recover only eligible public occurrences at the original class score."""
    ids = saved.get("representatives", {})
    scores = {r["key"]: r["score"] for r in eligible_rows if r["key"] in ids}
    result = {}
    for key, oid in ids.items():
        if type(oid) is not int or not 0 < oid < 2**63 or key in barred or key not in scores:
            continue
        item = db.execute("SELECT row_json FROM occurrences WHERE id=? AND sealed=0", (oid,)).fetchone()
        if not item:
            continue
        row = json.loads(item[0])
        if (row["key"] == key and row["valid"] is True and not row["sealed"]
                and score_value(row["score"]) == score_value(scores[key])):
            result[key] = dict(key=key, object=row["object"], score=row["score"], valid=True, _occurrence=oid)
    return result


def _interval(mean, n, alpha):
    # Hoeffding for bounded conditional observations, union bound over all looks.
    an = alpha * 6 / (math.pi**2 * n * n)
    radius = math.sqrt(math.log(2 / an) / (2 * n))
    return [max(0.0, mean - radius), min(1.0, mean + radius)]


def yields(db, bounds, k, *, excluded=()):
    extra, params = public_filter(excluded)
    streams = {}
    lo, hi = map(score_value, bounds) if bounds is not None else (None, None)
    for stage, recipe, hit, score, row_id in db.execute(
        "SELECT stage,recipe,admitted,score,id FROM occurrences WHERE sealed=0" + extra + " ORDER BY id", params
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
    # Earlier campaigns may have pooled multiple laws under one charge key.
    # Never allocate those seconds between arms retrospectively.
    laws = {}
    for stage, recipe, law, count in db.execute(
        "SELECT DISTINCT stage,recipe,json_extract(row_json,'$.origin.corruption'),"
        "json_extract(row_json,'$.origin.corruption_count') FROM occurrences "
        "WHERE sealed=0 AND stage IN ('live','trial','group_probe','capture','move_trial','screen')" + extra, params
    ):
        laws.setdefault((stage, recipe), set()).add((law or "bernoulli", count))
    results = []
    for i, ((stage, recipe), record) in enumerate(streams.items(), 1):
        identities = laws.get((stage, recipe), set())
        if len(identities) > 1:
            record["corruption"] = "mixed"
        elif identities:
            law, count = next(iter(identities))
            if law == "exact-count":
                record.update(corruption=law, corruption_count=count)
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


def best_by_stage(db, private=None):
    def public(row):
        if private is None:
            return True
        owner = db.execute("SELECT sealed FROM classes WHERE key=?", (row["key"],)).fetchone()
        return row["key"] not in private and owner == (0,)

    has_cache = db.execute("SELECT 1 FROM sqlite_master WHERE name='stage_best'").fetchone()
    rounded = has_cache and db.execute(
        "SELECT 1 FROM stage_best WHERE typeof(score)='real' AND abs(score)>=? LIMIT 1",
        (_FLOAT_INTEGER_LIMIT,),
    ).fetchone()
    if has_cache and not rounded:
        cached = {
            stage: {k: row[k] for k in ("score", "key", "object", "recipe", "origin")}
            for stage, packet in db.execute(
                "SELECT b.stage,o.row_json FROM stage_best b JOIN occurrences o ON o.id=b.row_id WHERE o.sealed=0"
            )
            for row in (json.loads(packet),)
        }
        if all(public(row) for row in cached.values()):
            return cached
    values = {}
    for stage, packet in db.execute(
        "SELECT stage,row_json FROM occurrences WHERE sealed=0 ORDER BY id"
    ):
        row = json.loads(packet)
        if row["valid"] and public(row) and (
            stage not in values or score_value(row["score"]) > score_value(values[stage]["score"])
        ):
            values[stage] = {
                k: row[k] for k in ("score", "key", "object", "recipe", "origin")
            }
    return values


def capture_verdict(db, settings):
    """Bind the verdict to the immutable packet, even across intervening tool calls."""
    row = db.execute(
        "SELECT packet FROM events WHERE action='capture' ORDER BY revision DESC LIMIT 1"
    ).fetchone()
    result = json.loads(row[0])["result"] if row else {}
    if result.get("panel_id") != settings["panel_id"]:
        raise ValueError("the latest purchased panel does not match the verdict")
    return dict(complete=True, evidence=result["evidence"], **settings)


def capture_records(db):
    """One public record per purchase, including interrupted attempts and later verdicts."""
    records = {}
    for (packet,) in db.execute(
        "SELECT packet FROM events WHERE action IN ('capture','capture_verdict','recover') "
        "ORDER BY revision"
    ):
        event = json.loads(packet)
        result = event.get("result", event)
        if "capture_allocation" in result:
            purchase = result["capture_allocation"]
            record = dict(purchase, revision=event.get("revision"))
            if "evidence" in result:
                record.update(panel_id=result["panel_id"], evidence=result["evidence"])
            else:
                record.update(interrupted=True, reason=result.get("reason"))
            records[purchase["attempt"]] = record
        elif event.get("action") == "capture_verdict" and result.get("complete"):
            record = records[result["evidence"]["attempt"]]
            record.update(verdict=result["verdict"], reason=result["reason"],
                          verdict_revision=event["revision"])
    return list(records.values())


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
