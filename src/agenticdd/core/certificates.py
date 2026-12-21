"""Private, durable target claims for protocol 6 fast rewards."""

import json
import subprocess

from agenticdd.contract import digest, encoded, score_value
from agenticdd.core import exact, ledger


def _eligible(db, state, candidate):
    key = candidate["key"]
    contract = state["contract"]
    if (contract.get("discovery_protocol") != 6 or state["mode"] == "rehearsal"
            or candidate["contract_sha256"] != digest(contract)
            or score_value(candidate["score"]) < score_value(contract["target"])
            or key in ledger.private_keys(state["results"].get("acquire", {}))
            or exact.known(db, key) == "refuted"
            or db.execute("SELECT 1 FROM main.certificates WHERE objkey=?", (key,)).fetchone()):
        return False
    oid = candidate["occurrence"]
    if oid is None:
        proof = db.execute("SELECT identity FROM direct_origins WHERE objkey=?", (key,)).fetchone()
        owner = db.execute("SELECT sealed FROM classes WHERE key=?", (key,)).fetchone()
        return (candidate["stage"] == "propose_design" and proof is not None
                and proof[0] == ledger._identity(candidate)
                and (not owner or not owner[0] or ledger.direct_origin(db, key, candidate)))
    occurrence = db.execute(
        "SELECT o.row_json FROM occurrences o JOIN classes c ON c.key=? "
        "WHERE o.id=? AND o.sealed=0 AND c.sealed=0", (key, oid)).fetchone()
    if not occurrence:
        return False
    row = json.loads(occurrence[0])
    return (row.get("valid") is True and row.get("sealed") is False
            and all(row.get(k) == candidate[k] for k in ("key", "score", "stage", "raw_object")))


def defer(db, candidate):
    """The caller commits the original replay fields with the candidate."""
    from agenticdd.core.runtime import _read

    state = _read(db)
    if not _eligible(db, state, candidate):
        raise ledger.IneligibleCertificate()
    db.execute("CREATE TABLE IF NOT EXISTS pending_targets (objkey TEXT PRIMARY KEY, "
               "binding TEXT NOT NULL, packet BLOB NOT NULL)")
    db.execute("INSERT OR IGNORE INTO pending_targets VALUES(?,?,?)",
               (candidate["key"], digest([state["campaign"], candidate]), encoded(candidate)))


def pending(db):
    from agenticdd.core.runtime import _read

    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='pending_targets'").fetchone():
        return []
    rows = db.execute("SELECT objkey,binding,packet FROM pending_targets").fetchall()
    if not rows:
        return []
    state = _read(db)
    claims = []
    for key, binding, raw in rows:
        candidate = json.loads(raw)
        if (key == candidate["key"] and binding == digest([state["campaign"], candidate])
                and _eligible(db, state, candidate)):
            claims.append(candidate)
    return sorted(claims, key=lambda row: (-score_value(row["score"]), row["key"]))


def settle(db, candidate, evidence):
    """Commit a verdict, any certificate and retirement as one transaction."""
    answer, outcome, reason, seconds = evidence
    key = candidate["key"]
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    if candidate not in pending(db):
        return False
    confirmed = outcome == "confirmed"
    if confirmed and exact.verdict(candidate, answer)[0] != "confirmed":
        raise ValueError("target evidence disagrees")
    db.execute("SAVEPOINT target_settlement")
    try:
        exact.record(db, candidate, answer, outcome, reason, seconds, candidate["revision"])
        if confirmed:
            packet = dict(candidate, independent=answer)
            db.execute("INSERT INTO certificates(objkey,packet) VALUES(?,?)", (key, encoded(packet)))
        db.execute("DELETE FROM pending_targets WHERE objkey=?", (key,))
    except BaseException:
        db.execute("ROLLBACK TO target_settlement")
        raise
    finally:
        db.execute("RELEASE target_settlement")
    return confirmed


def attempt(db, state, candidate, replay, remaining):
    """Commit before the expensive boundary. A timeout leaves the claim owed."""
    db.commit()
    if not exact.affordable(state, db, remaining):
        return False
    try:
        evidence = exact.evaluate(candidate, replay)
    except subprocess.TimeoutExpired:
        return False
    success = settle(db, candidate, evidence)
    if not success:
        state["refuted_keys"] = exact.refuted_keys(db)
    elif state["mode"] == "discovery" and state.get("pending"):
        # Keep the stop reason durable even if the worker dies before its event.
        from agenticdd.core import runtime

        saved = runtime._read(db)
        stage = candidate["stage"]
        reason = ("target proposed by Marvin" if stage == "propose_design"
                  else "target supplied in prior" if stage == "prior"
                  else "target reached by data stage" if stage in ("acquire", "enumerate")
                  else "certified_public_target")
        saved["pending"]["confirmed_stop"] = reason
        runtime._save(db, saved)
    db.commit()
    return success
