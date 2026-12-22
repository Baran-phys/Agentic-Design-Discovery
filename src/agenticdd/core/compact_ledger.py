"""Physical occurrence storage and the connection-local public SQL view."""

import zlib

from agenticdd.contract import digest, encoded
from agenticdd.core import occurrence_codec


def _layout(db):
    tables = {name for name, in db.execute(
        "SELECT name FROM main.sqlite_master WHERE type='table' AND "
        "name IN ('occurrences','occurrence_packets','occurrence_format')"
    )}
    if not tables:
        return None
    if tables == {"occurrences"}:
        return "legacy"
    if tables == {"occurrence_packets", "occurrence_format"} and db.execute(
        "SELECT version FROM occurrence_format"
    ).fetchmany(2) == [(occurrence_codec.STORAGE,)]:
        return occurrence_codec.STORAGE
    raise ValueError("ambiguous or unsupported occurrence storage")


def _projection_tag(sealed, split, raw_valid, plot):
    # Keep one independent bit for scans that use only the sealing predicate.
    # An occurrence has at most one of these three derived projections.
    if split is not None:
        data = b"s" + split.encode()
    elif raw_valid is not None:
        data = b"v" + bytes((raw_valid,))
    elif plot is not None:
        data = b"p" + plot
    else:
        data = b""
    return (zlib.crc32(data) << 1) | int(sealed)


def _checked_projection(tag, sealed, split, raw_valid, plot):
    if (sum(x is not None for x in (split, raw_valid, plot)) > 1
            or tag != _projection_tag(sealed, split, raw_valid, plot)):
        raise ValueError("inconsistent occurrence projection")
    return 1


def _seal_error():
    raise ValueError("inconsistent occurrence seal")


def bound(db):
    return db.execute("SELECT 1 FROM sqlite_temp_master WHERE name='occurrences'").fetchone() is not None


def bind(db, contract):
    """Install a connection-local logical table on compact databases only.

    Call before PRAGMA query_only on a mode=ro connection. Never create objects
    in the persistent schema here. A lazy CASE protects even unfiltered scans.
    """
    storage = contract.get("ledger_storage")
    if "ledger_storage" in contract and (
        storage != occurrence_codec.STORAGE or contract.get("discovery_protocol") != 6
    ):
        raise ValueError("unsupported ledger storage contract")
    if _layout(db) != (storage or "legacy"):
        raise ValueError("ledger storage differs from contract")
    if storage:
        if "first_private_id" not in {r[1] for r in db.execute("PRAGMA main.table_info(direct_origins)")}:
            raise ValueError("missing compact storage provenance")
        # json_extract can evaluate the same projection twice in a single row.
        # Cache only one public result and only for the life of this connection.
        # Compare the complete packet directly. Hashing it on every scan
        # costs a full pass even when the first few bytes already differ.
        previous = None

        def decoded(packet):
            nonlocal previous
            cached = previous
            if cached is not None and packet == cached[0]:
                return cached[1]
            raw = occurrence_codec.unpack(packet, public=True)
            previous = (packet, raw)
            return raw

        db.create_function("occurrence_json", 1, decoded)
        db.create_function("projection_ok", 5, _checked_projection)
        db.create_function("seal_error", 0, _seal_error)
        db.execute("""
            CREATE TEMP VIEW IF NOT EXISTS occurrences AS
            SELECT id, stage, recipe,
                   CASE WHEN sealed=(tag & 1) THEN sealed ELSE seal_error() END AS sealed,
                   admitted, score,
                   CASE WHEN sealed!=(tag & 1) THEN seal_error()
                        WHEN sealed=0 THEN occurrence_json(packet) END AS row_json
            FROM main.occurrence_packets
        """)


def initialize(db, *, storage=None):
    if storage not in (None, occurrence_codec.STORAGE):
        raise ValueError("unsupported occurrence storage")
    if _layout(db) not in (None, storage or "legacy"):
        raise ValueError("cannot change occurrence storage")
    if storage:
        db.executescript("""
          CREATE TABLE IF NOT EXISTS direct_origins (
            objkey TEXT PRIMARY KEY, prefix INTEGER NOT NULL, identity TEXT NOT NULL, first_private_id INTEGER);
          CREATE TABLE IF NOT EXISTS occurrence_format (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), version TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS occurrence_packets (
            id INTEGER PRIMARY KEY, stage TEXT NOT NULL, recipe TEXT NOT NULL,
            sealed INTEGER NOT NULL CHECK(sealed IN (0,1)), admitted INTEGER NOT NULL,
            score REAL NOT NULL, split TEXT, raw_valid INTEGER, plot BLOB,
            tag INTEGER NOT NULL, packet BLOB NOT NULL);
        """)
        db.execute("INSERT OR IGNORE INTO occurrence_format VALUES(1,?)", (storage,))
        bind(db, dict(discovery_protocol=6, ledger_storage=storage))
    else:
        db.execute("""
      CREATE TABLE IF NOT EXISTS occurrences (
        id INTEGER PRIMARY KEY, stage TEXT NOT NULL, recipe TEXT NOT NULL, sealed INTEGER NOT NULL,
        admitted INTEGER NOT NULL, score REAL NOT NULL, row_json BLOB NOT NULL)""")


def _sealed_plot(row, origin):
    """Keep only the aggregate inputs used by the existing figure calculations."""
    stage = row["stage"]
    if not row["sealed"] or stage not in ("pilot", "live", "capture"):
        return None
    names = ("arm", "attempt") if stage == "capture" else ("block_revision", "revision")
    fields = {k: origin[k] for k in names if k in origin}
    plot = dict(sealed=True, valid=row["valid"], recipe=row["recipe"],
                origin=fields, score=row["score"] if stage == "capture" else None)
    if stage != "capture":
        # A public class may subsequently become ineligible for these plots.
        plot["exclusion_digest"] = digest(row["key"])
    return encoded(plot)


def insert_occurrence(db, row, admitted, stored, storage, *, oid=None):
    """Store an already classified occurrence. Explicit IDs are for offline copies."""
    values = (oid, row["stage"], row["recipe"], row["sealed"], admitted, stored)
    if storage is None:
        return db.execute(
            "INSERT INTO occurrences(id,stage,recipe,sealed,admitted,score,row_json) VALUES(?,?,?,?,?,?,?)",
            (*values, encoded(row)),
        )
    if storage != occurrence_codec.STORAGE:
        raise ValueError("unsupported occurrence storage")
    origin = row.get("origin")
    origin = origin if isinstance(origin, dict) else {}
    split = origin.get("split") if row["stage"] == "acquire" else None
    raw_valid = row.get("raw_valid") if row["stage"] == "pilot" and not row["sealed"] else None
    plot = _sealed_plot(row, origin)
    tag = _projection_tag(row["sealed"], split, raw_valid, plot)
    return db.execute(
        "INSERT INTO occurrence_packets(id,stage,recipe,sealed,admitted,score,split,raw_valid,plot,tag,packet) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (*values, split, raw_valid, plot, tag, occurrence_codec.pack_active(row)),
    )


def source_owner(db, key, storage):
    if storage == occurrence_codec.STORAGE:
        query = ("SELECT o.stage,o.split,c.sealed FROM classes c "
                 "JOIN occurrence_packets o ON o.id=c.row_id WHERE c.key=? AND "
                 "projection_ok(o.tag,o.sealed,o.split,o.raw_valid,o.plot)")
    else:
        query = ("SELECT o.stage, json_extract(o.row_json, '$.origin.split'), c.sealed "
                 "FROM classes c JOIN occurrences o ON o.id=c.row_id WHERE c.key=?")
    stage, split, sealed = db.execute(query, (key,)).fetchone()
    return split if stage == "acquire" else "sealed" if sealed else "public"


def pilot_counts(db, storage):
    if storage == occurrence_codec.STORAGE:
        query = ("SELECT COUNT(*),COALESCE(SUM(raw_valid),0) "
                 "FROM occurrence_packets WHERE stage='pilot' AND "
                 "CASE WHEN projection_ok(tag,sealed,split,raw_valid,plot) THEN sealed END=0")
    else:
        query = ("SELECT COUNT(*),COALESCE(SUM(json_extract(row_json,'$.raw_valid')),0) "
                 "FROM occurrences WHERE stage='pilot' AND sealed=0")
    return db.execute(query).fetchone()


def figure_rows(db, storage):
    if storage == occurrence_codec.STORAGE:
        query = ("SELECT stage,CASE WHEN sealed=0 THEN occurrence_json(packet) ELSE plot END "
                 "FROM occurrence_packets WHERE stage IN ('pilot','capture','live') AND "
                 "projection_ok(tag,sealed,split,raw_valid,plot) ORDER BY id")
    else:
        query = "SELECT stage,row_json FROM occurrences WHERE stage IN ('pilot','capture','live') ORDER BY id"
    return db.execute(query)
