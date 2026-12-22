"""Exercise the same occurrence history against two real SQLite layouts."""
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from agenticdd.contract import encoded
from agenticdd.core import exact, ledger

MODE = "compact-v1"
CONTRACT = dict(discovery_protocol=6, ledger_storage=MODE)


def entry(key="A", score=3, obj=None, **kw):
    obj = obj if obj is not None else [key]
    return dict(dict(stage="acquire", key=key, score=score, valid=True, sealed=False,
                     object=obj, submitted=obj, raw_object=obj, raw_key=key,
                     raw_valid=True, raw_score=score, recipe="default",
                     origin={"split": "train"}), **kw)


def put(db, row, **kw):
    return ledger.append(db, row, storage=MODE, **kw)


def test_same_ids_rows_and_exact_representatives_through_read_only_reopen(tmp_path):
    path = tmp_path / "ledger"
    rows = [entry(), entry("B", 2), entry(obj=["different"]), entry(None, -1, valid=False)]
    with closing(sqlite3.connect(path)) as db:
        ledger.initialize(db, storage=MODE)
        for expected, row in enumerate(rows, 1):
            assert put(db, row, batch_start=expected == 1) == expected
        assert list(db.execute("SELECT id,admitted FROM occurrences ORDER BY id")) == [(1,1),(2,1),(3,0),(4,0)]
        db.commit()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        ledger.bind(db, CONTRACT)
        db.execute("PRAGMA query_only=ON")
        assert [p for p, in db.execute("SELECT row_json FROM occurrences ORDER BY id")] == list(map(encoded, rows))
        public = ledger.eligible(db, occurrences=True)
        assert [row["_occurrence"] for row in public] == [1, 2]
        saved = {"representatives": {"A": 3, "B": 4}}
        recovered = ledger.representatives(db, saved, public, set())
        assert recovered == {"A": dict(key="A", score=3, valid=True, object=["different"], _occurrence=3)}
        assert ledger.representatives(db, saved, public, {"A"}) == {}


@pytest.mark.parametrize("low,high", [(2**53, 2**53+1), (-(2**70), -(2**70)+1),
                                      ("1/2", "9007199254740993/18014398509481984")])
def test_exact_order_cutoffs_and_yields(low, high):
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry("a", low), batch_start=True)
        put(db, entry("b", high), batch_start=True)
        assert ledger.cutoff(db) == (high, "b")
        put(db, entry("c", high), batch_start=True)
        assert ledger.best_by_stage(db)["acquire"]["key"] == "b"
        assert [r["key"] for r in ledger.eligible(db, limit=2)] == ["b", "c"]
        stream, = ledger.yields(db, [low, high], 2)
        assert (stream["top_entries"], stream["best_of_k"]) == (2, high)


def test_mixed_laws_and_charges_survive():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        for name, origin in [("A", {}), ("B", dict(corruption="exact-count", corruption_count=2))]:
            put(db, entry(name, stage="live", origin=origin))
        db.execute("INSERT INTO charges VALUES('live','default',4,3,2)")
        record, = ledger.yields(db, None, 2)
        assert record["corruption"] == "mixed"
        assert (record["seconds"], record["cpu_seconds"], record["gpu_seconds"]) == (4,3,2)


def test_sealed_rows_are_never_passed_to_the_decoder():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry("Z", sealed=True, origin={"split": "reference"}))
        put(db, entry("Z"))
        put(db, entry("A"))
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE sealed")
        assert [p for p, in db.execute("SELECT row_json FROM occurrences WHERE sealed")] == [None, None]
        assert ledger.source_owner(db, "Z", MODE) == "reference"
        assert ledger.source_owner(db, "A", MODE) == "train"
        assert [r["key"] for r in ledger.eligible(db)] == ["A"]
        assert ledger.yields(db, None, 2)[0]["draws"] == 1


def test_bad_public_packet_is_an_error_not_an_invalid_design():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry())
        db.execute("UPDATE occurrence_packets SET packet=x'00'")
        with pytest.raises(sqlite3.DatabaseError):
            ledger.eligible(db)


def test_clearing_sealed_bit_cannot_publish_private_packet():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry(sealed=True))
        db.execute("UPDATE occurrence_packets SET sealed=0")
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("SELECT row_json FROM occurrences").fetchall()


def test_savepoint_rollback_and_failure_do_not_advance_the_occurrence_id():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry())
        db.execute("SAVEPOINT target_certificate")
        put(db, entry("B", 4))
        db.execute("ROLLBACK TO target_certificate")
        db.execute("RELEASE target_certificate")
        with pytest.raises(ValueError):
            put(db, entry("C", witness=float("nan")))
        assert put(db, entry("D", 1)) == 2
        assert ledger.best_by_stage(db)["acquire"]["key"] == "A"
        assert [r["key"] for r in ledger.eligible(db)] == ["A", "D"]


def test_process_death_preserves_only_committed_records(tmp_path):
    path = tmp_path / "database"
    script = """
import os, sqlite3, sys
from agenticdd.core import ledger
db=sqlite3.connect(sys.argv[1])
ledger.initialize(db, storage='compact-v1')
ledger.append(db, %r, storage='compact-v1')
db.commit()
ledger.append(db, %r, storage='compact-v1')
os._exit(27)
""" % (entry(), entry("B", 9))
    assert subprocess.run([sys.executable, "-c", script, str(path)]).returncode == 27
    with closing(sqlite3.connect(path)) as db:
        ledger.bind(db, CONTRACT)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert [r["key"] for r in ledger.eligible(db)] == ["A"]
        assert put(db, entry("C")) == 2


def test_exact_check_refutations_and_committed_results_survive(tmp_path):
    path = tmp_path / "db"
    seen = []
    def check(obj):
        seen.append(obj)
        return dict(valid=True, key=obj[0], score=3)
    with closing(sqlite3.connect(path)) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry("A", 4))
        put(db, entry("B", 3))
        put(db, entry("C", 5, sealed=True))
        result = exact.sweep(db, check, 4, commit_each=True)
        assert result["best"] == {"key":"B", "exact":3, "fast":3}
    with closing(sqlite3.connect(path)) as db:
        ledger.bind(db, CONTRACT)
        assert exact.sweep(db, check, 5) == result
        assert exact.refuted_keys(db) == ["A"]
        assert seen == [["A"], ["B"]]


@pytest.mark.parametrize("storage", [None, MODE])
def test_layout_mismatch_is_rejected_without_conversion(tmp_path, storage):
    path = tmp_path / "db"
    with closing(sqlite3.connect(path)) as db:
        ledger.initialize(db, storage=storage)
    before = path.read_bytes()
    with closing(sqlite3.connect(path)) as db:
        with pytest.raises(ValueError, match="storage"):
            ledger.bind(db, dict(discovery_protocol=6) if storage else CONTRACT)
        with pytest.raises(ValueError, match="storage"):
            ledger.initialize(db, storage=None if storage else MODE)
    assert before == path.read_bytes()


def test_legacy_bytes_and_schema_match():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=None)
        r = entry()
        ledger.append(db, r)
        assert db.execute("SELECT row_json FROM occurrences").fetchone() == (encoded(r),)
        assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'occurrence%'").fetchall() == [
            ("occurrences",)]
        assert db.execute("SELECT COUNT(*) FROM sqlite_temp_master").fetchone() == (0,)


def test_repeated_public_sql_expressions_decode_one_packet_once(monkeypatch):
    from agenticdd.core import occurrence_codec
    original = occurrence_codec.unpack
    calls = []

    def decode(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(occurrence_codec, "unpack", decode)
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        for key in ["a", "b"]:
            put(db, entry(key))
        put(db, entry("private", sealed=True))
        assert list(db.execute("SELECT json_extract(row_json,'$.key'),json_extract(row_json,'$.score') "
                               "FROM occurrences ORDER BY id")) == [("a",3),("b",3),(None,None)]
        assert len(calls) == 2


def test_changed_sealing_cannot_leak_into_aggregate_scores():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry("private", 500, sealed=True))
        db.execute("UPDATE occurrence_packets SET sealed=0")
        with pytest.raises(sqlite3.DatabaseError):
            ledger.yields(db, None, 1)


@pytest.mark.parametrize("column", ["split", "raw_valid", "plot"])
def test_damage_to_derived_metadata_stops_its_consumer(column):
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        if column == "split":
            put(db, entry())
            db.execute("UPDATE occurrence_packets SET split='holdout'")
            with pytest.raises((ValueError, sqlite3.DatabaseError)):
                ledger.source_owner(db, "A", MODE)
        elif column == "raw_valid":
            put(db, entry(stage="pilot"))
            db.execute("UPDATE occurrence_packets SET raw_valid=0")
            with pytest.raises((ValueError, sqlite3.DatabaseError)):
                ledger.pilot_counts(db, MODE)
        else:
            put(db, entry(stage="capture", sealed=True))
            db.execute("UPDATE occurrence_packets SET plot=x'7B7D'")
            with pytest.raises((ValueError, sqlite3.DatabaseError)):
                list(ledger.figure_rows(db, MODE))


def test_compact_insertion_uses_active_writer_only_after_classification(monkeypatch):
    from agenticdd.core import occurrence_codec as codec
    seen = []
    original = codec.pack_active

    def record(row):
        seen.append(row["sealed"])
        return original(row)

    monkeypatch.setattr(codec, "pack_active", record)
    with closing(sqlite3.connect(":memory:")) as legacy, closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(legacy)
        ledger.initialize(db, storage=MODE)
        ledger.append(legacy, entry())
        put(db, entry(sealed=True))
        put(db, entry())
        db.execute("SAVEPOINT candidate")
        put(db, entry("X"))
        db.execute("ROLLBACK TO candidate")
        assert put(db, entry("Y")) == 3
        assert seen == [True, True, False, False]
        assert [p for p, in db.execute("SELECT row_json FROM occurrences WHERE sealed=0")] == [
            encoded(entry("Y"))
        ]


def test_private_conflicts_do_not_scan_public_archive_for_each_session(tmp_path):
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db)
        db.execute("CREATE TABLE session(id INTEGER PRIMARY KEY,state BLOB)")
        state = dict(contract=dict(discovery_protocol=6), results=dict(acquire=dict(
            holdout=[dict(key="X")], training=[dict(key="Y")])))
        db.execute("INSERT INTO session VALUES(1,?)", (encoded(state),))
        db.executemany("INSERT INTO classes VALUES(?,1,1,0)", [(str(i),) for i in range(5000)])
        db.execute("INSERT INTO classes VALUES('X',1,1,0)")
        # An indexed lookup of one private key is small regardless of archive size.
        db.set_progress_handler(lambda: 1, 10000)
        assert ledger.session_private_keys(db, public_owners_only=True) == {"X"}


def test_reader_rejects_mixed_layout_before_reading_any_rows():
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        db.execute("CREATE TABLE main.occurrences (row_json BLOB)")
        with pytest.raises(ValueError, match="storage"):
            ledger.bind(db, CONTRACT)


def test_direct_certificate_needs_the_actual_sealed_owner(monkeypatch):
    from agenticdd.core import occurrence_codec
    packet = entry(stage="propose_design", occurrence=None, design_origin="marvin", recipe="direct")
    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        ledger.record_direct(db, packet)
        put(db, entry(sealed=True))
        other = put(db, entry("B", sealed=True))
        monkeypatch.setattr(occurrence_codec, "unpack", lambda *a, **k: pytest.fail("private packet"))
        assert ledger.direct_origin(db, "A", packet)
        assert not ledger.direct_origin(db, "A", dict(packet, score=4))
        db.execute("UPDATE classes SET row_id=? WHERE key='A'", (other,))
        assert not ledger.direct_origin(db, "A", packet)


def test_public_projection_compares_packets_without_hashing_and_keeps_one(monkeypatch):
    from agenticdd.core import occurrence_codec

    class Capture(sqlite3.Connection):
        def create_function(self, name, narg, func, **kw):
            if name == "occurrence_json":
                self.decode = func
            return super().create_function(name, narg, func, **kw)

    class Packet(bytes):
        def __hash__(self):
            pytest.fail("one-entry cache hashed a complete packet")

    original = occurrence_codec.unpack
    seen = []

    def checked(packet, *, public):
        assert public
        seen.append(bytes(packet))
        return original(bytes(packet), public=True)

    monkeypatch.setattr(occurrence_codec, "unpack", checked)
    a, b = [occurrence_codec.pack_active(entry(key)) for key in ("a", "b")]
    with closing(sqlite3.connect(":memory:", factory=Capture)) as db:
        ledger.initialize(db, storage=MODE)
        for packet, key in [(a, "a"), (a, "a"), (b, "b"), (a, "a")]:
            assert db.decode(Packet(packet)) == encoded(entry(key))
        assert seen == [a, b, a]


def test_projection_rechecks_changed_bytes_and_never_caches_a_failure():
    from agenticdd.core import occurrence_codec

    with closing(sqlite3.connect(":memory:")) as db:
        ledger.initialize(db, storage=MODE)
        put(db, entry("a"))
        read = "SELECT row_json FROM occurrences WHERE id=1"
        assert db.execute(read).fetchone() == (encoded(entry("a")),)
        valid = occurrence_codec.pack_active(entry("b"))
        damaged = valid[:-1] + bytes([valid[-1] ^ 1])
        sealed = occurrence_codec.pack_active(entry("b", sealed=True))
        for bad in [damaged, sealed]:
            db.execute("UPDATE occurrence_packets SET packet=? WHERE id=1", (bad,))
            for _ in range(2):
                with pytest.raises(sqlite3.OperationalError):
                    db.execute(read).fetchone()
        db.execute("UPDATE occurrence_packets SET packet=? WHERE id=1", (valid,))
        assert db.execute(read).fetchone() == (encoded(entry("b")),)
        with pytest.raises(sqlite3.OperationalError):
            db.execute("SELECT occurrence_json(NULL)").fetchone()
