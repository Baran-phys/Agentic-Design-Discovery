"""Public history comparisons independent of the study-specific replay utilities."""
from contextlib import closing
import sqlite3

import pytest

from agenticdd.contract import encoded
from agenticdd.core import ledger
from test_compact_ledger import MODE, entry


def project(path, storage):
    with closing(sqlite3.connect(path)) as db:
        ledger.initialize(db, storage=storage)
        rows = [entry("A"), entry("hidden", sealed=True), entry("B", 9),
                entry("A", obj=["other"]), entry(None, -1, valid=False)]
        for i, row in enumerate(rows):
            row["origin"]["step"] = i
            ledger.insert_occurrence(db, row, i in (0, 2), row["score"], storage, oid=3*i+2)
            if i < 3:
                db.execute("INSERT INTO classes VALUES(?,?,?,?)",
                           (row["key"], row["score"], 3*i+2, row["sealed"]))
        db.commit()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        contract = dict(discovery_protocol=6)
        if storage:
            contract["ledger_storage"] = storage
        ledger.bind(db, contract)
        db.execute("PRAGMA query_only=ON")
        seen = db.execute("SELECT id,row_json,admitted FROM occurrences WHERE sealed=0 ORDER BY id").fetchall()
        assert seen == [(3*i+2, encoded(rows[i]), i in (0, 2)) for i in (0,2,3,4)]
        public = ledger.eligible(db, occurrences=True)
        recovered = ledger.representatives(db, {"representatives":{"A":11,"B":5}}, public, set())
        assert list(recovered) == ["A"] and recovered["A"]["object"] == ["other"]
        return seen, public, recovered


def test_replay_preserves_every_public_occurrence(tmp_path):
    assert project(tmp_path / "old", None) == project(tmp_path / "new", MODE)


def test_sealed_rows_are_filtered_before_decode_even_on_damaged_links(tmp_path, monkeypatch):
    from agenticdd.core import occurrence_codec
    path = tmp_path / "db"
    project(path, MODE)
    with closing(sqlite3.connect(path)) as db:
        ledger.bind(db, dict(discovery_protocol=6, ledger_storage=MODE))
        db.execute("UPDATE classes SET row_id=5 WHERE key='A'")
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE sealed")
        assert [r["key"] for r in ledger.eligible(db)] == ["B"]
        assert db.execute("SELECT row_json FROM occurrences WHERE id=5").fetchone() == (None,)
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE id=8")
        with pytest.raises(sqlite3.DatabaseError):
            ledger.eligible(db)


def test_wrong_public_pointer_cannot_replay_a_session_private_class(tmp_path):
    from agenticdd.core import exact
    path = tmp_path / "db"
    project(path, MODE)
    with closing(sqlite3.connect(path)) as db:
        contract = dict(discovery_protocol=6, ledger_storage=MODE)
        ledger.bind(db, contract)
        db.execute("CREATE TABLE session(id INTEGER PRIMARY KEY,state BLOB)")
        state = dict(contract=contract, results=dict(acquire=dict(holdout=[dict(key="B")])))
        db.execute("INSERT INTO session VALUES(1,?)", (encoded(state),))
        db.execute("UPDATE classes SET row_id=8 WHERE key='A'")
        with pytest.raises(ValueError, match="class"):
            exact.sweep(db, lambda _: pytest.fail("private replay"), 1)
