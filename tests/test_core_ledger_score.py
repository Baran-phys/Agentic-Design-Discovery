import sqlite3

import pytest

from agenticdd.core import ledger


@pytest.mark.parametrize(
    ("lower", "higher"),
    [
        (2**53, 2**53 + 1),
        ("1/2", "9007199254740993/18014398509481984"),
        (-(2**70), -(2**70) + 1),
    ],
)
def test_exact_order_across_batches_and_reopened_connections(tmp_path, lower, higher):
    database = tmp_path / "ledger.sqlite"
    with sqlite3.connect(database) as db:
        ledger.initialize(db)
        write_score(db, "a", lower)
    with sqlite3.connect(database) as db:
        write_score(db, "z", higher)
        assert ledger.cutoff(db) == (higher, "z")
        assert [row["key"] for row in ledger.eligible(db, 2)] == ["z", "a"]
        assert ledger.best_by_stage(db)["pilot"]["score"] == higher
        # A lower-scoring class with a lexically earlier key misses the next cutoff.
        write_score(db, "0", lower)
        stream = ledger.yields(db, [lower, higher], 2)[0]
        assert stream["top_entries"] == 2
        assert stream["best_of_k"] == higher


def write_score(db, key, score):
    row = dict(key=key, score=score, valid=True, sealed=False, object=key,
               stage="pilot", recipe="chance", origin={})
    ledger.append(db, row, batch_start=True)


def test_disjoint_block_mean_preserves_exact_rational_score():
    with sqlite3.connect(":memory:") as db:
        ledger.initialize(db)
        for key, score in zip("abcd", ["1/2", "3/4", 0, "1/2"], strict=True):
            write_score(db, key, score)
        stream = ledger.yields(db, [0, 1], 2)[0]
        assert stream["best_of_k"] == "5/8"


def test_resume_old_rounded_stage_best_uses_original_receipts():
    with sqlite3.connect(":memory:") as db:
        ledger.initialize(db)
        write_score(db, "a", 2**60)
        write_score(db, "b", 2**60 + 2)
        # Under the old REAL index these scores tied and the earlier row won.
        db.execute("UPDATE stage_best SET score=?,row_id=1", (float(2**60),))
        db.execute("UPDATE classes SET score=?", (float(2**60),))
        db.execute("UPDATE occurrences SET score=?", (float(2**60),))
        write_score(db, "c", 2**60 + 1)
        assert ledger.best_by_stage(db)["pilot"]["key"] == "b"
