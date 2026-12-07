"""Marvin's diagnosis reads recorded data without another numerical evaluation."""

import json
from contextlib import closing

import pytest

from test_discovery_cycle import start


def test_diagnose_page_separates_raw_hits_repairs_and_legacy_parents(tmp_path, monkeypatch):
    from agenticdd import cycle, diagnostics

    root = tmp_path / "run"
    start(root)

    class RawScore:
        version = "integer-fixture-v1"
        raw_score_description = "raw integer magnitude"

        def raw_score(self, raw):
            return abs(raw)

    monkeypatch.setattr(diagnostics, "get_task", lambda spec: RawScore())
    values = [
        dict(
            raw=95,
            reward=110,
            valid=True,
            parent_key="a",
            key="b",
            novel_to_source=True,
            parent_score=100,
            parent_at_draw=True,
        ),
        dict(raw=103, reward=100, valid=True, parent_key="b", key="b", novel_to_source=True),
        dict(raw=106, reward=-1, valid=False, parent_key="a", key=None, novel_to_source=False),
    ]
    with closing(cycle._db(root)) as db:
        db.executemany("INSERT INTO actions(arm,body) VALUES ('nft',?)", [(json.dumps(v),) for v in values])
        db.commit()
    before = cycle.inspect(root)
    got = diagnostics.diagnose(root)
    assert got["total"] == got["observations"] == 3
    assert (got["raw"]["quality_hits"], got["repaired"]["quality_hits"]) == (2, 2)
    assert got["transitions"] == {"both_hit": 1, "raw_only": 1, "repaired_only": 1, "neither_hit": 0}
    assert got["valid_score_pairs"] == 2 and got["mean_repaired_minus_raw"] == 6
    assert got["repaired"]["invalid"] == 1
    assert got["distinct_qualifying_novel_keys_different_from_parent"] == 1
    assert got["recorded_parents_at_draw"] == 1 and got["mean_repaired_minus_parent"] == 10
    assert diagnostics.diagnose(root, offset=1, limit=1)["transitions"]["both_hit"] == 1
    assert diagnostics.diagnose(root, offset=10)["observations"] == 0
    assert cycle.inspect(root) == before
    for kw in (dict(arm="bad"), dict(offset=-1), dict(limit=1025), dict(limit=True)):
        with pytest.raises(ValueError):
            diagnostics.diagnose(root, **kw)
    monkeypatch.setattr(
        diagnostics, "get_task", lambda spec: type("NoRawScore", (), {"version": "integer-fixture-v1"})()
    )
    unscored = diagnostics.diagnose(root)
    assert unscored["raw"]["scored"] == 0 and unscored["raw"]["quality_hits"] is None
    assert unscored["transitions"] is None and unscored["repaired"]["quality_hits"] == 2


def test_native_raw_objectives_do_not_clip_or_project():
    from agenticdd.problems import SignDeterminant, UnitCubePacking

    cube = UnitCubePacking(dict(name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling"))
    assert cube.raw_score([[0.25, 0.75], [0.5, 0.5]]) == 250_000_000
    assert cube.raw_score([[-0.125, 0.75], [0.5, 0.5]]) == -125_000_000
    signs = SignDeterminant(dict(name="sign-determinant", order=2, equivalence="labelled"))
    assert signs.raw_score([[1, 1], [1, -1]]) == 2
    assert signs.raw_score([[0.1, 1], [1, -1]]) is None


def test_inspection_describes_verified_training_source_before_spending(tmp_path):
    from agenticdd import cycle
    from test_discovery_cycle import IntegerProblem

    class RationalScore(IntegerProblem):
        def verify(self, obj):
            row = super().verify(obj)
            row['score'] = f'{abs(obj)}/7'
            return row

    root = tmp_path / 'campaign'
    data = {'train': [{'root': 'a', 'object': 1}, {'root': 'a', 'object': 11},
                      {'root': 'b', 'object': -11}],
            'reference': [{'root': 'held-out', 'object': 29}]}
    start(root, task=RationalScore(), data=data, quality_bar='11/7', capture_score='1/7')
    before = cycle.state(root)
    observed = cycle.inspect(root)
    assert observed['training_source'] == {
        'rows': 3, 'distinct_roots': 2, 'distinct_classes': 2, 'minimum_score': '1/7',
        'maximum_score': '11/7', 'capture_score_hits': 3, 'quality_bar_hits': 2,
        'reference_rows': 1,
    }
    assert cycle.state(root) == before
