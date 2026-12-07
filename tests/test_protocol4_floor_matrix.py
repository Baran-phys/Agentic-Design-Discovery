"""Isolated admission, escalation and boundary checks; no campaign training."""

from itertools import product
import sqlite3
from types import SimpleNamespace

import pytest

from agenticdd.core import runtime, source
from agenticdd.core.profile import floor_profile


class CategoricalTask:
    symmetry = "ordered"
    shape = (1, 3)
    categorical_sizes = (2, 2, 2)
    version = "tiny"
    categorical_tokens = staticmethod(lambda raw: raw[0])
    categorical_raw = staticmethod(lambda tokens: [list(tokens)])
    encode = staticmethod(lambda obj: [list(obj)])


class Relabel(CategoricalTask):
    encode = staticmethod(lambda obj: [[1 - obj[2], obj[0], 1 - obj[1]]])


def codec_fixture(monkeypatch):
    from agenticdd.core.source_codecs import AdjacentDifferences

    task = CategoricalTask()
    task.codecs = {
        "alias": lambda _: task,
        "renumbered": lambda _: Relabel(),
        "differences": AdjacentDifferences,
    }
    monkeypatch.setattr(runtime.artifacts, "resolve", lambda *args: task)
    rows = [
        {"object": list(obj), "key": str(obj)} for obj in product(range(2), repeat=3)
    ]
    state = dict(
        profile=floor_profile(),
        codec="native",
        phase="fit",
        contract={},
        pending=None,
        admission=None,
        results={"acquire": {"training": rows}},
        blocked=[],
        exceptions=[],
        failures={},
        strategy=None,
    )
    return state, task


@pytest.mark.parametrize("name", ["alias", "renumbered"])
def test_alias_cannot_clear_a_blocked_capture_or_reset_the_exception(monkeypatch, name):
    s, task = codec_fixture(monkeypatch)
    settings = dict(model="ordered", width=128, depth=3)
    runtime._transition(s, "fit", settings, {"complete": True}, "fit")
    initial = s["strategy"]
    s.update(phase="escalate", blocked=[initial], exceptions=[initial])
    with pytest.raises(ValueError, match="C.escalation"):
        runtime._settings(s, task, "codec", {"name": name})

    # A name may also have been selected earlier through learnability. The
    # later fit must bind its exception and escalation to the same strategy.
    s["codec"] = name
    runtime._transition(s, "fit", settings, {"complete": True}, "fit")
    assert s["strategy"] == initial
    assert s["phase"] == "escalate"


def test_coupled_sites_real_architecture_or_distinct_elites_can_clear_escalation(
    monkeypatch,
):
    s, task = codec_fixture(monkeypatch)
    cfg = dict(model="ordered", width=128, depth=3)
    runtime._transition(s, "fit", cfg, {}, "fit")
    native = s["strategy"]
    s.update(blocked=[native], phase="escalate")
    assert runtime._settings(s, task, "codec", {"name": "differences"}) == {
        "name": "differences"
    }
    s["codec"] = "differences"
    runtime._transition(s, "fit", cfg, {}, "fit")
    assert s["strategy"] != native and s["phase"] == "screen"
    s["codec"] = "native"
    runtime._transition(s, "fit", {**cfg, "depth": 4}, {}, "fit")
    assert s["strategy"] != native

    s["results"]["acquire"]["training"].reverse()
    runtime._transition(s, "fit", cfg, {}, "fit")
    assert s["strategy"] == native
    s["results"]["acquire"]["training"].pop()
    runtime._transition(s, "fit", cfg, {}, "fit")
    assert s["strategy"] != native


def test_frozen_name_based_receipts_remain_restrictive_after_an_alias_is_selected(
    monkeypatch,
):
    from agenticdd.contract import digest

    s, task = codec_fixture(monkeypatch)
    cfg = dict(model="ordered", width=128, depth=3)
    keys = [r["key"] for r in s["results"]["acquire"]["training"]]
    legacy = digest(["native", keys, runtime.architecture_key(cfg)])
    s.update(
        strategy=legacy,
        blocked=[legacy],
        exceptions=[legacy],
        codec="renumbered",
        codec_choices=["native", *task.codecs],
    )
    runtime._transition(s, "fit", cfg, {}, "fit")
    assert s["phase"] == "escalate"
    assert s["strategy"] in s["exceptions"]


def test_dimension_scaled_source_floors_and_allowable_time_shares():
    # 31 encoded coordinates make all three size-dependent floors dominate.
    state = {"profile": floor_profile(), "contract": {"design_type": {}}, "results": {}}
    task = SimpleNamespace(shape=(1, 31), nevergrad_space=lambda *_: None)
    cfg = source.defaults("acquire", state, task)
    assert (cfg["evaluations_per_root"], cfg["training_size"], cfg["holdout_size"]) == (
        620,
        6200,
        620,
    )
    for endpoint in (0.1, 0.3):
        source.validate("acquire", state, task, {**cfg, "share": endpoint})
    for key, floor in (
        ("evaluations_per_root", "run_evaluations_per_site"),
        ("training_size", "training_per_site"),
        ("holdout_size", "holdout_fraction"),
    ):
        with pytest.raises(ValueError, match=floor):
            source.validate("acquire", state, task, {**cfg, key: cfg[key] - 1})


@pytest.mark.parametrize("size,permitted", [(19999, True), (20000, False)])
def test_exact_census_cutoff_is_strict(size, permitted):
    task = SimpleNamespace(
        shape=(1, 3), enumerate_objects=lambda: (), cardinality_upper_bound=size
    )
    s = dict(profile=floor_profile(), contract={"design_type": {"name": "finite-test"}})
    if permitted:
        source.validate("enumerate", s, task, {})
    else:
        with pytest.raises(ValueError, match="enumerate_multiple"):
            source.validate("enumerate", s, task, {})


@pytest.mark.parametrize(
    "minimum,p90,one_root,expected",
    [
        (10, 4, False, True),
        (11, 4, False, False),
        (10, 5, False, False),
        (10, 4, True, False),
    ],
)
def test_elite_size_quality_and_concentration_are_independent_requirements(
    minimum, p90, one_root, expected
):
    public = {
        i: {"key": str(i), "root": i, "score": 4 if i < 10 else 1} for i in range(40)
    }
    if one_root:
        public[1]["root"] = 0
    elite, median, concentration, passed = source._selected(
        public, {}, {"training_size": minimum}, floor_profile(), p90
    )
    assert len(elite) == 10 and median == 4
    assert concentration == (0.2 if one_root else 0.1)
    assert passed is expected


def test_refit_requires_ten_full_passes_even_above_one_thousand_updates():
    from agenticdd.core import flow

    s = dict(
        profile=floor_profile(),
        contract={"design_type": {}},
        results={
            "acquire": {
                "training": [{"key": str(i)} for i in range(6401)],
                "holdout": [],
            }
        },
    )
    task = CategoricalTask()
    cfg = flow.defaults("refit", s, task)
    assert cfg["updates"] == 1001
    flow.validate("refit", s, task, cfg)
    with pytest.raises(ValueError, match="T.passes"):
        flow.validate("refit", s, task, {**cfg, "updates": 1000})


def test_underpowered_f59_fit_is_rejected_with_32_objects_and_eight_updates():
    from agenticdd.core import flow

    task = CategoricalTask()
    task.categorical_sizes = (59,) * 12 + (2, 2)
    s = dict(
        profile=floor_profile(),
        contract={"design_type": {}},
        results={
            "acquire": {"training": [{"key": str(i)} for i in range(32)], "holdout": []}
        },
    )
    cfg = flow.defaults("fit", s, task)
    with pytest.raises(ValueError, match="T.batch_size"):
        flow.validate("fit", s, task, {**cfg, "updates": 8})


@pytest.mark.parametrize("before,observed,qualified", [(998, 1, False), (999, 1, True)])
def test_only_completed_live_iterations_reach_qualification_minimum(
    before, observed, qualified
):
    s = dict(
        profile=floor_profile(),
        phase="live",
        mode="qualification",
        live_iterations=before,
    )
    runtime._transition(s, "trial", {}, {"iterations": 50, "complete": True}, "live")
    assert s["live_iterations"] == before
    runtime._transition(
        s, "live", {}, {"iterations": observed, "complete": True}, "live"
    )
    assert (s["phase"] == "qualified") is qualified


@pytest.mark.parametrize("middle,blocked", [(0.24, False), (0.240001, True)])
def test_twice_margin_boundary_requires_consecutive_strict_exceedances(middle, blocked):
    s = dict(strategy="bound-strategy", failures={}, blocked=[])
    for distance in (0.241, middle):
        runtime.settle_capture(
            s, {"passed": False, "distance": distance, "margin": 0.12}
        )
    assert bool(s["blocked"]) is blocked


def posttraining_inputs(monkeypatch, tmp_path):
    from agenticdd.core import posttraining

    row = dict(key="parent", object=[0, 0, 0], valid=True, score=1)
    sampler = dict(sampler="categorical", steps=16, constraints={})
    results = dict(
        fit={"checkpoint": "checkpoint", "revision": 0},
        capture={"passed": True},
        screen={"sampler": sampler},
        acquire={"training": [row], "holdout": []},
    )
    state = dict(
        profile=floor_profile(),
        device="cpu",
        root=str(tmp_path),
        results=results,
        codec="native",
        invalid_reward=-1,
    )
    cfg = dict(groups=20, children=8, radius=0.65, iterations=50)
    # This boundary test supplies already observed sibling rows or paid receipts.
    # No verifier, optimizer or gradient updates run.
    monkeypatch.setattr(posttraining.field, "load", lambda *_: b"fixture")
    monkeypatch.setattr(posttraining.field, "store", lambda *_: "fixture")
    return posttraining, state, cfg


@pytest.mark.parametrize("informative,passed", [(5, False), (6, True)])
def test_paired_group_probe_requires_thirty_percent_informative_groups(
    monkeypatch, tmp_path, informative, passed
):
    worker, s, cfg = posttraining_inputs(monkeypatch, tmp_path)

    def paired(*args, origin, **kwargs):
        outcomes = [0] * cfg["children"]
        if origin["group"] < informative:
            outcomes[0] = 1
        return [
            ([score], dict(object=[score], key=str(score), score=score, valid=True))
            for score in outcomes
        ]

    monkeypatch.setattr(worker, "collect", paired)
    result = worker.run("group_probe", s, CategoricalTask(), cfg, None, lambda: 1, 53)
    assert result["informative_groups"] == informative
    assert result["passed"] is passed


@pytest.mark.parametrize("eligible,trusted", [(7, False), (8, True)])
def test_trust_floor_excludes_incomplete_no_update_and_other_scope_receipts(
    monkeypatch, tmp_path, eligible, trusted
):
    worker, s, cfg = posttraining_inputs(monkeypatch, tmp_path)
    scope = worker._scope(
        s, s["results"]["screen"]["sampler"], s["results"]["fit"], cfg
    )

    def receipt(group=scope, complete=True, updates=1):
        return dict(
            action="trial",
            result=dict(scope=group, complete=complete, iterations=50, updates=updates),
        )

    s["history"] = [receipt() for _ in range(eligible)] + [
        receipt("unrelated"),
        receipt(complete=False),
        receipt(updates=0),
    ]
    result = worker.run("trial", s, CategoricalTask(), cfg, None, lambda: 0, 53)
    assert result["observed_trials"] == eligible
    assert result["trusted"] is trusted


def test_uncomparable_encoding_cannot_consume_a_second_exception(monkeypatch):
    s, task = codec_fixture(monkeypatch)
    cfg = dict(model="ordered", width=128, depth=3)
    runtime._transition(s, "fit", cfg, {}, "fit")
    s["exceptions"].append(s["strategy"])

    class Continuous(CategoricalTask):
        categorical_sizes = None

    task.codecs["unmeasurable"] = lambda _: Continuous()
    s["codec"] = "unmeasurable"
    runtime._transition(s, "fit", cfg, {}, "refit")
    s["results"]["screen"] = dict(inactive=True, resolution_pass=True, plausible=True)
    with pytest.raises(ValueError, match="exception already used"):
        runtime.check_capture_purchase(s, {"exception_reason": "new name"})


def test_public_preview_rejects_relabeling_without_mutating_the_ledger(
    tmp_path, monkeypatch
):
    s, _ = codec_fixture(monkeypatch)
    runtime._transition(s, "fit", dict(model="ordered", width=128, depth=3), {}, "fit")
    s.update(revision=3, phase="escalate", blocked=[s["strategy"]])
    with sqlite3.connect(tmp_path / runtime.DATABASE) as db:
        db.execute("CREATE TABLE session(id INTEGER PRIMARY KEY,state BLOB NOT NULL)")
        runtime._save(db, s)
    with pytest.raises(ValueError, match="C.escalation"):
        runtime.preview(tmp_path, "codec", {"name": "renumbered"}, 3)
    with runtime._connect(tmp_path) as db:
        assert runtime._read(db) == s
