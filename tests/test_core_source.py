"""Independent numerical assertions for the v4 data-stage worker."""

from collections import Counter

import numpy as np
import pytest
from agenticdd.problems import SignDeterminant


def worker():
    from agenticdd.core import source

    return source


def profile(**changes):
    return dict(
        dict(
            pilot_share_max=0.01,
            pilot_evaluations_min=200,
            chance_valid_min=1000,
            source_share_min=0.1,
            source_share_default=0.2,
            source_share_max=0.3,
            run_evaluations_min=200,
            run_evaluations_per_site=20,
            elite_fraction=0.25,
            training_min=2000,
            training_per_site=200,
            chance_quantile=0.90,
            run_fraction_max=0.10,
            holdout_min=500,
            holdout_fraction=0.10,
            enumerate_multiple=10,
        ),
        **changes,
    )


class Tokens:
    categorical_sizes = (5000, 5000)
    categorical_codec_version = "identity"
    shape = (1, 2)

    def prior(self, seed):
        return [np.random.default_rng(seed).integers(5000, size=2).tolist()]

    def nevergrad_space(self, ng, seed):
        space = ng.p.Array(
            init=np.array(self.prior(seed), dtype=float), lower=0, upper=4999
        )
        space.set_mutation(sigma=100)
        return space, lambda value: np.rint(value).astype(int).tolist()

    def encode(self, obj):
        return obj

    def categorical_tokens(self, raw):
        return list(raw[0])

    def decode(self, raw):
        return raw


def st(tmp_path, task=None, **changes):
    return {
        "profile": profile(**changes),
        "root": str(tmp_path),
        "seed": 123,
        "mode": "qualification",
        "contract": {
            "design_type": {"name": "tokens"},
            "budget": {"wall_seconds": 100},
        },
        "codec": "native",
        "prior": [],
        "results": {},
    }


@pytest.mark.parametrize(
    "action,field,value,reason",
    [
        ("pilot", "evaluations", 199, "pilot_evaluations_min"),
        ("pilot", "chance_objects", 999, "chance_valid_min"),
        ("acquire", "share", 0.099, "source_share_min"),
        ("acquire", "share", 0.301, "source_share_max"),
        ("acquire", "evaluations_per_root", 8, "run_evaluations_min"),
        ("acquire", "training_size", 32, "training_min"),
        ("acquire", "holdout_size", 499, "holdout_min"),
    ],
)
def test_source_rejects_below_floor_before_observing(
    tmp_path, action, field, value, reason
):
    mod = worker()
    state = st(tmp_path)
    task = Tokens()
    args = mod.defaults(action, state, task)
    args[field] = value
    with pytest.raises(ValueError, match=reason):
        mod.validate(action, state, task, args)
    assert list(tmp_path.iterdir()) == []


def test_finite_census_proves_bound_and_visits_exact_objects(tmp_path):
    mod = worker()
    spec = {"name": "sign-determinant", "order": 2, "equivalence": "signed-rows"}
    task = SignDeterminant(spec)
    state = st(tmp_path)
    state["contract"]["design_type"] = spec
    assert mod.cardinality(task, spec) == 3
    spec5 = dict(spec, order=5)
    assert mod.cardinality(SignDeterminant(spec5), spec5) == 15504
    seen = []

    def observe(raw, seed, *, stage, recipe, origin, sealed=False):
        assert stage == "enumerate" and not sealed
        obj = origin["object"]
        assert task.encode(obj) == raw
        row = task.verify(obj)
        seen.append(row)
        return row

    result = mod.execute("enumerate", state, task, {}, observe, lambda: 5)
    assert result["complete"] and result["evaluations"] == 3
    assert Counter(row["score"] for row in seen) == {0: 2, 2: 1}
    assert result["distinct_classes"] == 3


def test_pilot_counts_raw_valid_law_and_measured_times(tmp_path, monkeypatch):
    mod = worker()
    task = Tokens()
    state = st(tmp_path, pilot_evaluations_min=3, chance_valid_min=4)
    calls = []

    def obs(raw, seed, **kwargs):
        i = len(calls)
        calls.append(raw)
        return {
            "valid": True,
            "key": str(i),
            "score": 100,
            "raw_valid": i % 2 == 0,
            "raw_score": i,
        }

    monkeypatch.setattr(
        mod,
        "calibrate",
        lambda *args: {
            "median_fit_update_seconds": 0.02,
            "median_sample_seconds": 0.005,
        },
    )
    result = mod.execute("pilot", state, task, {}, obs, lambda: 30)
    assert result["complete"] and len(calls) == 7 and result["valid_objects"] == 4
    assert result["chance_p90"] == 6 and result["median_verify_seconds"] > 0
    assert (
        result["median_fit_update_seconds"] == 0.02
        and result["median_sample_seconds"] == 0.005
    )
    assert result["proposed_training_size"] >= 2000


def test_budget_cutoff_blocks_before_first_dispatch(tmp_path):
    mod = worker()
    st0 = st(tmp_path)
    result = mod.execute(
        "pilot",
        st0,
        Tokens(),
        {},
        lambda *a, **kw: pytest.fail("dispatched"),
        lambda: 0,
    )
    assert not result["complete"] and result["evaluations"] == 0


def test_acquisition_feedback_uses_distinct_top_quarter_and_disjoint_roots(tmp_path):
    mod = worker()
    task = Tokens()
    state = st(
        tmp_path,
        run_evaluations_min=8,
        run_evaluations_per_site=1,
        training_min=12,
        training_per_site=1,
        holdout_min=12,
        run_fraction_max=0.5,
    )
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 0,
        "proposed_training_size": 12,
        "median_verify_seconds": 0.00001,
        "public_keys": [],
    }
    seen = []

    def observe(raw, seed, **kwargs):
        row = {
            "valid": True,
            "object": raw,
            "score": int(raw[0][0]),
            "key": str(raw),
            **kwargs["origin"],
        }
        seen.append((row, kwargs["sealed"]))
        return row

    result = mod.execute("acquire", state, task, {}, observe, lambda: 100)
    assert result["complete"]
    train, held = result["training"], result["holdout"]
    assert all(r["valid"] for r in train + held)
    future_probe = result["probe_holdout"]
    assert {r["key"] for r in future_probe}.isdisjoint(r["key"] for r in held)
    assert {r["root"] for r in future_probe}.isdisjoint(r["root"] for r in held)
    assert len({r["key"] for r in train}) == len(train) >= 12 and len(held) >= 12
    assert not ({r["key"] for r in train} & {r["key"] for r in held})
    assert not ({r["root"] for r in train} & {r["root"] for r in held})
    public_keys = {
        r["key"]: r["score"]
        for r, sealed in seen
        if not sealed and r["key"] not in {x["key"] for x in held + future_probe}
    }
    assert (
        sorted([r["score"] for r in train], reverse=True)
        == sorted(public_keys.values(), reverse=True)[: len(public_keys) // 4]
    )
    assert all(v >= 8 for v in Counter(r["root"] for r, _ in seen).values())
    assert result["max_run_fraction"] <= 0.5


def test_learnability_uses_heldout_groups_and_requires_response_for_constant_rewards(
    tmp_path,
):
    mod = worker()
    state = st(tmp_path)
    task = Tokens()

    def rows(prefix):
        return [
            dict(root=f"{prefix}{i}", key=f"{prefix}{i}:{j}", score=1, object=[[i, j]])
            for i in range(10)
            for j in range(4)
        ]

    state["results"]["acquire"] = {
        "complete": True,
        "probe_rows": rows("train"),
        "probe_holdout": rows("unseen"),
    }

    def no_obs(*a, **kw):
        pytest.fail("Learnability invoked verifier")

    result = mod.execute("learnability", state, task, {}, no_obs, lambda: 100)
    assert (
        not result["complete"]
        and "score not learnable" in result["warning"]
        and result["interval"] is None
    )
    state["results"]["learnability"] = result
    ok = mod.execute(
        "learnability",
        state,
        task,
        {"reason": "The reward is constant in this source census."},
        no_obs,
        lambda: 100,
    )
    assert (
        ok["complete"]
        and ok["reason_to_proceed"]
        and ok["probe_id"] == result["probe_id"]
    )


def test_invalid_optimizer_draws_use_contract_failure_loss(tmp_path):
    mod = worker()
    task = Tokens()
    state = st(
        tmp_path,
        run_evaluations_min=2,
        run_evaluations_per_site=1,
        training_min=4,
        training_per_site=1,
        holdout_min=2,
        run_fraction_max=1,
    )
    state["contract"]["score"] = {"invalid": -7}
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 1,
        "median_verify_seconds": 0.001,
    }
    seen = []

    def observe(raw, seed, **kw):
        seen.append(1)
        return {"valid": False, "score": -7, "key": None}

    result = mod.execute(
        "acquire", state, task, {}, observe, lambda: 5 if len(seen) < 1 else 0
    )
    assert result["interrupted_root"]["losses"] == [7] and result["evaluations"] == 1


def test_calibration_timeout_retains_paid_chance_evidence(tmp_path, monkeypatch):
    mod = worker()
    state = st(tmp_path, pilot_evaluations_min=1, chance_valid_min=1)

    def timeout(*args):
        raise TimeoutError("no sample time left")

    monkeypatch.setattr(mod, "calibrate", timeout)
    result = mod.execute(
        "pilot",
        state,
        Tokens(),
        {},
        lambda *_a, **_k: {
            "raw_valid": True,
            "raw_score": 2,
            "key": "a",
            "valid": True,
        },
        lambda: 1,
    )
    assert (
        result["evaluations"] == 1
        and not result["complete"]
        and "calibration" in result["reason"]
    )


def test_acquire_uses_pilot_sizing_if_affordable(tmp_path):
    mod = worker()
    task = Tokens()
    state = st(
        tmp_path,
        run_evaluations_min=8,
        run_evaluations_per_site=1,
        training_min=8,
        training_per_site=1,
        holdout_min=4,
        run_fraction_max=1,
    )
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 0,
        "proposed_training_size": 26,
        "median_verify_seconds": 1.0e-5,
    }

    def observe(raw, seed, **kw):
        return {"valid": True, "score": raw[0][0], "object": raw, "key": str(raw)}

    result = mod.execute("acquire", state, task, {}, observe, lambda: 30)
    assert result["complete"] and len(result["training"]) >= 26


def test_constant_probe_timeout_cannot_be_approved_without_measurement(tmp_path):
    mod = worker()
    state = st(tmp_path)
    task = Tokens()

    def rows(prefix):
        return [
            dict(
                root=f"{prefix}{i}",
                key=f"{prefix}{i}:{j}",
                score=i + j,
                object=[[i, j]],
            )
            for i in range(12)
            for j in range(4)
        ]

    state["results"]["acquire"] = {
        "complete": True,
        "probe_rows": rows("train"),
        "probe_holdout": rows("held"),
    }
    budget = iter([10, 0])
    failed = mod.execute("learnability", state, task, {}, None, lambda: next(budget, 0))
    assert not failed["complete"]
    state["results"]["learnability"] = failed
    result = mod.execute(
        "learnability", state, task, {"reason": "continue"}, None, lambda: 0
    )
    assert not result["complete"] and result["reason"] == "time_budget"


def test_source_preflight_reuses_only_matching_measured_configuration(tmp_path):
    from agenticdd.core.profile import floor_profile

    mod = worker()
    st0 = st(tmp_path)
    st0["profile"] = floor_profile()
    st0["contract"]["budget"].update(cpu_count=1, gpu_count=0)
    task = Tokens()
    ident = mod.calibration_id(st0, task)
    measured = {
        "calibration_id": ident,
        "median_verify_seconds": 3,
        "median_fit_update_seconds": 0.02,
        "median_sample_seconds": 0.01,
        "batch_size": 64,
        "distinct_fraction": 1.0,
        "valid_objects": 1000,
        "evaluations": 1000,
        "elapsed_seconds": 3000.0,
    }
    q = mod.feasibility_quote(st0, task, measured)
    assert q["status"] == "estimated_insufficient" and q["live_proposals"] == 128000
    assert q["minimum_fit_updates"] == 5000 and q["source_evaluations"] >= 8500
    assert (
        q["live_seconds"] >= 128000 * 3
        and q["suggested_wall_seconds"] >= q["live_seconds"]
    )
    assert "CPU" in q["resource_basis"]
    st0["codec"] = "other"
    assert (
        mod.feasibility_quote(st0, task, measured)["status"] == "calibration_mismatch"
    )


def test_source_alternate_codec_couples_coordinates_and_preserves_design_and_prior():
    from agenticdd.core.source_codecs import with_codecs

    class Task(Tokens):
        def categorical_raw(self, labels):
            return [list(labels)]

        def repair(self, raw, repair, seed):
            return raw

    original = Task()
    base = with_codecs(original)
    codec = base.codecs["adjacent-differences-v1"](base)
    assert codec.encode([[12, 15]]) == [[12, 3]] and codec.encode([[13, 15]]) == [
        [13, 2]
    ]
    for seed in range(10):
        obj = original.prior(seed)
        assert codec.decode(codec.encode(obj)) == obj
        assert codec.decode(codec.prior(seed)) == obj
        assert codec.repair(codec.encode(obj), {}, seed) == obj


def test_pilot_reports_measured_budget_shortfall_before_acquisition(
    tmp_path, monkeypatch
):
    from agenticdd.core.profile import floor_profile

    mod = worker()
    st0 = st(tmp_path)
    st0["profile"] = dict(floor_profile(), pilot_evaluations_min=1, chance_valid_min=1)
    task = Tokens()
    monkeypatch.setattr(
        mod,
        "calibrate",
        lambda *args: {
            "batch_size": 64,
            "median_fit_update_seconds": 3.0,
            "median_sample_seconds": 0.02,
        },
    )
    result = mod.execute(
        "pilot",
        st0,
        task,
        {},
        lambda *args, **kwargs: {
            "raw_valid": True,
            "raw_score": 2,
            "key": "a",
            "valid": True,
        },
        lambda: 1.0,
    )
    assert (
        result["reason"] == "estimated_insufficient_budget"
        and result["evaluations"] == 1
        and not result["complete"]
    )
    assert result["feasibility"]["suggested_wall_seconds"] >= 15000


def test_large_staircase_chance_sampling_is_uniform_over_raw_valid_objects(
    tmp_path, monkeypatch
):
    from scipy.stats import chisquare
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).parents[1]
        / "examples/discovery/packages/h-vector/cf_h_vector.py"
    )
    spec = importlib.util.spec_from_file_location("v4_hvector_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mod = worker()
    state = st(tmp_path, pilot_evaluations_min=200, chance_valid_min=1000)
    contract = {
        "name": "h-vector",
        "width": 16,
        "height": 16,
        "degree": 15,
        "equivalence": "hilbert-function",
        "representation": "categorical",
    }
    task = module.Task(contract)
    state["contract"]["design_type"] = contract
    monkeypatch.setattr(
        mod,
        "calibrate",
        lambda *args: {
            "median_fit_update_seconds": 0.01,
            "median_sample_seconds": 0.001,
        },
    )

    def observe(raw, seed, **kw):
        obj = {"heights": raw[0]}
        assert task.admissible(obj, {})
        row = task.verify(obj)
        return dict(row, raw_valid=True, raw_score=row["score"])

    result = mod.execute("pilot", state, task, {}, observe, lambda: 10)
    assert result["evaluations"] == 1000 and result["valid_objects"] == 1000
    assert (
        result["chance_law"] == "uniform nonempty staircase objects"
        and len(result["chance_score_counts"]) > 1
    )
    task = module.Task(dict(contract, width=2, height=2, degree=2))
    masses = Counter()
    for i in range(5000):
        raw, _ = mod.chance_draw(task, task.specification, i)
        masses[tuple(raw[0])] += 1
    assert (
        set(masses) == {(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)}
        and chisquare(list(masses.values())).pvalue > 0.001
    )


def test_learnability_holdout_root_cannot_learn_from_known_public_labels(tmp_path):
    m = worker()
    state = st(
        tmp_path,
        run_evaluations_min=4,
        run_evaluations_per_site=1,
        training_min=4,
        training_per_site=1,
        holdout_min=2,
    )
    state["contract"]["score"] = {"invalid": -9}
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 1,
        "public_keys": ["known"],
        "median_verify_seconds": 0.001,
    }
    seen = []

    def observe(raw, seed, **kw):
        seen.append(1)
        return dict(key="known", valid=True, object=raw, score=123)

    result = m.execute(
        "acquire", state, Tokens(), {}, observe, lambda: 0 if seen else 500
    )
    assert result["interrupted_root"]["losses"] == [9]


def test_resume_preserves_optimizer_trajectory_and_measures_actual_completed_lengths(
    tmp_path,
):
    from pathlib import Path
    import hashlib
    import json

    m = worker()
    task = Tokens()
    state = st(
        tmp_path,
        run_evaluations_min=8,
        run_evaluations_per_site=1,
        training_min=5,
        training_per_site=1,
        holdout_min=4,
        run_fraction_max=1,
    )
    state["contract"]["score"] = {"invalid": -1}
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 0,
        "median_verify_seconds": 0.00001,
    }
    seen = []

    def observe(raw, seed, **kw):
        seen.append((kw["origin"]["root"], kw["origin"]["step"]))
        return dict(valid=True, key=str(raw), object=raw, score=raw[0][0])

    first = m.execute(
        "acquire", state, task, {}, observe, lambda: 5 if len(seen) < 3 else 0
    )
    assert not first["complete"] and first["interrupted_run_evaluations"] == 3
    state["results"]["acquire"] = first
    complete = m.execute("acquire", state, task, {}, observe, lambda: 60)
    assert complete["complete"] and complete["actual_min_run_evaluations"] == 8
    assert len(set(seen)) == len(seen) == complete["evaluations"]
    for root in complete["roots"]:
        data = (
            Path(state["root"]) / "source-roots" / root["trace_sha256"]
        ).read_bytes()
        assert hashlib.sha256(data).hexdigest() == root["trace_sha256"]
        rec = json.loads(data)
        assert len(rec["losses"]) == len(rec["raw_digests"]) == 8


def test_pilot_recovery_accounts_prior_valid_attempts_instead_of_reverifying(
    tmp_path, monkeypatch
):
    m = worker()
    state = st(tmp_path, pilot_evaluations_min=3, chance_valid_min=4)
    task = Tokens()
    seeds = []
    monkeypatch.setattr(
        m,
        "calibrate",
        lambda *a: {"median_fit_update_seconds": 0.001, "median_sample_seconds": 0.001},
    )

    def observe(raw, seed, **kw):
        seeds.append(seed)
        return {"valid": True, "raw_valid": True, "key": str(seed), "raw_score": 1}

    first = m.execute(
        "pilot", state, task, {}, observe, lambda: 5 if len(seeds) < 2 else 0
    )
    state["results"]["pilot"] = first
    last = m.execute("pilot", state, task, {}, observe, lambda: 5)
    assert last["evaluations"] == 4 == len(seeds) == len(set(seeds))


def test_deadline_between_optimizer_ask_and_verifier_retains_completed_prefix(tmp_path):
    m = worker()
    state = st(
        tmp_path,
        run_evaluations_min=2,
        run_evaluations_per_site=1,
        training_min=4,
        training_per_site=1,
        holdout_min=2,
    )
    state["contract"]["score"] = {"invalid": -9}
    state["results"]["pilot"] = {
        "complete": True,
        "chance_p90": 1,
        "median_verify_seconds": 0.001,
    }
    running = [True]
    seen = []

    def observe(raw, seed, **kw):
        if seen:
            running[0] = False
            raise TimeoutError("resource cap expired before verifier dispatch")
        seen.append(seed)
        return dict(valid=True, key="returned", object=raw, score=13)

    result = m.execute("acquire", state, Tokens(), {}, observe, lambda: int(running[0]))
    assert result["interrupted_run_evaluations"] == 1 and result["evaluations"] == 1


def test_partial_pilot_projects_wall_needed_for_its_chance_floor(tmp_path, monkeypatch):
    mod = worker()
    task = Tokens()
    state = st(tmp_path)
    cfg = mod.defaults("pilot", state, task)
    cfg.update(evaluations=200, chance_objects=1000)
    calls = 0

    def observe(*args, **kwargs):
        nonlocal calls
        calls += 1
        return dict(valid=True, key=str(calls), raw_valid=True, raw_score=2)

    # Two observations in one second, both valid. Meeting the chance count at
    # that rate takes 500 seconds, which is 1% of a 50,000-second allocation.
    ticks = iter([0, 0, 0.5, 0.5, 1, 1, 1])
    monkeypatch.setattr(mod, "perf_counter", lambda: next(ticks))
    result = mod.execute("pilot", state, task, cfg, observe, lambda: float(calls < 2))
    assert not result["complete"]
    quote = result["feasibility"]
    assert quote["pilot_only"]
    assert quote["suggested_wall_seconds"] == 50000
    assert quote["assumed_valid_per_second"] == 2
    assert quote["complete_campaign_estimate"] is None
