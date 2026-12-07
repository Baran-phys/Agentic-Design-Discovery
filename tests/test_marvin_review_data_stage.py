"""Per-run selection, exact medians and the data-stage physical quote."""

from collections import Counter
from fractions import Fraction

from agenticdd.core import source
from agenticdd.core.profile import floor_profile
from agenticdd.marvin.numeric import pilot_price, split_elites
from test_core_source import Tokens, st


def population(prefix, runs, scores):
    return [
        dict(
            root=f"{prefix}:{r}", key=f"{prefix}/{r}/{i}", score=s, valid=True, object=i
        )
        for r in range(runs)
        for i, s in enumerate(scores)
    ]


def test_elite_threshold_uses_the_capped_training_runs_before_thresholding_other_splits():
    profile = floor_profile(6)
    assert (
        profile["train_per_run_max"],
        profile["reference_per_run_max"],
        profile["elite_reference_runs_min"],
    ) == (10, 2, 1000)
    train = population("train", 4, range(16))
    val = population("val", 5, range(10, 26))
    ref = population("ref", 8, range(10, 26))
    result = split_elites(train, val, ref, [], profile)
    # The ten best per training run are 6..15. Ten out of forty survive and the cutoff is 13.
    assert len(result["training"]) == 10 and result["elite_threshold"] == 13
    assert len(result["holdout"]) == 50 and len(result["elite_reference"]) == 16
    for split, budget in [("holdout", 10), ("elite_reference", 2)]:
        rows = result[split]
        assert min(row["score"] for row in rows) >= 13
        assert max(Counter(row["root"] for row in rows).values()) == budget


def test_source_stops_at_requested_size_and_preserves_a_large_half_integer_median(
    tmp_path,
):
    p = floor_profile(6)
    p.update(
        training_min=4,
        training_per_site=1,
        holdout_min=2,
        holdout_fraction=0.1,
        run_evaluations_min=4,
        run_evaluations_per_site=1,
        elite_reference_min=2,
        elite_reference_runs_min=2,
        train_per_run_max=4,
        reference_per_run_max=1,
        run_fraction_max=1,
    )
    state = st(tmp_path)
    state.update(profile=p)
    state["contract"]["score"] = {"invalid": -1}
    state["contract"]["budget"]["cpu_count"] = 1
    state["results"]["pilot"] = dict(
        chance_p90=0,
        complete=True,
        proposed_training_size=8000000,
        median_verify_seconds=0.001,
    )
    base = 2**60

    def observe(raw, seed, *, origin, sealed, **kw):
        idx = int(origin["root"].split(":")[1])
        score = base + (idx % 2 if origin["split"] == "train" else 100)
        return dict(
            key=f"{idx}/{origin['step']}",
            object=raw,
            score=score,
            valid=True,
            sealed=sealed,
        )

    # Distinct large integer scores, with no exactly representable floating midpoint.
    previous = population("train", 4, range(4))
    for i, row in enumerate(previous):
        row["score"] = base + i
    state["results"]["acquire"] = {"probe_rows": previous}
    result = source.execute("acquire", state, Tokens(), {}, observe, lambda: 30.0)
    assert (
        result["complete"]
        and len(result["training"]) == result["proposed_training_size"] == 4
    )
    scores = sorted(r["score"] for r in result["training"])
    assert (
        Fraction(result["training_median"])
        == Fraction(scores[1] + scores[2], 2)
        == base + Fraction(27, 2)
    )
    assert result["split_run_counts"]["elite_reference"] >= 2


def test_cube21_price_accounts_for_run_caps_parallelism_refits_and_nft():
    p = floor_profile(6)
    state = dict(
        profile=p,
        dimension=63,
        contract={"budget": dict(wall_seconds=86400, cpu_count=16, gpu_count=1)},
    )
    pilot = dict(
        calibration_id="demo",
        median_fit_update_seconds=0.01,
        median_sample_seconds=0.001,
        median_verify_seconds=0.001,
        median_nft_update_seconds=0.25,
    )
    quote = pilot_price(state, pilot, 12600, 1260, 0.001, 1, 984375, 98438)
    assert quote["source_runs_by_split"] == {
        "training": 5040,
        "holdout": 504,
        "elite_reference": 4000,
        "probe_holdout": 8,
    }
    assert quote["source_evaluations"] == 9552 * 1260
    assert quote["source_workers"] == 16
    assert quote["nft_seconds"] == 2500 and quote["refit_seconds"] == 39 * 98438 * 0.01
    assert (
        quote["nominal_post_seconds"] >= quote["refit_seconds"] + quote["nft_seconds"]
    )
    discovery = pilot_price(
        {**state, "mode": "discovery"}, pilot, 12600, 1260, 0.001, 1, 984375, 98438
    )
    assert discovery["refit_seconds"] == 40 * 98438 * 0.01


def test_two_optimizer_processes_verify_and_report_their_independent_runs(
    tmp_path, monkeypatch
):
    from agenticdd.core import runtime
    from test_marvin_cube21_release import cube21

    state = st(tmp_path)
    contract = cube21()
    state.update(
        profile=floor_profile(6),
        contract=contract,
        admission=None,
        reward_bounds=contract["score"]["bounds"],
        invalid_reward=-1,
    )
    state["profile"].update(
        training_min=4,
        training_per_site=0,
        holdout_min=2,
        holdout_fraction=0.1,
        run_evaluations_min=4,
        run_evaluations_per_site=0,
        elite_reference_min=2,
        elite_reference_runs_min=2,
        train_per_run_max=4,
        reference_per_run_max=1,
        run_fraction_max=1,
    )
    state["results"]["pilot"] = dict(
        chance_p90=0, complete=True, median_verify_seconds=0.001
    )
    task = runtime._task(state)
    checked = 0

    def observe(raw, seed, *, origin, sealed, preverified, **kw):
        nonlocal checked
        assert preverified[0] == runtime._raw_object(task, raw)
        assert preverified[3]["score"] == task.verify(preverified[2])["score"]
        checked += 1
        return dict(preverified[3], sealed=sealed)

    monkeypatch.setattr(
        runtime,
        "_verify_proposal",
        lambda *args: (_ for _ in ()).throw(
            AssertionError("parent verified a worker proposal")
        ),
    )
    result = source.execute("acquire", state, task, {}, observe, lambda: 30.0)
    assert result["complete"] and result["evaluations"] == checked
    assert result["workers"] == 2 and result["split_run_counts"]["elite_reference"] >= 2
    assert all(r["observed_evaluations"] == 4 for r in result["roots"])


def test_a_shared_top_design_consumes_a_slot_in_each_run():
    from agenticdd.marvin.numeric import per_run_candidates

    rows = [
        dict(key=key, root=run, score=score)
        for run, key, score in [
            ("a", "shared", 100),
            ("b", "shared", 100),
            ("a", "second-a", 3),
            ("a", "third-a", 2),
            ("b", "second-b", 3),
            ("b", "third-b", 2),
        ]
    ]
    assert {r["key"] for r in per_run_candidates(rows, 2)} == {
        "shared",
        "second-a",
        "second-b",
    }


def test_marvin_can_extend_using_only_training_size_and_the_validation_share_follows(
    tmp_path,
):
    from agenticdd.core import runtime
    from test_marvin_cube21_release import cube21

    c = cube21()
    runtime.create(tmp_path, c, development=True, mode="qualification")
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
    state["phase"] = "acquire"
    cfg = runtime._settings(
        state, runtime._task(state), "acquire", {"training_size": 18000}
    )
    assert cfg["holdout_size"] == 1800


def test_first_fit_retains_the_exact_corpus_size_with_an_elite_prior_and_wide_validation():
    from agenticdd.core.flow import _fit_rows

    train = population("train", 2, range(3))
    state = {
        "profile": floor_profile(6),
        "results": {
            "acquire": dict(
                training=train, holdout=population("valid", 5, [0]), elite_threshold=0
            )
        },
        "prior": [dict(root="prior", key="special", score=50, object=0, valid=True)],
    }
    result = _fit_rows(state)
    assert len(result) == 6 and "special" in {r["key"] for r in result}


def test_first_fit_does_not_materialize_millions_of_unselected_optimizer_objects(
    monkeypatch,
):
    from agenticdd.core import ledger, runtime

    state = dict(profile=floor_profile(6), contract={"discovery_protocol": 6})

    def unused(*args):
        raise AssertionError("The initial fit read the entire public ledger")

    monkeypatch.setattr(ledger, "eligible", unused)
    runtime._hydrate(None, state, "fit")
    assert not state.get("eligible_rows")


def test_trimming_a_heldout_split_preserves_its_distinct_run_floor():
    from agenticdd.marvin.data_stage import take_split

    rows = population("validation", 2, [1, 2, 3])
    rows[0]["score"] = 99
    rows[1]["score"] = 98
    selected = take_split(rows, size=2, min_runs=2)
    # Which design represents a run must not depend on its reward (the split is a fair sample).
    assert len(selected) == 2
    assert len({row["root"] for row in selected}) == 2


def test_a_worker_fault_retains_completed_and_partial_optimizer_prefixes_for_retry(
    tmp_path,
):
    p = floor_profile(6)
    p.update(
        training_min=4,
        training_per_site=0,
        holdout_min=2,
        holdout_fraction=0.1,
        run_evaluations_min=4,
        run_evaluations_per_site=0,
        elite_reference_min=2,
        elite_reference_runs_min=2,
        train_per_run_max=4,
        reference_per_run_max=1,
        run_fraction_max=1,
    )
    state = st(tmp_path)
    state.update(profile=p)
    state["contract"]["score"] = {"invalid": -1}
    state["results"]["pilot"] = dict(
        chance_p90=0, complete=True, median_verify_seconds=0.001
    )
    seen = set()

    def observe(raw, seed, *, origin, sealed, **kwargs):
        if len(seen) == 6 and not state.get("retry"):
            raise ArithmeticError("injected independent optimizer failure")
        slot = (origin["root"], origin["step"])
        assert slot not in seen
        seen.add(slot)
        return dict(key=str(slot), object=raw, valid=True, score=1, sealed=sealed)

    import pytest

    with pytest.raises(ArithmeticError):
        source.execute("acquire", state, Tokens(), {}, observe, lambda: 30.0)
    partial = state["results"]["acquire"]
    assert (
        partial["completed_roots"] == 1 and partial["interrupted_run_evaluations"] == 2
    )
    state["retry"] = True
    result = source.execute("acquire", state, Tokens(), {}, observe, lambda: 30.0)
    assert result["complete"] and len(seen) == result["evaluations"]
