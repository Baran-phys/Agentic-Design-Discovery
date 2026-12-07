"""Numerical gates of protocol 6, using the shipped policy and independent data runs."""

from collections import Counter
import math
import pytest
import torch

from agenticdd.core import field, flow, source
from agenticdd.core.profile import floor_profile
from test_core_flow import BinarySites, Vector, setup


def state6(tmp_path):
    state = setup(tmp_path)
    state["profile"] = floor_profile(6)
    state["contract"]["discovery_protocol"] = 6
    state["results"]["acquire"]["elite_threshold"] = 0
    return state


@pytest.mark.parametrize("task", [BinarySites(), Vector()])
@pytest.mark.parametrize("kind", ["ordered", "set"])
def test_protocol_six_transformer_geometry_and_passes(tmp_path, task, kind):
    state = state6(tmp_path)
    state["contract"]["design_type"]["kind"] = kind
    cfg = flow.defaults("fit", state, task)
    assert (cfg["width"], cfg["depth"], cfg["heads"], cfg["lr"], cfg["batch_size"]) == (
        256,
        2,
        8,
        1e-4,
        128,
    )
    assert cfg["updates"] == math.ceil(10000 * 2000 / 128)
    assert cfg["model"] == ("set_attention" if kind == "set" else "sequence_attention")
    with pytest.raises(ValueError, match="heads"):
        flow.validate("fit", state, task, {**cfg, "heads": 4})
    resolved = flow.bind_geometry(task, state["contract"]["design_type"])
    model = field.make_field(field.architecture(resolved, cfg), "cpu")
    assert any(
        isinstance(layer, torch.nn.MultiheadAttention) for layer in model.modules()
    )
    assert (
        getattr(model, "position", None) is not None
        if kind == "ordered"
        else not hasattr(model, "position") or model.position is None
    )


def test_archived_v6_split_filters_at_one_threshold_and_applies_marvin_cap():
    from agenticdd.marvin.numeric import split_elites

    def rows(prefix, count, score):
        return [
            dict(
                key=f"{prefix}-{i}",
                valid=True,
                score=score(i),
                object=i,
                root=f"{prefix}-run-{i % 20}",
            )
            for i in range(count)
        ]

    public = rows("opt", 400, lambda i: i)
    validation = rows("val", 300, lambda i: i + 200)
    reference = rows("ref", 300, lambda i: i + 200)
    marvins = rows("user", 100, lambda i: 1000 - i)
    archived = floor_profile(6)
    archived.pop("train_per_run_max")
    result = split_elites(public, validation, reference, marvins, archived)
    assert result["elite_threshold"] == 300
    assert {r["root"].split("-")[0] for r in result["holdout"]} == {"val"}
    assert {r["root"].split("-")[0] for r in result["elite_reference"]} == {"ref"}
    assert min(r["score"] for r in result["holdout"] + result["elite_reference"]) == 300
    assert len(result["training"]) == 111
    assert result["marvin_training_count"] == 11


def test_radius_best_is_novel_and_counts_once_per_parent():
    from agenticdd.marvin.numeric_sampling import arm_metrics

    def row(k, v):
        return {"key": k, "score": v, "valid": True}

    groups = [
        (row("p", 4), [row("seen", 5), row("new", 4)]),
        (row("q", 3), [row("a", 3), row("b", 3)]),
    ]
    m = arm_metrics(groups, {"p", "q", "seen"})
    assert m["novel_best_child_at_least_parent"] == 0.5
    assert m["validity"] == 1


def test_resolution_uses_point_estimate_and_full_minimum():
    from agenticdd.marvin.numeric_sampling import resolution_decision

    p = floor_profile(6)
    left = [0, 1] * 1024
    assert resolution_decision(left, list(reversed(left)), p)["passed"]
    assert not resolution_decision(left[:-1], list(reversed(left[:-1])), p)["passed"]
    assert not resolution_decision(left, [1] * 2048, p)["passed"]


def test_capture_calibration_dominance_and_copy_guard():
    from agenticdd.marvin.numeric_capture import decide

    def row(k, s, r):
        return dict(key=k, valid=True, score=s, root=r)

    ref = [row(f"r{i}", i % 2, i // 100) for i in range(2000)]
    samples = [dict(row(f"s{i}", i % 2, 0), group=i) for i in range(512)]
    p = floor_profile(6)
    assert decide(ref, samples, set(), p, seed=1)["decision"] == "pass"
    better = [dict(r, score=3) for r in samples]
    assert decide(ref, better, set(), p, seed=1)["decision"] == "pass_shift_reported"
    assert not decide(ref, better, {r["key"] for r in better}, p, seed=1)["passed"]
    assert not decide(ref, [dict(r, key="copied") for r in better], set(), p, seed=1)[
        "passed"
    ]
    assert (
        decide(ref, [dict(r, score=-1) for r in samples], set(), p, seed=1)["decision"]
        == "fail"
    )
    assert decide(ref, samples[:128], set(), p, seed=1)["decision"] == "inconclusive"


def test_marvin_and_sealed_rows_are_filtered_on_refit(tmp_path):
    state = state6(tmp_path)
    data = state["results"]["acquire"]
    data["elite_threshold"] = 4
    data["elite_reference"] = [dict(key="secret", score=100, valid=True)]
    state["eligible_rows"] = [
        dict(key=k, score=s, valid=True, stage=stage)
        for k, s, stage in [
            ("secret", 100, "live"),
            ("unapproved", 99, "propose_design"),
            ("cold", 1, "live"),
            ("good", 6, "live"),
        ]
    ]
    state["marvin_candidates"] = [dict(key="stripped-origin", score=99, valid=True)]
    state["eligible_rows"].append(state["marvin_candidates"][0])
    keys = {r["key"] for r in flow._fit_rows(state, True)}
    assert "good" in keys and not keys.intersection(
        {"secret", "unapproved", "cold", "stripped-origin"}
    )


def test_sampling_floor_defaults_and_trial_length(tmp_path):
    state = state6(tmp_path)
    task = BinarySites()
    cfg = flow.defaults("screen", state, task)
    assert (cfg["steps"], cfg["resolution_draws"], cfg["parents"], cfg["children"]) == (
        64,
        2048,
        200,
        8,
    )
    assert cfg["radius_grid"] == [0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.65]
    assert flow.defaults("capture", state, task)["draws"] == 512
    assert flow.defaults("live", state, task)["iterations"] == 250
    for action, bad in [("live", 501), ("trial", 51)]:
        with pytest.raises(ValueError, match="iterations"):
            flow.validate(
                action,
                state,
                task,
                {**flow.defaults(action, state, task), "iterations": bad},
            )


def test_adviser_trusts_only_real_equal_length_v6_trials(tmp_path):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "binary"}, constraints={})
    state["launch_recipe"] = {
        "radius": 0.10,
        "steps": 64,
        "sampler": "categorical",
        "constraints": {},
    }
    state["results"]["screen"] = {
        "sampler": {k: v for k, v in state["launch_recipe"].items() if k != "radius"}
    }
    state["results"]["capture"] = {"launch_digest": "certified-launch"}
    cfg = flow.defaults("trial", state, BinarySites())
    for i in range(8):
        result = dict(
            complete=True,
            scope="certified-launch",
            updates=int(i < 7),
            iterations=50,
            trial_value=float(i),
        )
        state["history"].append(
            dict(action="trial", settings={**cfg, "lr": 1e-4 * (i + 1)}, result=result)
        )
    advice = flow.advise("live", state, BinarySites())
    assert (
        advice["scope"] == "certified-launch"
        and advice["observations"] == 7
        and not advice["trusted"]
    )


def test_no_v6_live_draw_without_frozen_matching_capture(tmp_path):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "binary"}, constraints={})
    state["results"]["fit"] = {
        "checkpoint": "a" * 64,
        "complete": True,
        "corpus": "b" * 64,
    }
    state["results"]["capture"] = {"passed": True, "launch_digest": "wrong"}
    state["results"]["screen"] = {
        "sampler": {"sampler": "categorical", "steps": 64, "constraints": {}},
        "source_fit_checkpoint": "a" * 64,
        "selected_checkpoint": "a" * 64,
    }
    state["launch_recipe"] = {"radius": 0.1, **state["results"]["screen"]["sampler"]}
    cfg = flow.defaults("live", state, BinarySites())
    with pytest.raises(ValueError, match="launch|capture|recipe"):
        flow.execute("live", state, BinarySites(), cfg, None, lambda: 5)


def test_optional_move_binds_to_the_committed_kernel(tmp_path):
    from agenticdd.core import moves
    from test_core_moves import case, args

    state, task = case(tmp_path)
    state["profile"] = floor_profile(6)
    state["contract"]["discovery_protocol"] = 6
    state["frozen_recipe"] = {
        "radius": 0.10,
        "steps": 64,
        "sampler": "categorical",
        "constraints": {},
    }
    state["launch_recipe"] = {**state["frozen_recipe"], "radius": 0.3}
    with pytest.raises(ValueError, match="frozen"):
        moves.execute(
            "move_trial",
            state,
            task,
            args(),
            lambda *a, **k: pytest.fail("unvalidated sampler"),
            lambda: 1,
        )


def test_pilot_projection_includes_reference_sweep_and_reserve(tmp_path):
    state = state6(tmp_path)
    state["contract"]["budget"] = {"wall_seconds": 1000, "cpu_count": 1, "gpu_count": 0}
    pilot = dict(
        calibration_id=source.calibration_id(state, BinarySites()),
        batch_size=128,
        median_verify_seconds=0.0001,
        median_fit_update_seconds=0.001,
        median_nft_update_seconds=0.002,
        median_sample_seconds=0.0001,
        elapsed_seconds=1,
        distinct_fraction=1,
    )
    quote = source.feasibility_quote(state, BinarySites(), pilot)
    assert quote["reserve_seconds"] == 300
    assert quote["source_evaluations"] >= 52000
    assert quote["screen_sweep_slots"] == 7 * 200 * 8 * 3
    assert quote["minimum_fit_updates"] == math.ceil(10000 * 10000 / 128)
    assert quote["status"] == "estimated_insufficient"


def test_real_optimizer_step_does_not_admit_a_partial_fit(tmp_path):
    from test_core_flow import distinct_rows

    state = state6(tmp_path)
    state["results"]["acquire"].update(
        training=distinct_rows(0, 10000),
        holdout=[
            dict(r, root=f"validation:{i % 10}")
            for i, r in enumerate(distinct_rows(16000, 1000))
        ],
    )
    cfg = flow.defaults("fit", state, BinarySites())
    left = iter([10, 10, 0])
    torch.set_num_threads(1)
    receipt = flow.execute(
        "fit", state, BinarySites(), cfg, None, lambda: next(left, 0)
    )
    assert receipt["updates"] == 1 and receipt["examples_processed"] == 128
    assert (
        receipt["completed_passes"] == 0
        and not receipt["complete"]
        and receipt["checkpoint"] is None
    )
    assert receipt["architecture"]["backend"] == "transformer"


def test_full_shuffled_epochs_even_across_minibatch_boundary():
    from agenticdd.marvin.numeric_fit import Passes

    sampler = Passes(101, torch.Generator().manual_seed(7))
    draws = torch.cat([sampler.take(64) for _ in range(6)]).tolist()
    for start in range(0, 303, 101):
        assert sorted(draws[start : start + 101]) == list(range(101))


def test_screen_observes_every_arm_then_formal_capture_uses_new_seeds(
    tmp_path, monkeypatch
):
    from agenticdd.marvin import numeric_sampling
    from test_core_flow import distinct_rows

    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    task = BinarySites()
    train = distinct_rows(0, 10000)
    for r in train:
        r["score"] = 0
    data = state["results"]["acquire"]
    data.update(
        training=train,
        holdout=[],
        elite_reference=[
            dict(r, root=f"ref:{i % 20}", score=0)
            for i, r in enumerate(distinct_rows(12000, 2000))
        ],
    )
    state["results"]["fit"] = dict(
        complete=True,
        checkpoint="fixture-kernel",
        corpus=flow._store_corpus(state, train),
        selection_candidates=[{"checkpoint": "fixture-kernel"}],
    )
    counts = Counter()
    formal_parents = []

    def sample(
        self,
        task,
        checkpoint,
        parent,
        radius,
        seeds,
        mode,
        steps,
        constraints,
        *,
        zero=False,
    ):
        if zero:
            return [task.encode(parent) for _ in seeds]
        return [[[1, *[int(c) for c in format(s % 16384, "014b")]]] for s in seeds]

    def observe(raw, seed, *, stage, recipe, origin, sealed=False):
        counts[stage, origin.get("phase"), origin.get("arm")] += 1
        if stage == "capture":
            formal_parents.append(origin["parent_key"])
        return dict(
            score=raw[0][0],
            object=raw[0],
            valid=True,
            key=str(raw[0]),
            sealed=False,
            origin=origin,
        )

    monkeypatch.setattr(numeric_sampling.field, "load", lambda root, key: key)
    monkeypatch.setattr(numeric_sampling.field.Policy, "sample_many", sample)
    screen = flow.execute(
        "screen",
        state,
        task,
        flow.defaults("screen", state, task),
        observe,
        lambda: 100000,
    )
    assert (
        screen["resolution_pass"]
        and screen["plausible"]
        and screen["probe_radius"] == 0.05
    )
    assert all(
        counts["screen", "radius_sweep", arm] == 7 * 200 * 8
        for arm in ("learned", "zero_field", "random_edit")
    )
    assert (
        counts["screen", "step_check", "resolution"]
        == counts["screen", "step_check", "doubled"]
        == 2048
    )
    state["results"]["screen"] = screen
    state["launch_recipe"] = {**screen["sampler"], "radius": screen["probe_radius"]}
    # A new public row is available to the buffer but was never in this fit.
    # It must not enter the draw population or inflate its reported mean.
    data["training"] = [*train, dict(distinct_rows(15000, 1)[0], score=10**9)]
    capture = flow.execute(
        "capture",
        state,
        task,
        flow.defaults("capture", state, task),
        observe,
        lambda: 100000,
    )
    assert capture["passed"] and capture["decision"] == "pass_shift_reported"
    assert capture["children_per_parent"] == 1 and capture["parent_groups"] == 512
    assert len(set(formal_parents)) == 512
    assert set(formal_parents) <= {r["key"] for r in train}
    assert capture["training_mean_reward"] == capture["parent_mean_reward"] == 0
    assert counts["capture", "formal_panel", "learned"] == 512 and capture[
        "sample_score_counts"
    ] == {"1": 512}


def test_smac_can_vary_children_at_equal_cost_after_a_larger_probe(tmp_path):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    state["launch_recipe"] = {
        "radius": 0.1,
        "steps": 64,
        "sampler": "categorical",
        "constraints": {},
    }
    state["results"]["capture"] = {"launch_digest": "baseline"}
    state["results"]["screen"] = {"radius_sweep": {"grid": [0.05, 0.1, 0.3]}}
    state["results"]["group_probe"] = {
        "passed": True,
        "settings": {"groups": 32, "children": 8, "radius": 0.1},
    }
    advice = flow.advise("trial", state, BinarySites())
    assert advice["equal_cost_geometries"] == [
        {"children": 8, "groups": 32},
        {"children": 16, "groups": 16},
    ]
    assert advice["settings"]["groups"] * advice["settings"]["children"] == 256


def test_marvin_live_request_can_reach_block_cap(tmp_path):
    state = state6(tmp_path)
    task = BinarySites()
    cfg = flow.defaults("live", state, task)
    flow.validate("live", state, task, {**cfg, "iterations": 500})


def test_archived_acquisition_resumes_and_preserves_four_disjoint_run_sets(tmp_path):
    from test_core_source import Tokens

    task = Tokens()
    state = state6(tmp_path)
    state["profile"].pop("train_per_run_max")  # frozen pre-cap v6 campaign
    state["root"] = str(tmp_path)
    state["contract"]["score"] = {"invalid": -1}

    def cohort(first, n, split, runs):
        out = []
        for i in range(first, first + n):
            obj = [[i // 5000, i % 5000]]
            out.append(
                dict(
                    valid=True,
                    key=str(obj),
                    score=0,
                    object=obj,
                    root=f"{split}:{i % runs}",
                )
            )
        return out

    state["results"]["acquire"] = dict(
        probe_rows=cohort(0, 40000, "train", 64),
        validation_pool=cohort(40000, 1200, "heldout", 10),
        reference_pool=cohort(42000, 2000, "reference", 10),
        probe_holdout=cohort(46000, 100, "probe", 8),
    )
    state["marvin_candidates"] = cohort(47000, 1, "marvin", 1)
    state["results"]["pilot"] = dict(
        complete=True, chance_p90=0, median_verify_seconds=0.0001
    )
    seen = []

    def observe(raw, seed, **kw):
        seen.append(kw["origin"]["split"])
        return dict(valid=True, key=str(raw), object=raw, score=0, sealed=kw["sealed"])

    result = source.execute("acquire", state, task, {}, observe, lambda: 100)
    assert result["complete"] and len(seen) == 200 and set(seen) == {"train"}
    assert result["elite_threshold"] == 0 and result["marvin_training_count"] == 1
    assert (
        len(result["training"]) >= 10000
        and len(result["holdout"]) >= len(result["training"]) * 0.1
    )
    assert len(result["elite_reference"]) >= 2000
    splits = [
        result[k] for k in ("training", "holdout", "elite_reference", "probe_holdout")
    ]
    for i, rows in enumerate(splits):
        others = [r for group in splits[i + 1 :] for r in group]
        assert {r["root"] for r in rows}.isdisjoint(r["root"] for r in others)
        assert {r["key"] for r in rows}.isdisjoint(r["key"] for r in others)


def test_refit_keeps_validation_fraction_when_better_buffer_rows_arrive(tmp_path):
    from test_core_flow import distinct_rows

    state = state6(tmp_path)
    data = state["results"]["acquire"]
    data.update(training=distinct_rows(0, 10000), holdout=distinct_rows(10000, 1000))
    state["eligible_rows"] = [dict(key="new", score=100, valid=True, stage="live")]
    rows = flow._fit_rows(state, True)
    assert len(rows) == 10000 and any(r["key"] == "new" for r in rows)


def test_checkpoint_selection_releases_superseded_weights_before_publishing(tmp_path):
    import base64
    from agenticdd.marvin.numeric_fit import Checkpoints

    weights = Checkpoints()

    def packed(value):
        return lambda: base64.b64encode(value).decode()

    weights.record(2.0, 0.1, 64, packed(b"first"))
    weights.record(1.0, 0.1, 128, packed(b"better"))
    weights.record(3.0, 0.1, 192, lambda: pytest.fail("packing a dominated checkpoint"))
    weights.record(1.0, 0.1, 256, packed(b"tied"))
    assert not (tmp_path / "checkpoints").exists()
    candidates = weights.publish(tmp_path)
    assert [r["updates"] for r in candidates] == [128, 256]
    assert len(list((tmp_path / "checkpoints").iterdir())) == 2


def test_pcfm_can_select_only_original_named_contract_constraints(tmp_path):
    class Constrained(Vector):
        def constraints(self, x, values):
            return x.flatten()

    state = state6(tmp_path)
    state["contract"]["constraints"] = {"minimum_distance": 3}
    task = Constrained()
    cfg = {**flow.defaults("screen", state, task), "sampler": "pcfm"}
    flow.validate(
        "screen", state, task, {**cfg, "constraints": {"minimum_distance": 3}}
    )
    for changed in ({"minimum_distance": 2}, {"other": 3}):
        with pytest.raises(ValueError, match="contract constraint"):
            flow.validate("screen", state, task, {**cfg, "constraints": changed})
    with pytest.raises(ValueError, match="Sampler"):
        flow.validate("screen", state, BinarySites(), cfg)


def test_exact_census_preserves_optimizer_origin_and_exact_enumeration_method(tmp_path):
    from test_core_host import brief
    from agenticdd.core import artifacts

    state = state6(tmp_path)
    state["contract"] = {**brief(2), "discovery_protocol": 6}
    state["contract"]["design_type"]["equivalence"] = "labelled"
    task = artifacts.resolve(state["contract"])
    origins = []

    def observe(raw, seed, **kw):
        origins.append(kw["origin"])
        return task.verify(kw["origin"]["object"])

    source.execute("enumerate", state, task, {}, observe, lambda: 30)
    assert len(origins) == 16
    assert all(
        o["design_origin"] == "optimizer" and o["method"] == "exact_enumeration"
        for o in origins
    )


def test_recipe_accepts_a_radius_that_the_measured_sweep_covered(tmp_path):
    """A sweep may use Marvin's own grid; the recipe is checked against that grid, not the default one."""
    from agenticdd.marvin import lifecycle

    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "vector"}, constraints={})
    task = Vector()
    default = flow.defaults("screen", state, task)
    assert 0.0075 not in default["radius_grid"]
    state["floors"] = {"sampling": {"steps_min": default["steps"]}}
    sampler = {k: default[k] for k in ("sampler", "steps", "constraints", "local_move")}
    state["results"]["screen"] = {
        "sampler": sampler,
        "probe_radius": 0.0075,
        "radius_sweep": {"grid": [0.005, 0.0075, 0.01], "selected_radius": 0.005},
    }
    cfg = lifecycle.settings(state, task, {})
    assert cfg["radius"] == 0.0075
    with pytest.raises(ValueError, match="swept grid"):
        lifecycle.settings(state, task, {"radius": 0.3})  # not covered by this sweep


def test_marvin_sets_the_values_of_the_sampler_constraints_the_problem_offers(tmp_path):
    """A sampler constraint steers PCFM only; the contract and the verifier still decide what is valid."""

    class Steerable(Vector):
        sampler_constraints = {"floor": "every coordinate is at least this value (an integer from 0 to 9)"}

        def constraints(self, x, values):
            return (values.get("floor", 0) - x.flatten()).relu()

        def check_sampler_constraints(self, values):
            if type(values.get("floor", 0)) is not int or not 0 <= values.get("floor", 0) <= 9:
                raise ValueError("floor must be an integer from 0 to 9")

    state = state6(tmp_path)
    state["contract"]["constraints"] = {"minimum_distance": 3}
    task = Steerable()
    cfg = {**flow.defaults("screen", state, task), "sampler": "pcfm"}
    flow.validate("screen", state, task, {**cfg, "constraints": {"floor": 4}})  # Marvin's own value
    flow.validate("screen", state, task, {**cfg, "constraints": {"floor": 7, "minimum_distance": 3}})
    with pytest.raises(ValueError, match="floor must be an integer"):
        flow.validate("screen", state, task, {**cfg, "constraints": {"floor": 40}})
    for refused in ({"minimum_distance": 2}, {"unknown": 1}):  # the contract's values and names stay fixed
        with pytest.raises(ValueError, match="contract constraint"):
            flow.validate("screen", state, task, {**cfg, "constraints": refused})


def test_for_the_discrete_sampler_the_step_comparison_is_reported_with_its_noise_and_does_not_decide():
    """A random sampler gives independent draws at k and 2k steps: their distance is sampling noise."""
    import random

    from agenticdd.marvin.numeric_sampling import resolution_decision

    p = {"histogram_distance_max": 0.02, "resolution_draws": 512}
    rng = random.Random(1)
    left = [rng.randrange(20) for _ in range(512)]
    right = [rng.randrange(20) for _ in range(512)]  # the same distribution, other draws
    strict = resolution_decision(left, right, p)
    assert strict["passed"] is False and strict["histogram_distance"] > 0.05  # the old rule fails on noise alone
    reported = resolution_decision(left, right, p, random_sampler=True)
    assert reported["passed"] is True and reported["decides"] is False and reported["rule"] == "fixed_steps_reported_only"
    assert reported["histogram_distance"] == strict["histogram_distance"]
    assert 0.5 * reported["noise_median"] < reported["histogram_distance"] < 2 * reported["noise_median"]
    assert reported == resolution_decision(left, right, p, random_sampler=True)  # reproducible
    shifted = resolution_decision(left, [min(19, v + 6) for v in right], p, random_sampler=True)
    assert shifted["histogram_distance"] > 3 * shifted["noise_median"] and shifted["passed"] is True
    assert resolution_decision(left[:100], right[:100], p, random_sampler=True)["passed"] is False  # the draw floor stays


def test_the_discrete_sampler_has_a_fixed_number_of_steps(tmp_path):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "binary"}, constraints={})
    state["profile"] = {**state["profile"], "steps": 16}  # as under the tutorial floors
    floor = state["profile"]["steps"]
    required = max(floor, min(64, 4 * floor))
    assert required == 64
    assert flow.defaults("screen", state, BinarySites())["steps"] == required
    assert flow.defaults("screen", state, Vector())["steps"] == floor  # the midpoint sampler keeps its floor
    cfg = flow.defaults("screen", state, BinarySites())
    flow.validate("screen", state, BinarySites(), cfg)
    if required > 1:
        with pytest.raises(ValueError, match="discrete sampler"):
            flow.validate("screen", state, BinarySites(), {**cfg, "steps": required - 1})


def test_the_pilot_times_the_sampler_at_the_number_of_steps_the_campaign_will_use(tmp_path, monkeypatch):
    """The pilot's price of every sampling stage rests on this timing; the discrete sampler runs with its fixed steps."""
    from agenticdd.core import field

    used = []
    original = field.Policy.sample_many

    def record(self, task, blob, parent, radius, seeds, sampler, steps, *rest, **more):
        used.append((sampler, steps))
        return original(self, task, blob, parent, radius, seeds, sampler, steps, *rest, **more)

    monkeypatch.setattr(field.Policy, "sample_many", record)
    for task, verifier in ((BinarySites(), "binary"), (Vector(), "vector")):
        state = state6(tmp_path)
        state["contract"].update(verifier={"name": verifier}, constraints={})
        state["profile"] = {**state["profile"], "steps": 16}
        used.clear()
        flow.calibrate(task, state, lambda: 60.0)
        expected = flow.fixed_steps(state["profile"], task)
        assert used and all(steps == expected for _, steps in used), used
        assert expected == (64 if task.__class__ is BinarySites else 16)
