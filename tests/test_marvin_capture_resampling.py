"""AgenticDD numerical regressions for the cube21 review."""

from agenticdd.core.profile import floor_profile
from agenticdd.marvin import numeric_capture, numeric_sampling


def test_integer_ticks_use_shared_parent_quantile_bins_after_64_levels():
    p = floor_profile(6)
    p.update(resolution_draws=200)
    left = [10 * i + 1 for i in range(200)]
    right = [x + 1 for x in left]
    result = numeric_sampling.resolution_decision(
        left, right, p, reference=[10 * i for i in range(200)]
    )
    assert result["passed"] and result["histogram_distance"] == 0
    assert result["binning"] == "parent_quantiles"
    assert len(result["cut_points"]) <= 19
    discrete = numeric_sampling.resolution_decision(
        [0] * 200, [1] * 200, p, reference=[0, 1]
    )
    assert not discrete["passed"] and discrete["binning"] == "exact"


def test_insufficient_optimizer_runs_returns_reason_before_shape_testing():
    reference = [dict(root=i % 2, key=f"r{i}", score=i % 5) for i in range(2000)]
    panel = [dict(key=f"c{i}", group=i, valid=True, score=i % 5) for i in range(512)]
    result = numeric_capture.decide(reference, panel, set(), floor_profile(6), seed=12)
    assert (
        result["decision"] == "inconclusive"
        and result["reason"] == "reference has 2 runs; 20 are required"
    )


def test_new_capture_keeps_matched_shape_guard_failures():
    ref = [dict(root=i // 2, score=i % 2) for i in range(2000)]
    panel = [dict(group=i, valid=True, score=i % 2, key=f"c{i}") for i in range(512)]
    p = floor_profile(6)
    result = numeric_capture.decide(ref, panel, set(), p, seed=4)
    assert (
        result["passed"] and result["binned_p"] == 1 and result["parent_groups"] == 512
    )
    assert result["bins"] == 2 and result["reference_runs"] == 1000
    for col, n in [("reference_count", 2000), ("sample_count", 512)]:
        assert sum(b[col] for b in result["bin_pulls"]) == n
    copied = numeric_capture.decide(ref, panel, {r["key"] for r in panel}, p, seed=4)
    assert (
        copied["decision"] == "fail"
        and copied["copy_fraction"] == 1
        and copied["score_decision"] == "pass"
    )


def test_packing_guard_uses_matched_rms_and_all_cube_isometries():
    from itertools import permutations, product
    from agenticdd.marvin import capture_classes
    from agenticdd.problems import get_task

    task = get_task(
        dict(name="unit-cube-packing", count=3, dimension=3, equivalence="relabeling")
    )
    rule = floor_profile(6)["packing_rms"]
    assert rule["tolerance"] == "1/1000"
    keys = capture_classes.Classes(task, rule)

    def row(points):
        return task.verify({"centers_ticks": points})

    points = [
        [210000000, 370000000, 420000000],
        [580000000, 610000000, 370000000],
        [730000000, 420000000, 550000000],
    ]
    base = row(points)
    equivalent = []
    for axes in permutations(range(3)):
        for flips in product([False, True], repeat=3):
            equivalent.append(
                row(
                    [
                        [
                            1_000_000_000 - q[a] if flip else q[a]
                            for a, flip in zip(axes, flips)
                        ]
                        for q in reversed(points)
                    ]
                )
            )

    def shifted(dx):
        return row([[x + dx, y, z] for x, y, z in points])

    panel = [*equivalent, shifted(1_000_000), shifted(1_000_001)]
    keys.annotate([base], panel)
    assert all(r["training_copy"] for r in panel[:-1])
    assert not panel[-1]["training_copy"]
    assert len({r["capture_class"] for r in equivalent}) == 1
    # Nearness is not transitive. The last child is near the second training
    # object: testing only a greedy reduction of training would miss this copy.
    chain = [shifted(1_800_000)]
    keys.annotate([base, shifted(900_000)], chain)
    assert chain[0]["training_copy"]


def test_packing_matcher_agrees_with_full_permutation_oracle():
    from itertools import permutations, product
    import numpy as np
    from agenticdd.marvin.capture_classes import PackingIndex
    from agenticdd.problems import GRID

    rng = np.random.default_rng(625)
    n = 4
    points = rng.integers(30_000_000, GRID - 30_000_000, size=(n, 3))
    index = PackingIndex([{"object": {"centers_ticks": points.tolist()}}], GRID // 1000)
    orbit = [
        np.where(
            flip, GRID - points[list(order)][:, axes], points[list(order)][:, axes]
        )
        for axes in permutations(range(3))
        for flip in product([False, True], repeat=3)
        for order in permutations(range(n))
    ]
    orbit = np.stack(orbit)
    observed = set()
    for radius in (300_000, 550_000, 800_000, 1_300_000, 1_700_000, 2_500_000):
        trial = orbit[rng.integers(len(orbit))] + rng.integers(
            -radius, radius + 1, size=points.shape
        )
        # All near-threshold costs use integer grid ticks. Reject distant
        # orientations before summing to prevent overflow in the brute oracle.
        bounded = np.clip(orbit - trial, -2_000_001, 2_000_001)
        expected = np.min(np.sum(bounded**2, axis=(1, 2))) <= n * (GRID // 1000) ** 2
        observed.add(bool(expected))
        assert bool(list(index.matches(trial, index.signature(trial)))) == expected
    assert observed == {False, True}


def test_frozen_recipe_permits_new_data_or_codec_and_keeps_refits_inside_live(tmp_path):
    from test_marvin_numeric import state6
    from agenticdd.core import runtime

    state = state6(tmp_path)
    state.update(
        phase="live", pending=None, frozen_recipe={"radius": 0.1}, live_iterations=249
    )
    state["results"]["screen"] = {"probe_radius": 0.1}
    permitted = runtime.actions(state)
    assert "refit" not in permitted and {"recipe", "codec", "acquire", "live"} <= set(
        permitted
    )
    runtime._transition(state, "live", {}, dict(complete=True, iterations=1), "live")
    assert state["phase"] == "live"


def test_changed_recipe_withdraws_stale_live_weights_but_preserves_history(tmp_path):
    from test_marvin_numeric import state6
    from agenticdd.marvin import lifecycle

    state = state6(tmp_path)
    state.update(
        launch_recipe={"radius": 0.1},
        frozen_recipe={"radius": 0.1},
        live_iterations=250,
    )
    state["results"]["live"] = {"checkpoint": "weights-of-the-old-launch"}
    lifecycle.commit_recipe(state, {"radius": 0.2})
    assert "live" not in state["results"] and state["live_iterations"] == 250


def test_live_certificate_uses_the_corpus_of_its_most_recent_buffer_refit(tmp_path):
    import json
    from test_marvin_tools import campaign, matrices
    from agenticdd.core import flow, runtime

    root = campaign(tmp_path)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        state["contract"]["target"] = 2
        obj = list(matrices())[1]
        verified = task.verify(obj)
        corpus = flow._store_corpus(state, [verified])
        observe = runtime._observer(db, state, task, "live", "launch", lambda: 60)
        observe(
            task.encode(obj),
            0,
            stage="live",
            recipe="learned",
            origin={"supervised_corpus": corpus},
        )
        packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        assert (
            packet["novelty"]["in_fitted_corpus"]
            and packet["origin"]["supervised_corpus"] == corpus
        )


def test_floor_report_counts_automatic_refits(tmp_path):
    from test_marvin_tools import campaign
    from agenticdd.core import runtime

    root = campaign(tmp_path)
    with runtime._connect(root) as db:
        state = runtime._read(db)
    receipt = dict(
        iteration=250,
        complete=True,
        completed_passes=1000,
        training_rows=10000,
        settings={"batch_size": 128, "updates": 78125},
    )
    state["history"].append(
        dict(
            action="live",
            settings={"iterations": 250},
            result={"iterations": 250, "buffer_refits": [receipt]},
        )
    )
    floors = runtime.floor_report(state)
    assert floors["fit.refit_passes"]["observed"] == 1000
    assert floors["flowttd.refit_interval"]["observed"] == 250


def test_inline_refit_trains_from_the_live_checkpoint_and_includes_buffer_children(
    tmp_path,
):
    import json
    import torch
    from test_core_flow import BinarySites, distinct_rows
    from test_marvin_numeric import state6
    from agenticdd.core import field, flow, posttraining

    state = state6(tmp_path)
    task = BinarySites()
    torch.set_num_threads(1)
    state["profile"].update(
        width=16,
        width_default=16,
        depth=1,
        depth_default=1,
        heads=2,
        heads_default=2,
        batch_min=4,
        batch_default=4,
        batch_fraction_max=0.5,
        refit_passes=1,
        validation_block_min=2,
    )
    training = distinct_rows(0, 20)
    held = [dict(r, root=i) for i, r in enumerate(distinct_rows(120, 8))]
    data = state["results"]["acquire"]
    data.update(training=training, holdout=held, elite_reference=distinct_rows(500, 3))
    cfg = flow.defaults("fit", state, task)
    arch = field.architecture(task, cfg)
    model = field.make_field(arch, "cpu", seed=263)
    blob = field.pack(
        arch,
        model,
        model,
        field.Policy("cpu")._optimizer(model, cfg["lr"], "supervised"),
    )
    root = field.store(tmp_path, blob)
    state["results"]["fit"] = dict(settings=cfg, checkpoint=root)
    extra = distinct_rows(5000, 2) + data["elite_reference"] + held
    receipt = posttraining._buffer_refit(
        state, task, blob, {r["key"]: r for r in extra}, lambda: 120, 71, 250
    )
    assert (
        receipt["complete"]
        and receipt["start_checkpoint"] == root
        and receipt["checkpoint"] != root
    )
    assert receipt["updates"] >= 5 and receipt["completed_passes"] >= 1
    keys = {
        r["key"]
        for r in json.loads((tmp_path / "fit-corpora" / receipt["corpus"]).read_bytes())
    }
    assert set(r["key"] for r in extra[:2]) <= keys
    assert all(r["key"] not in keys for r in held + data["elite_reference"])


def test_inconclusive_reference_cannot_buy_the_same_panel_again(tmp_path):
    from test_marvin_numeric import state6
    from agenticdd.core import runtime

    state = state6(tmp_path)
    state.update(phase="capture", pending=None, failures={"previous": 1})
    result = dict(
        complete=False,
        decision="inconclusive",
        reason="reference has 2 runs; 20 are required",
        passed=False,
        draws=0,
    )
    state["results"]["capture"] = result
    runtime._transition(state, "capture", {}, result, "capture")
    assert state["failures"] == {"previous": 1} and state["phase"] == "capture"
    assert "capture" not in runtime.actions(state) and "acquire" in runtime.actions(
        state
    )


def test_formal_parent_reward_means_are_exact_and_old_profiles_replay(monkeypatch):
    from fractions import Fraction

    from agenticdd.core.profile import floor_profile
    from agenticdd.marvin import numeric_sampling
    from test_core_flow import BinarySites

    parents = []

    def generate(_policy, _task, _blob, _sampler, parent, *args, **kwargs):
        parents.append(parent)
        return [(None, dict(key=f"new-{parent['key']}", valid=True, score=0))]

    monkeypatch.setattr(numeric_sampling, "_draw", generate)
    p = dict(
        floor_profile(6),
        panel_draws=2,
        elite_reference_min=4,
        reference_runs_min=2,
        resamples=8,
    )
    state = dict(
        profile=p,
        launch_recipe={"radius": 0.1},
        results={"screen": {"selected_checkpoint": "fit"}},
        invalid_reward=-1,
        revision=2,
    )
    reference = [dict(key=str(i), root=i // 2, score=0) for i in range(4)]

    def panel(scores):
        parents.clear()
        rows = [
            dict(key=str(i), object=i, valid=True, score=s)
            for i, s in enumerate(scores)
        ]
        return numeric_sampling._one_child_panel(
            state,
            BinarySites(),
            {"draws": 2},
            rows,
            None,
            None,
            None,
            18,
            {},
            None,
            reference,
            14,
        )

    scores = [2**60, str(Fraction(3 * 2**60 + 1, 3)), 2**60 + 1, 2**60 + 2]
    result = panel(scores)
    assert Fraction(result["training_mean_reward"]) == 2**60 + Fraction(5, 6)
    assert (
        Fraction(result["parent_mean_reward"])
        == sum(Fraction(r["score"]) for r in parents) / 2
    )
    del p["parent_sampling"]
    result = panel([1, 3, 5, 7])
    assert [r["score"] for r in parents] == [7, 5]
    assert "parent_selection_seed" not in result
