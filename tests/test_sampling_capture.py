"""Statistical unit is the independently reset first live iteration."""

import math

import numpy as np
import pytest


def row(key, score, *, valid=True, sealed=False):
    return dict(
        key=key, score=score, valid=valid, sealed=sealed, raw_valid=valid, raw_key=key
    )


def family(parent, children, edits=None):
    return dict(
        parent=parent,
        learned=children,
        zero=children,
        random_edit=children if edits is None else edits,
    )


def spec():
    from agenticdd.sampling.capture import make_plan

    state = dict(
        contract=dict(target=30, score=dict(kind="best_score")),
        reward_bounds=[-1, 42],
        invalid_reward=-1,
        profile=dict(capture_margin=0.12),
    )
    return make_plan(state, [row("a", 20), row("b", 30)], ["a", "b", "old"])


def test_pooled_maximum_would_invent_progress():
    from agenticdd.sampling.capture import summarize_iteration, decide

    groups = [
        family(row("a", 20), [row("x", 20), row("y", 20)]),
        family(row("b", 30), [row("j", 30), row("k", 30)]),
    ]
    s = summarize_iteration(spec(), groups)
    r = decide(spec(), [s] * 1000, attempt=1, looks=1)
    assert r["routes"]["sibling_gain"]["estimate"] == 0
    assert not r["routes"]["sibling_gain"]["passed"]
    assert r["routes"]["histogram"]["estimate"] == 0
    assert r["routes"]["histogram"]["passed"]
    assert r["deciding_routes"] == ["histogram"]


def test_route_three_compares_actual_best_uses_novel_ties_and_keeps_copies():
    from agenticdd.sampling.capture import summarize_iteration, decide

    # Lower-scoring novel children lose to a known winner. A new tied winner qualifies.
    groups = [
        family(row("a", 20), [row("old", 30), row("x", 20)], [row("z", 19)] * 2),
        family(row("a", 20), [row("old", 20), row("y", 20)], [row("z", 19)] * 2),
        family(row("a", 20), [row("a", 20), row("z", 19)], [row("z", 19)] * 2),
    ]
    s = summarize_iteration(spec(), groups)
    r = decide(spec(), [s] * 1200, attempt=1, looks=1)
    t = r["routes"]["matched_random_edit"]
    assert t["learned_success"]["estimate"] == pytest.approx(1 / 3)
    assert t["random_success"]["estimate"] == 0
    assert t["paired_difference"]["lower"] > 0
    assert r["guards"]["copy"]["estimate"] == pytest.approx(1 / 6)
    assert t["passed"] and r["passed"]
    ties = [family(g["parent"], g["learned"], g["learned"]) for g in groups]
    assert not decide(
        spec(), [summarize_iteration(spec(), ties)] * 1000, attempt=1, looks=1
    )["routes"]["matched_random_edit"]["passed"]


def test_guards_gate_every_route_and_sealed_success_is_withheld():
    from agenticdd.sampling.capture import summarize_iteration, decide

    g = family(
        row("a", 20),
        [
            row("x", 40),
            row("a", 20),
            row(None, -1, valid=False),
            row("sealed", 41, sealed=True),
        ],
        [row("j", 18)] * 4,
    )
    d = decide(spec(), [summarize_iteration(spec(), [g])] * 600, attempt=1, looks=1)
    assert d["guards"]["valid"]["estimate"] <= 0.75
    assert d["guards"]["copy"]["estimate"] == 0.25
    assert not d["passed"]
    assert d["deciding_routes"] == []


def test_quote_inference_uses_replicates_and_spends_alpha():
    from agenticdd.sampling.capture import precision_quote

    small = precision_quote(spec(), draws=512, groups=16, children=8, attempt=1)
    assert small["replicates"] == 4 and not small["can_pass"]
    wide = precision_quote(spec(), draws=128 * 1024, groups=16, children=8, attempt=1)
    later = precision_quote(spec(), draws=128 * 1024, groups=16, children=8, attempt=2)
    assert wide["can_pass"] and later["component_alpha"] < wide["component_alpha"]
    assert wide["intervals_at_planning_values"]["paired_difference"]["lower"] > 0
    with pytest.raises(ValueError, match="replicate"):
        precision_quote(spec(), draws=513, groups=16, children=8, attempt=1)


class Categories:
    categorical_sizes = (1, 3, 7, 2)
    shape = (4,)
    symmetry = "ordered"
    encode = staticmethod(list)
    categorical_tokens = staticmethod(list)
    categorical_raw = staticmethod(list)


def test_random_edits_have_exact_pre_repair_size_and_independent_directions():
    from agenticdd.sampling.sampling import matched_edit

    task = Categories()
    parent = [0, 2, 6, 1]
    result = [matched_edit(task, parent, [0, 0, 1, 1], i) for i in range(250)]
    assert all(
        sum(a != b for a, b in zip(raw, parent)) == size == 2 for raw, size in result
    )
    assert len({tuple(raw) for raw, _ in result}) > 10
    assert matched_edit(task, parent, parent, 13) == (parent, 0)

    class Continuous:
        encode = staticmethod(list)

    raw, size = matched_edit(Continuous(), [3.0, 5.0], [4.0, 6.0], 100)
    assert np.linalg.norm(np.array(raw) - [3.0, 5.0]) == pytest.approx(math.sqrt(2))


def test_live_rejects_mismatched_captured_launch_before_spending():
    from agenticdd.sampling.sampling import assert_launch

    with pytest.raises(ValueError, match="launch"):
        assert_launch(dict(launch_digest="stale"), dict(radius=0.65))


def test_fast_launch_selector_agrees_with_existing_priority_rule_on_adaptive_path():
    import copy
    from agenticdd.learning import select_parent
    from agenticdd.sampling.sampling import LaunchSelector

    for scores in ([20, 30, 30, 10], ["1/3", "2/5", 4, 3], [10, 10, 10]):
        archive = {
            str(i): dict(score=x, object=[i], visits=i % 2, best_child=None)
            for i, x in enumerate(scores)
        }
        a, b = copy.deepcopy(archive), copy.deepcopy(archive)
        selector = LaunchSelector(b)
        for i in range(90):
            key = select_parent(a)
            assert selector.choose() == key
            a[key]["visits"] += 1
            b[key]["visits"] += 1
            a[key]["best_child"] = b[key]["best_child"] = int(6 * math.cos(i))


def test_real_checkpoint_first_live_matches_conditional_sampler_and_ignores_outside_elite(
    tmp_path,
):
    from test_core_flow import real_fit, setup, BinarySites, row as verified
    from agenticdd.core import field, posttraining, flow
    from agenticdd.sampling import sampling
    from agenticdd.contract import digest

    task = BinarySites()
    state = setup(tmp_path)
    real_fit(state, task)
    state["contract"].update(
        discovery_protocol=5, verifier={"name": "test"}, constraints={}, score={}
    )
    state["eligible_rows"] = [verified([1] * 15)]
    fit = state["results"]["fit"]
    sampler = dict(sampler="categorical", constraints={}, steps=1)
    cfg = flow.defaults("group_probe", state, task)
    launch = sampling.launcher(state, sampler, cfg, fit["checkpoint"])
    state["results"]["screen"] = dict(
        sampler=sampler,
        selected_checkpoint=fit["checkpoint"],
        source_fit_checkpoint=fit["checkpoint"],
        launch_digest=digest(launch),
    )
    state["results"]["capture"] = dict(passed=True, launch_digest=digest(launch))
    seen = []

    def observe(raw, seed, **kw):
        seen.append((kw["origin"]["parent_key"], raw, seed))
        return verified(raw[0])

    policy = field.Policy("cpu")
    blob = field.load(tmp_path, fit["checkpoint"])
    sampling._one(
        state,
        task,
        policy,
        blob,
        sampler,
        cfg,
        sampling.fitted_rows(state),
        observe,
        lambda: 10,
        914,
        0,
        stage="capture",
        arms=(),
    )
    expected = seen[:]
    seen.clear()
    posttraining.run("group_probe", state, task, cfg, observe, lambda: 10, 914)
    assert seen == expected
    with pytest.raises(ValueError, match="launch"):
        posttraining.run(
            "group_probe", state, task, {**cfg, "radius": 0.8}, observe, lambda: 10, 914
        )


def test_quote_distinguishes_power_from_intervals_at_planning_means():
    from agenticdd.sampling.capture import precision_quote

    n = precision_quote(spec(), draws=512, groups=16, children=8, attempt=1)
    assert n["power"]["development_replicates"] == 0
    assert n["power"]["empirical_status"] == "unpriced"
    assert all(
        v["worst_case_power_lower"] == 0 for v in n["power"]["scenarios"].values()
    )
    larger = precision_quote(
        spec(), draws=128 * 10**7, groups=16, children=8, attempt=1
    )
    assert all(
        v["worst_case_power_lower"] >= 0.8
        for v in larger["power"]["scenarios"].values()
    )


def test_resolution_checkpoint_identity_and_screen_report_survive_retry(tmp_path):
    from test_core_flow import real_fit, setup, BinarySites, row as verified
    from agenticdd.sampling import sampling

    state = setup(tmp_path)
    task = BinarySites()
    real_fit(state, task)
    state["contract"].update(
        discovery_protocol=5,
        verifier={"name": "test"},
        constraints={},
        score={},
        budget=dict(wall_seconds=4800),
    )
    state["profile"]["capture_share"] = 0.08
    fit = state["results"]["fit"]
    fit["selection_candidates"] = [
        dict(checkpoint=fit["checkpoint"], updates=fit["updates"], validation_loss=0.5)
    ]
    fit["loss_checkpoint"] = fit["checkpoint"]
    cfg = dict(
        steps=1,
        draws=4,
        group_unused=1,
        resolution_draws=8,
        radius=0.65,
        groups=2,
        children=2,
        sampler="categorical",
        constraints={},
    )
    events = []

    def observe(raw, seed, **kw):
        events.append(kw)
        return verified(raw[0])

    result = sampling.evaluate("screen", state, task, cfg, observe, lambda: 120, 481)
    conditional_events = [
        e for e in events if e["recipe"] in ("learned", "zero", "random_edit")
    ]
    for recipe in ("learned", "zero", "random_edit"):
        events_for_arm = [
            e["origin"] for e in conditional_events if e["recipe"] == recipe
        ]
        assert [o["sibling"] for o in events_for_arm] == [0, 1, 0, 1]
        assert {(o["revision"], o["attempt"]) for o in events_for_arm} == {
            (state["revision"], 1)
        }
    assert result["checkpoint_selection"][0]["checkpoint"] == fit["checkpoint"]
    assert result["resolution"]["replicates"] == 2
    assert result["precision_quote"]["power"]["development_replicates"] == 1
    state["results"]["screen"] = result
    state["eligible_rows"] = [verified([1] * 15)]
    events.clear()
    result2 = sampling.evaluate("screen", state, task, cfg, observe, lambda: 120, 999)
    assert result2["known_digest"] == result["known_digest"]
    assert result2["resolution"]["cached_replicates"] == 2
    assert not any(
        e["recipe"].startswith("checkpoint_") or e["recipe"] == "doubled"
        for e in events
    )


def test_resolution_allocates_finite_looks_to_distinct_kernels_and_prices_ideal_first_look():
    from agenticdd.sampling.sampling import resolution_look

    n, alpha = resolution_look(1, 1, 0.06)
    assert 60 <= n <= 120
    assert -math.expm1(math.log(alpha) / n) <= 0.06
    assert -math.expm1(math.log(alpha) / (n - 1)) > 0.06
    n2, a2 = resolution_look(1, 2, 0.06)
    assert n2 == n * 2 and 0 < a2 < alpha
    other, a3 = resolution_look(2, 1, 0.06)
    assert other > n and a3 < alpha
