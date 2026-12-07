"""Release checks for uniform capture parents and Marvin's noncertifying dress rehearsal."""

from collections import Counter
from fractions import Fraction
import json
import random

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from agenticdd.core import cli, runtime
from agenticdd.core.profile import floor_profile
from agenticdd.marvin import lifecycle, numeric_sampling
from test_core_flow import BinarySites
from test_marvin_cube21_release import cube21


def worlds(rng):
    # Each optimizer run has its own N(0,1) effect. Within-run noise has SD 0.3.
    # Tick rewards keep the host's score representation exact, with 1 SD = 10^6 ticks.
    def scores(runs, per_run):
        means = rng.normal(size=(runs, 1))
        return (
            np.rint(1_000_000 * (means + rng.normal(0, 0.3, (runs, per_run))))
            .astype(int)
            .ravel()
            .tolist()
        )

    training = [
        dict(key=f"train:{i}", object=i, score=v, valid=True)
        for i, v in enumerate(scores(1260, 10))
    ]
    reference = [
        dict(key=f"ref:{i}", score=v, root=f"run:{i // 2}")
        for i, v in enumerate(scores(1000, 2))
    ]
    return training, reference


def production_panel(monkeypatch, training, reference, seed, shift):
    state = dict(
        profile=floor_profile(6),
        launch_recipe={"radius": 0.1},
        results={"screen": {"selected_checkpoint": "tested"}},
        invalid_reward=-10_000_000,
        revision=3,
    )
    observed = []

    def generate(policy, task, blob, sampler, parent, radius, *args, **kwargs):
        observed.append(parent["key"])
        # Equal *reward* is the perfect model; every child is a new verified design.
        child = dict(
            valid=True,
            key="child/" + parent["key"],
            score=parent["score"] + shift,
            object=parent["object"],
        )
        return [(None, child)]

    monkeypatch.setattr(numeric_sampling, "_draw", generate)
    result = numeric_sampling._one_child_panel(
        state,
        BinarySites(),
        {"draws": 512},
        training,
        None,
        None,
        None,
        seed,
        {},
        None,
        reference,
        seed + 100_000,
    )
    return result, observed


def test_formal_panel_can_be_replayed_without_looking_at_rewards(monkeypatch):
    training, reference = worlds(np.random.default_rng(1163))
    with threadpool_limits(limits=1):
        result, keys = production_panel(monkeypatch, training, reference, 17, 0)
        changed, other_keys = production_panel(
            monkeypatch,
            [dict(r, score=-r["score"]) for r in reversed(training)],
            reference,
            17,
            0,
        )
        next_result, next_keys = production_panel(
            monkeypatch, training, reference, 18, 0
        )
    assert keys == other_keys, (
        "Parent identities must be independent of reward and source ordering"
    )
    assert len(set(keys)) == 512
    assert keys == random.Random(result["parent_selection_seed"]).sample(
        sorted(r["key"] for r in training), 512
    )
    assert (
        result["parent_selection_seed"]
        == changed["parent_selection_seed"]
        != next_result["parent_selection_seed"]
    )
    assert next_keys != keys
    selected = set(keys)
    assert Fraction(result["parent_mean_reward"]) == Fraction(
        sum(r["score"] for r in training if r["key"] in selected), 512
    )
    assert Fraction(result["training_mean_reward"]) == Fraction(
        sum(r["score"] for r in training), 12600
    )


def test_registered_parent_degradation_calibration(monkeypatch):
    totals = {0: Counter(), -500_000: Counter()}
    rng = np.random.default_rng(163)
    with threadpool_limits(limits=1):
        for seed in range(100):
            training, reference = worlds(rng)
            for shift, counts in totals.items():
                result, parents = production_panel(
                    monkeypatch, training, reference, seed, shift
                )
                assert result["parent_groups"] == len(set(parents)) == 512
                assert result["reference_runs"] == 1000 and result["guards_passed"]
                counts[result["decision"]] += 1
    print("Parent degradation calibration", totals)
    assert totals[0]["pass"] >= 95 and totals[-500_000]["fail"] >= 95, totals


def test_weak_control_comparison_allows_capture_but_step_and_activity_are_required(
    tmp_path,
):
    runtime.create(tmp_path, cube21(), development=True, mode="qualification")
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
    state.update(phase="screen")
    sampler = dict(steps=64, sampler="midpoint", constraints={}, local_move="none")
    screen = dict(
        complete=True,
        plausible=False,
        resolution_pass=True,
        probe_radius=0.1,
        activity_fraction=1,
        selected_checkpoint="fit",
        source_fit_checkpoint="fit",
        sampler=sampler,
    )
    state["results"].update(
        screen=screen,
        fit=dict(
            complete=True,
            checkpoint="fit",
            completed_passes=state["profile"]["fit_passes"],
        ),
    )
    runtime._transition(state, "screen", {}, screen, "screen")
    assert state["phase"] == "recipe"
    with pytest.raises(ValueError):
        lifecycle.require_capture(state)
    lifecycle.commit_recipe(state, {**sampler, "radius": 0.1})
    lifecycle.require_capture(state)
    for key, value in [("activity_fraction", 0), ("resolution_pass", False)]:
        changed = dict(
            state, results={**state["results"], "screen": {**screen, key: value}}
        )
        with pytest.raises(ValueError):
            lifecycle.require_capture(changed)
    for fit in (
        {"checkpoint": "fit", "complete": False},
        {"checkpoint": "obsolete", "complete": True},
    ):
        changed = dict(state, results={**state["results"], "fit": fit})
        with pytest.raises(ValueError):
            lifecycle.require_capture(changed)
    legacy = dict(
        state,
        profile={k: v for k, v in state["profile"].items() if k != "plausibility_role"},
    )
    with pytest.raises(ValueError):
        lifecycle.require_capture(legacy)
    assert state["results"]["screen"]["plausible"] is False


def test_cuda_dress_rehearsal_attaches_marvin_and_never_certifies(tmp_path, capsys):
    from agenticdd.llm import host

    contract = cube21()
    contract["target"] = 1
    contract["budget"].update(wall_seconds=2700, cpu_count=16, gpu_count=1)
    c = tmp_path / "contract.json"
    c.write_text(json.dumps(contract))
    brief = tmp_path / "contract-cube21.md"
    brief.write_text("# Rehearse on 21 spheres.\n")
    grid = (166_666_667, 500_000_000, 833_333_333)
    data = tmp_path / "prior.json"
    data.write_text(
        json.dumps(
            [
                {
                    "centers_ticks": [
                        [x, y, z] for x in grid for y in grid for z in grid
                    ][:21]
                }
            ]
        )
    )
    root = tmp_path / "dress"
    args = [
        str(root),
        "--contract",
        str(c),
        "--brief",
        str(brief),
        "--data",
        str(data),
        "--rehearsal",
        "--model",
        "DeepSeek-V4.1-Flash-1017",
        "--provider",
        "openai-compatible",
        "--device",
        "cuda",
    ]
    with pytest.raises((ValueError, SystemExit)):
        cli.create(args)
    cli.create([*args, "--development"])
    capsys.readouterr()
    with runtime._connect(root) as db:
        state = runtime._read(db)
        assert (state["mode"], state["driver"], state["device"]) == (
            "rehearsal",
            "marvin",
            "cuda",
        )
        assert state["profile"]["fit_passes"] == 2
    request = host.request_turn(root / "host")
    assert any(
        brief.read_text() in m["content"]
        for m in request["messages"]
        if m["role"] == "user"
    )
    result = runtime.advance(root, "prior", {}, 0)
    assert result["phase"] == "pilot" and result["public_certificate_count"] == 0
    with runtime._connect(root) as db:
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0


def test_weak_control_evidence_in_marvin_view_and_terminal_report(tmp_path):
    from agenticdd.llm import host

    runtime.create(tmp_path, cube21(), development=True, mode="qualification")
    criterion = "novel_best_child_at_least_parent"
    fractions = [(0.117, 0.621, 0.375), (0.222, 0.374, 0.501)]
    cells = [
        dict(
            checkpoint="measured",
            radius=r,
            arms={
                name: {criterion: v}
                for name, v in zip(("learned", "zero_field", "random_edit"), values)
            },
        )
        for r, values in zip((0.05, 0.1), fractions)
    ]
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["phase"] = "budget_review"
        state["results"]["screen"] = dict(
            complete=True,
            plausible=False,
            activity_fraction=1.0,
            resolution_pass=True,
            probe_radius=0.1,
            selected_checkpoint="measured",
            radius_sweep=dict(cells=cells, criterion=criterion, selected_radius=0.1),
        )
        runtime._save(db, state)
    handlers = cli.handlers(tmp_path)
    assert handlers["read_history"](stage="radius_sweep")["rows"] == cells
    screen = handlers["inspect_discovery"]()["results"]["screen"]
    assert screen["plausible"] is False
    assert screen["selected_group_fractions"] == dict(
        zip(("learned", "zero_field", "random_edit"), fractions[-1])
    )
    path = tmp_path / "host"
    host.create_session(
        path,
        user_prompt="Summarize the measured run.",
        tools=cli.tools_for(tmp_path),
        model="external-test",
        marvin_protocol=6,
    )
    request = host.request_turn(
        path, resource_state=lambda: dict(exhausted=True, pending_reservation=None)
    )
    assert request["phase"] == "final_report"
    opened = "\n".join(
        msg["content"] for msg in request["messages"] if msg["role"] == "user"
    )
    assert all(str(rate) in opened for values in fractions for rate in values)
    answer = host.submit_turn(
        path,
        request_id=request["request_id"],
        response=dict(content="Stopped at budget review.", tool_calls=[]),
        handlers=handlers,
    )
    assert answer["status"] == "completed"
    assert all(
        str(rate) in answer["final_message"] for values in fractions for rate in values
    )

    with runtime._connect(tmp_path) as db:
        report_file = runtime._read(db)["report_figures"]["radius_sweep"]
    table = (tmp_path / report_file).read_text()
    assert all(str(rate) in table for values in fractions for rate in values)
