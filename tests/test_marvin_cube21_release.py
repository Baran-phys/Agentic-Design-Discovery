"""Marvin's release gates use simulated rewards and an unprepared CPU rehearsal."""

from collections import Counter
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from agenticdd.contract import digest
from agenticdd.core import cli, deadline, runtime
from agenticdd.core.profile import floor_profile
from agenticdd.marvin import numeric_capture


ROOT = Path(__file__).resolve().parents[1]


def cube21():
    return {
        "discovery_protocol": 6,
        "design_type": {
            "name": "unit-cube-packing",
            "count": 21,
            "dimension": 3,
            "equivalence": "cube-isometries-and-relabeling",
        },
        "verifier": {"name": "unit-cube-grid-radius-v1"},
        "score": {
            "name": "radius_ticks",
            "direction": "maximize",
            "invalid": -1,
            "bounds": [-1, 500_000_000],
        },
        "constraints": {"min_radius_ticks": 0},
        "target": 177_162_268,
        "budget": {"wall_seconds": 600, "cpu_count": 2, "gpu_count": 0},
    }


def test_cube21_uncertifying_rehearsal_from_prior_to_qualified(tmp_path, monkeypatch):
    started = time.monotonic()
    root = tmp_path / "cube21"
    runtime.create(
        root,
        cube21(),
        development=True,
        mode="rehearsal",
        driver="deterministic",
        seed=162,
        device="cpu",
    )
    initial = runtime.inspect(root)
    assert (initial["phase"], initial["revision"], initial["draws"]) == ("prior", 0, 0)
    advance = deadline.advance
    failed_revision = None
    analyzed = False

    def injected(*args, **kwargs):
        raise ArithmeticError("injected acceptance-test worker fault")

    def exercise_public_endpoints(root, action, settings, revision):
        nonlocal failed_revision, analyzed
        if action == "pilot" and failed_revision is None:
            with monkeypatch.context() as patch:
                patch.setattr(runtime._worker(action), "execute", injected)
                with pytest.raises(
                    Exception, match="injected acceptance-test worker fault"
                ):
                    runtime.advance(root, action, settings, revision)
            failure = runtime.inspect(root)
            assert failure["phase"] == "interrupted"
            failed_revision = failure["revision"]
            restored = runtime.recover(root, failed_revision)
            assert (
                restored["phase"] == "pilot" and restored["revision"] > failed_revision
            )
            revision = restored["revision"]
        if action == "learnability" and not analyzed:
            analyze = cli.handlers(root)["analyze"]
            code = (
                'import json\nwith open("buffer.json") as f: data = json.load(f)\n'
                'rows = data["rows"] if isinstance(data, dict) else data\nprint(len(rows))'
            )
            answer = analyze(
                code=code, reason="Count the public buffer after acquisition."
            )
            assert int(answer["output"].strip()) > 0
            denied = analyze(
                code=f"print(open({str(root / runtime.DATABASE)!r}).read(1))",
                reason="Confirm the ledger is private.",
            )
            assert not denied["ok"]
            analyzed = True
            revision = runtime.inspect(root)["revision"]
        return advance(root, action, settings, revision)

    monkeypatch.setattr(deadline, "advance", exercise_public_endpoints)
    final = cli.session(root, "run")
    assert time.monotonic() - started < 600
    assert final["phase"] == "qualified" and final["mode"] == "rehearsal"
    assert final["public_certificate_count"] == 0 and analyzed
    with runtime._connect(root) as db:
        state = runtime._read(db)
        events = [
            (rev, action, json.loads(packet))
            for rev, action, packet in db.execute(
                "SELECT revision,action,packet FROM events ORDER BY revision"
            )
        ]
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0
    assert "Traceback" in json.dumps(
        next(packet for rev, _, packet in events if rev == failed_revision)
    )
    assert sum(action == "analyze" for _, action, _ in events) == 2
    completed = [a for _, a, e in events if e.get("result", {}).get("complete")]
    wanted = [
        "prior",
        "pilot",
        "acquire",
        "learnability",
        "fit",
        "screen",
        "recipe",
        "capture",
        "group_probe",
        "live",
    ]
    assert [a for a in dict.fromkeys(completed) if a in wanted] == wanted
    assert "refit" not in completed
    assert state["results"]["capture"]["decision"] in (
        "pass",
        "pass_shift_reported",
        "fail",
        "inconclusive",
    )
    assert "binned_p" in state["results"]["capture"]
    capture = next(
        e["result"]
        for _, a, e in events
        if a == "capture" and e["result"].get("launch_digest")
    )
    assert digest(state["results"]["capture"]) == digest(capture)
    assert capture["class_rule"] == "sphere-rms-0.001-matched-cube-isometries"
    assert capture["packing_rms"] == state["floors"]["capture"]["packing_rms"]
    screen = next(e["result"] for _, action, e in events if action == "screen")
    assert digest(state["results"]["screen"]) == digest(screen)
    assert state["frozen_recipe"] == state["launch_recipe"] == capture["recipe"]
    assert bool(capture.get("rehearsal_continuation")) is (not capture["passed"])
    if capture["passed"]:
        assert capture["guards_passed"]
    assert state["live_iterations"] >= state["profile"]["live_iterations"]
    data = state["results"]["acquire"]
    splits = {
        k: Counter(r["root"] for r in data[k])
        for k in ("training", "holdout", "elite_reference")
    }
    for i, (name, counts) in enumerate(splits.items()):
        assert data["split_run_counts"][name] == len(counts)
        assert counts and max(counts.values()) <= (
            2 if name == "elite_reference" else 10
        )
        assert all(
            counts.keys().isdisjoint(other.keys())
            for other in list(splits.values())[:i]
        )
    assert (
        len(splits["elite_reference"]) >= state["profile"]["elite_reference_runs_min"]
    )
    refits = [
        r
        for _, a, e in events
        if a == "live"
        for r in e["result"].get("buffer_refits", [])
    ]
    assert len(refits) >= 2 and all(r["updates"] > 0 for r in refits)
    figures = root / state["report_figures"]["directory"]
    for stem in ("capture", "boosting"):
        for suffix in ("png", "pdf", "csv"):
            assert (figures / f"{stem}.{suffix}").stat().st_size > 0


def test_registered_capture_calibration():
    profile = floor_profile(6)
    assert profile.get("resamples") == 400
    spec = importlib.util.spec_from_file_location(
        "study_calibrate",
        ROOT / "docs/marvin-drafts/capture-prototype/calibrate.py",
    )
    mod = importlib.util.module_from_spec(spec)
    helper_dir = str(Path(spec.origin).parent)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(helper_dir)
        spec.loader.exec_module(mod)
    cases = [
        ("perfect", {}, "pass"),
        ("down", {"shift": -0.5}, "fail"),
        ("up", {"shift": 1}, "pass_shift_reported"),
        ("narrow", {"scale": 0.5}, "fail"),
    ]
    totals = {}
    with threadpool_limits(limits=1):
        for name, options, expected in cases:
            rng = np.random.default_rng(7)
            counts = Counter()
            for i in range(100):
                ref = mod.reference(rng)
                panel = mod.panel(rng, **options)
                for j, row in enumerate(panel):
                    row["key"] = str(j)
                result = numeric_capture.decide(ref, panel, set(), profile, seed=i)
                assert (
                    result["reference_runs"] == 1000 and result["parent_groups"] == 512
                )
                counts[result["decision"]] += 1
            totals[name] = dict(counts)
    print("Registered capture calibration:", json.dumps(totals, sort_keys=True))
    for name, _, expected in cases:
        assert totals[name].get(expected, 0) >= 95, totals


def test_rehearsal_cannot_certify_even_a_known_prior_target(tmp_path):
    contract = cube21()
    contract["target"] = 1
    grid = (166_666_667, 500_000_000, 833_333_333)
    prior = {
        "centers_ticks": [[x, y, z] for x in grid for y in grid for z in grid][:21]
    }
    root = tmp_path / "low-target"
    runtime.create(
        root,
        contract,
        development=True,
        mode="rehearsal",
        driver="deterministic",
        prior=[prior],
    )
    state = runtime.advance(root, "prior", {}, 0)
    assert state["phase"] == "pilot" and state["public_certificate_count"] == 0
    with runtime._connect(root) as db:
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0
        assert (
            db.execute(
                "SELECT COUNT(*) FROM occurrences WHERE CAST(score AS INTEGER)>=1"
            ).fetchone()[0]
            > 0
        )


def test_accepted_panel_survives_two_real_buffer_refits(tmp_path):
    """Positive control on a separate discrete problem; all gates keep their measured outcomes."""

    contract = cube21()
    contract.update(
        design_type={"name": "sign-determinant", "order": 7, "equivalence": "labelled"},
        verifier={"name": "integer-sign-determinant-v1"},
        score={
            "name": "absolute_determinant",
            "direction": "maximize",
            "invalid": -1,
            "bounds": [-1, 100000],
        },
        target=100000,
        constraints={"sign_entries": True},
    )
    root = tmp_path / "determinant"
    runtime.create(
        root,
        contract,
        development=True,
        mode="rehearsal",
        driver="deterministic",
        seed=162,
        device="cpu",
    )
    # This positive control isolates capture-to-refit behavior. Explicitly supply
    # verified singular matrices, with disjoint splits, before model learning.
    # Every reference score is mathematically zero. The test still requires
    # the real policy to sample valid, sufficiently diverse and non-copying
    # designs; no probe, model checkpoint, capture or live result is supplied.
    from agenticdd.core import artifacts

    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "prior", "constructed", lambda: 60)
        sets = {}
        seed = 0
        for split, count in [
            ("training", 64),
            ("holdout", 16),
            ("elite_reference", 40),
        ]:
            rows = []
            for i in range(count):
                raw = task.prior(seed)
                raw[1] = raw[0].copy()
                obj = task.repair(raw, artifacts.repair_settings(task), seed)
                run = f"{split}/{i // 2}"
                r = observe(
                    task.encode(obj),
                    seed,
                    stage="prior",
                    origin={"run": run, "object": obj, "source": "imported"},
                    sealed=split == "elite_reference",
                )
                assert r["valid"] and r["score"] == 0
                rows.append(dict(r, root=run))
                seed += 1
            sets[split] = rows
        state["results"]["acquire"] = dict(**sets, complete=True, elite_threshold=0)
        state["phase"] = "fit"
        runtime._save(db, state)
    # The discrete sampler runs with a fixed number of steps. Its comparison of k with 2k
    # steps is reported beside the sampling noise and does not decide: random jumps make the
    # draws at k and at 2k steps independent, so their distance is noise at any step count.
    start = runtime.inspect(root)
    advice = runtime.advice(root, "fit", start["revision"])
    run = deadline.advance(
        root, "fit", {"advice_id": advice["advice_id"]}, start["revision"]
    )
    with pytest.raises(ValueError, match="discrete sampler runs with at least"):
        deadline.advance(root, "screen", {"steps": 2, "resolution_draws": 2048}, run["revision"])
    run = deadline.advance(root, "screen", {"resolution_draws": 2048}, run["revision"])
    resolution = run["results"]["screen"]["resolution"]
    assert resolution["rule"] == "fixed_steps_reported_only" and resolution["decides"] is False
    assert resolution["histogram_distance"] <= 2 * resolution["noise_95th"], resolution
    assert run["results"]["screen"]["resolution_pass"] and run["phase"] == "recipe", run["results"]["screen"]
    final = cli.session(root, "run")
    assert final["phase"] == "qualified"
    with runtime._connect(root) as db:
        state = runtime._read(db)
        captured = json.loads(
            db.execute("SELECT packet FROM events WHERE action='capture'").fetchone()[0]
        )["result"]
        screen = json.loads(
            db.execute(
                "SELECT packet FROM events WHERE action='screen' ORDER BY revision DESC LIMIT 1"
            ).fetchone()[0]
        )["result"]
        live = [
            json.loads(p)["result"]
            for (p,) in db.execute(
                "SELECT packet FROM events WHERE action='live' ORDER BY revision"
            )
        ]
    assert captured["passed"] and captured["guards_passed"], captured
    assert not captured.get("rehearsal_continuation")
    assert digest(state["results"]["capture"]) == digest(captured)
    assert digest(state["results"]["screen"]) == digest(screen)
    assert digest(state["frozen_recipe"]) == digest(captured["recipe"])
    refits = [r for result in live for r in result["buffer_refits"]]
    assert len(refits) >= 2 and all(r["complete"] and r["updates"] for r in refits)
