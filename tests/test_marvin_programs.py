"""Marvin's programs as a source of data in the data stage."""
import json
import sqlite3
import time

import pytest

from agenticdd.core import deadline, runtime
from agenticdd.core.source import validate
from agenticdd.marvin import programs
from test_marvin_cube21_release import cube21

PROGRAM = '''
import numpy as np

def generate(seed):
    rng = np.random.default_rng(seed)
    designs = []
    for _ in range(3):
        points = rng.integers(0, 10**9 + 1, size=(21, 3))
        designs.append({"centers_ticks": points.tolist()})
    return designs
'''


def test_program_settings_are_checked():
    assert programs.validate_settings({"share": 0.2}) == {}
    s = {"program": PROGRAM, "program_runs": 4, "share": 0.2}
    assert programs.validate_settings(s) == {"program": PROGRAM, "program_runs": 4} and s == {"share": 0.2}
    for bad in ({"program": PROGRAM}, {"program_runs": 3}, {"program": "x = 1", "program_runs": 2},
                {"program": PROGRAM, "program_runs": 0}, {"program": PROGRAM, "program_runs": 65},
                {"program": PROGRAM, "program_runs": True}):
        with pytest.raises(ValueError):
            programs.validate_settings(dict(bad))


def test_runs_are_divided_in_proportion_to_what_each_set_needs():
    # tutorial sizes: 512 training designs (2048 kept), 512 reference and 64 held-out elite designs
    shares = programs.split_shares(2048, 512, 64, 0.25)
    counts, order = {}, []
    for _ in range(204):
        split = programs.next_split(counts, shares)
        counts[split] = counts.get(split, 0) + 1
        order.append(split)
    assert set(order[:3]) == {"train", "reference"} and sum(counts.values()) == 204
    assert counts["reference"] > counts["train"] > counts["heldout"] >= 10
    # the reference then holds enough elite designs even though the threshold comes from training
    assert counts["reference"] * 8 * 512 / (counts["train"] * 8) > 1.15 * 512


def test_output_is_parsed_and_refused_when_malformed():
    good = "noise\n" + programs.MARKER + json.dumps([{"a": 1}]) + "\n"
    assert programs.parse_output(good) == ([{"a": 1}], None)
    assert programs.parse_output("no marker")[0] is None
    assert programs.parse_output(programs.MARKER + "[1, 2]")[0] is None
    assert programs.parse_output(programs.MARKER + "not json")[0] is None
    too_many = programs.MARKER + json.dumps([{"a": 1}] * (programs.DESIGNS_PER_RUN_MAX + 1))
    assert "at most" in programs.parse_output(too_many)[1]


def test_a_program_runs_in_the_sandbox_and_is_deterministic_in_its_seed():
    limit = time.monotonic() + 60
    first, reason, _ = programs.run_once(PROGRAM, 5, limit)
    assert reason is None and len(first) == 3 and len(first[0]["centers_ticks"]) == 21
    assert programs.run_once(PROGRAM, 5, limit)[0] == first
    assert programs.run_once(PROGRAM, 6, limit)[0] != first
    broken, reason, _ = programs.run_once("def generate(seed):\n    return 1 / 0\n", 0, limit)
    assert broken is None and "ZeroDivisionError" in reason
    escaped, reason, _ = programs.run_once(
        "def generate(seed):\n    import socket\n    socket.create_connection(('example.com', 80), 2)\n    return []\n", 0, limit)
    assert escaped is None


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "c"
    runtime.create(root, cube21(), development=True, mode="rehearsal", driver="deterministic", seed=3, device="cpu")
    state = runtime.inspect(root)
    state = deadline.advance(root, "prior", {}, state["revision"])
    state = deadline.advance(root, "pilot", {}, state["revision"])
    assert state["phase"] == "acquire"
    return root, state


def test_program_runs_enter_the_ledger_and_the_pools_like_optimizer_runs(campaign):
    root, state = campaign
    state = deadline.advance(root, "acquire", {"program": PROGRAM, "program_runs": 17}, state["revision"])
    result = state["results"]["acquire"]
    assert result["reason"] == "program_runs_done" and result["complete"] is False
    runs = result["program_runs"]
    assert len(runs) == 17 and [r["split"] for r in runs].count("elite_reference") >= 6
    assert {r["split"] for r in runs} == {"training", "elite_reference", "holdout"}
    assert all(r["designs"] == 3 for r in runs)
    assert all(("best" in r) == (r["split"] == "training") for r in runs)  # sealed runs show no reward
    assert (root / "programs" / (programs.identity(PROGRAM) + ".py")).read_text() == PROGRAM
    with sqlite3.connect(root / runtime.DATABASE) as db:
        rows = [json.loads(r[0]) for r in db.execute("SELECT row_json FROM occurrences WHERE stage='acquire'")]
    mine = [r for r in rows if r["recipe"] == programs.name(PROGRAM)]
    assert len(mine) == 51 and all(r["design_origin"] == "marvin" for r in mine)
    sealed_runs = sum(r["split"] != "training" for r in runs)
    assert sum(r["sealed"] for r in mine) == 3 * sealed_runs  # reference and held-out runs are sealed
    with runtime._connect(root) as db:
        stored = runtime._read(db)["results"]["acquire"]
    training_runs = [r["split"] for r in runs].count("training")
    reference_runs = [r["split"] for r in runs].count("elite_reference")
    assert sum(r["root"].startswith("program:") for r in stored["probe_rows"]) == 3 * training_runs
    # the registered cap keeps at most two designs of a run for the reference
    assert sum(r["root"].startswith("program:") for r in stored["reference_pool"]) == 2 * reference_runs
    assert all(r["origin"] == "program" for r in stored["probe_rows"])


def test_the_data_stage_then_completes_with_nevergrad_and_keeps_its_floors(campaign):
    root, state = campaign
    state = deadline.advance(root, "acquire", {"program": PROGRAM, "program_runs": 17}, state["revision"])
    state = deadline.advance(root, "acquire", {}, state["revision"])
    result = state["results"]["acquire"]
    assert result["complete"] is True and result["reason"] == "source_floors_met"
    assert result["actual_min_run_evaluations"] >= 16  # program runs of 3 designs do not count as optimizer runs
    assert result["program_runs_started"] == 17
    assert state["phase"] != "acquire"


def test_a_failing_program_is_stopped_after_its_first_run_and_named_in_the_result(campaign):
    root, state = campaign
    state = deadline.advance(root, "acquire", {"program": "def generate(seed):\n    return [{'centers_ticks': 5}]\n",
                                               "program_runs": 20}, state["revision"])
    result = state["results"]["acquire"]
    assert result["reason"] == "program_failed" and "could not be scored" in result["program_error"]
    runs = result["program_runs"]
    assert [r["designs"] for r in runs] == [0] and "error" in runs[0]  # the other 19 runs were not spent
    assert result["program_runs_started"] == 1 and result["program_runs_failed"] == 1
    assert state["phase"] == "acquire"  # Marvin can correct the program and call again


def test_a_run_may_return_the_sixteen_designs_it_is_allowed():
    designs, reason, _ = programs.run_once(PROGRAM.replace("range(3)", "range(16)"), 1, time.monotonic() + 60)
    assert reason is None and len(designs) == 16


def test_an_output_beyond_the_limit_is_named_as_such():
    code = "def generate(seed):\n    return [{'centers_ticks': [[0, 0, 0]] * 400} for _ in range(16)]\n"
    designs, reason, _ = programs.run_once(code, 0, time.monotonic() + 60)
    assert designs is None and "too large" in reason and "numpy" not in reason


def test_unknown_settings_are_still_refused(campaign):
    root, state = campaign
    with runtime._connect(root) as db:
        full = runtime._read(db)
    with pytest.raises(ValueError, match="unknown acquire settings"):
        validate("acquire", full, runtime._task(full), {"programme": PROGRAM})


def test_a_truncated_split_is_a_fair_sample_and_not_the_best_designs():
    """The sealed reference must represent the held-out elite, so truncation may not look at the reward."""
    from statistics import median

    from agenticdd.marvin.data_stage import take_split

    rows = [{"key": f"k{run}-{i}", "root": f"run{run}", "score": 1000 + 37 * run + i}
            for run in range(40) for i in range(10)]
    chosen = take_split(rows, size=100, min_runs=20)
    assert len(chosen) == 100 and len({r["root"] for r in chosen}) >= 20
    assert chosen == take_split(list(reversed(rows)), size=100, min_runs=20)  # deterministic
    everything, kept = median(r["score"] for r in rows), median(r["score"] for r in chosen)
    assert abs(kept - everything) < 0.1 * (max(r["score"] for r in rows) - min(r["score"] for r in rows))
    assert take_split(rows[:50], size=100, min_runs=20) == rows[:50]  # nothing to truncate


def test_nevergrad_stops_early_when_it_cannot_pass_the_threshold_set_by_the_program(tmp_path):
    """Too few program runs, far better than Nevergrad: the stage must say so instead of using up its time."""
    pytest.importorskip("agenticdd_heilbronn")  # the example problem must be installed: pip install ./examples/heilbronn
    from pathlib import Path

    contract = json.loads((Path(__file__).resolve().parents[1] / "examples" / "heilbronn" / "contract.json").read_text())
    contract["budget"] = {"wall_seconds": 600, "cpu_count": 1, "gpu_count": 0}
    from agenticdd import public_contract

    root = tmp_path / "c"
    runtime.create(root, public_contract.translate(contract), development=True, mode="rehearsal",
                   driver="deterministic", seed=3, device="cpu")
    state = runtime.inspect(root)
    state = deadline.advance(root, "prior", {}, state["revision"])
    state = deadline.advance(root, "pilot", {}, state["revision"])
    good = '''
import numpy as np
from itertools import combinations
N, GRID = 13, 10**7
I, J, K = np.array(list(combinations(range(N), 3))).T
def smallest(p):
    a, b, c = p[I], p[J], p[K]
    return np.abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])).min()
def generate(seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(8):
        p = rng.random((N, 2)); best = smallest(p)
        for it in range(1500):
            q = p.copy(); i = rng.integers(N); q[i] = np.clip(q[i] + 0.05 * rng.normal(size=2), 0, 1)
            v = smallest(q)
            if v >= best: p, best = q, v
        out.append({"points_ticks": np.rint(p * GRID).astype(int).tolist()})
    return out
'''
    state = deadline.advance(root, "acquire", {"program": good, "program_runs": 8}, state["revision"])
    assert state["results"]["acquire"]["reason"] == "program_runs_done"
    started = time.monotonic()
    state = deadline.advance(root, "acquire", {}, state["revision"])
    result = state["results"]["acquire"]
    assert result["reason"] == "program_runs_needed" and result["complete"] is False
    assert result["program_runs_needed"]["set"] in ("training", "elite_reference", "holdout")
    assert result["program_runs_needed"]["missing"] > 0 and "Nevergrad runs in a row" in result["program_runs_needed"]["why"]
    assert state["phase"] == "acquire"  # open for more program runs
    assert time.monotonic() - started < 120  # far less than the data share of the budget


def test_with_nevergrad_switched_off_program_runs_fill_every_set(campaign):
    root, state = campaign
    off = {"program": PROGRAM, "program_runs": 64, "optimizer": "none"}
    state = deadline.advance(root, "acquire", off, state["revision"])
    result = state["results"]["acquire"]
    assert result["reason"] == "program_runs_done"
    assert {r["split"] for r in result["program_runs"]} == {"training", "elite_reference", "holdout", "probe_holdout"}
    # without a program and without Nevergrad the stage does nothing and says what is missing
    state = deadline.advance(root, "acquire", {"optimizer": "none"}, state["revision"])
    result = state["results"]["acquire"]
    assert result["reason"] == "program_runs_needed" and state["phase"] == "acquire"
    needed = result["program_runs_needed"]
    assert needed["why"] == "Nevergrad is switched off" and needed["missing"] > 0 and needed["runs_at_least"] > 0
    for _ in range(6):  # later calls go to the sets that still lack designs
        state = deadline.advance(root, "acquire", off, state["revision"])
        if state["results"]["acquire"]["complete"]:
            break
    result = state["results"]["acquire"]
    assert result["reason"] == "source_floors_met" and state["phase"] != "acquire"
    with runtime._connect(root) as db:
        stored = runtime._read(db)
    assert all(programs.is_program(r["optimizer"]) for r in stored["results"]["acquire"]["roots"])  # no Nevergrad run
    with pytest.raises(ValueError, match="optimizer"):
        validate("acquire", stored, runtime._task(stored), {"optimizer": "no-such-optimizer"})
