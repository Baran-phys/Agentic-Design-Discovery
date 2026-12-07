"""The Heilbronn example problem: n points in the unit square, reward = smallest triangle."""
import importlib.util
import random
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    path = ROOT / "examples" / "heilbronn" / "agenticdd_heilbronn.py"
    spec = importlib.util.spec_from_file_location("agenticdd_heilbronn_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load()
SPEC = {"name": "heilbronn-square", "count": 6, "equivalence": "square-isometries-and-relabeling"}


def task(count=6):
    return H.Task({**SPEC, "count": count})


def oracle(points):
    """Twice the smallest triangle area, by exact rational arithmetic."""
    q = [(Fraction(x), Fraction(y)) for x, y in points]
    return min(abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) for a, b, c in combinations(q, 3))


def random_points(rng, count):
    return [[rng.randrange(H.GRID + 1), rng.randrange(H.GRID + 1)] for _ in range(count)]


def test_three_corners_have_twice_area_one():
    t = task(3)
    row = t.verify({"points_ticks": [[0, 0], [H.GRID, 0], [0, H.GRID]]})
    assert row["valid"] and row["score"] == H.GRID**2


def test_score_is_the_exact_smallest_triangle_on_random_designs():
    rng = random.Random(7)
    t = task(6)
    for _ in range(50):
        points = random_points(rng, 6)
        row = t.verify({"points_ticks": points})
        assert row["valid"] and row["score"] == oracle(points)
        a, b, c = row["witness"]["smallest_triangle"]
        assert oracle([points[a], points[b], points[c]]) == row["score"]


def test_collinear_points_are_valid_with_reward_zero():
    row = task(3).verify({"points_ticks": [[0, 0], [5, 5], [9, 9]]})
    assert row["valid"] and row["score"] == 0


@pytest.mark.parametrize("bad", [
    {"points_ticks": [[0, 0], [1, 1]]},
    {"points_ticks": [[0, 0], [1, 1], [-1, 5], [2, 2], [3, 3], [4, 4]]},
    {"points_ticks": [[0, 0], [1, 1], [10**7 + 1, 5], [2, 2], [3, 3], [4, 4]]},
    {"points_ticks": [[0, 0], [1, 1], [0.5, 5], [2, 2], [3, 3], [4, 4]]},
    {"points_ticks": [[0, 0], [1, 1], [True, 5], [2, 2], [3, 3], [4, 4]]},
    {"points": [[0, 0]] * 6},
    [[0, 0]] * 6,
])
def test_malformed_designs_are_rejected(bad):
    assert task(6).verify(bad)["valid"] is False
    assert H.replay(SPEC, bad)["valid"] is False


def test_key_is_invariant_under_the_square_isometries_and_relabeling():
    rng = random.Random(3)
    t = task(6)
    points = random_points(rng, 6)
    key = t.verify({"points_ticks": points})["key"]
    g = H.GRID
    maps = [lambda x, y: (x, y), lambda x, y: (g - x, y), lambda x, y: (x, g - y), lambda x, y: (g - x, g - y),
            lambda x, y: (y, x), lambda x, y: (g - y, x), lambda x, y: (y, g - x), lambda x, y: (g - y, g - x)]
    for f in maps:
        moved = [list(f(x, y)) for x, y in points]
        rng.shuffle(moved)
        assert t.verify({"points_ticks": moved})["key"] == key
    other = random_points(rng, 6)
    assert t.verify({"points_ticks": other})["key"] != key


def test_independent_checker_agrees_with_the_verifier():
    rng = random.Random(11)
    t = task(6)
    for _ in range(20):
        obj = {"points_ticks": random_points(rng, 6)}
        a, b = t.verify(obj), H.replay(SPEC, obj)
        assert b["valid"] and (b["score"], b["key"]) == (a["score"], a["key"])


def test_encode_and_decode_are_inverse_and_the_raw_score_matches():
    rng = random.Random(5)
    t = task(6)
    obj = {"points_ticks": random_points(rng, 6)}
    raw = t.encode(obj)
    assert np.asarray(raw).shape == t.shape == (2, 6)
    assert t.decode(raw) == obj
    assert t.repair(raw, {}, 0) == obj
    assert t.raw_score(raw) == pytest.approx(t.verify(obj)["score"], rel=1e-9)
    assert t.decode(np.full((2, 6), 1.7).tolist())["points_ticks"][0] == [H.GRID, H.GRID]


def test_constraint_is_the_minimum_reward_and_the_specification_round_trips():
    t = task(3)
    t.validate({}, {"min_twice_area": 5})
    with pytest.raises(ValueError):
        t.validate({"steps": 4}, {})
    with pytest.raises(ValueError):
        t.validate({}, {"min_radius_ticks": 1})
    obj = {"points_ticks": [[0, 0], [4, 0], [0, 2]]}
    assert t.admissible(obj, {"min_twice_area": 8}) and not t.admissible(obj, {"min_twice_area": 9})
    assert t.specification == {**SPEC, "count": 3}
    with pytest.raises(ValueError):
        H.Task({**SPEC, "count": 2})


def test_near_copies_are_recognised_by_the_matched_rms_guard():
    from agenticdd.marvin import capture_classes
    from agenticdd.core.profile import floor_profile

    rng = random.Random(1)
    t = task(6)
    rule = floor_profile(6)["packing_rms"]
    classes = capture_classes.Classes(t, rule)
    assert classes.packing_rms is not None
    base = random_points(rng, 6)
    training = [t.verify({"points_ticks": base})]
    shift = H.GRID // 10000  # 1e-4 of the side, below the tolerance of 1e-3
    near = [[min(H.GRID, x + shift), max(0, y - shift)] for x, y in base]
    mirrored = [[H.GRID - x, y] for x, y in near][::-1]
    far = random_points(rng, 6)
    panel = [dict(t.verify({"points_ticks": p}), valid=True) for p in (near, mirrored, far)]
    classes.annotate(training, panel)
    by_points = {str(r["object"]["points_ticks"]): r["training_copy"] for r in panel}
    assert by_points[str(near)] is True and by_points[str(mirrored)] is True and by_points[str(far)] is False


def test_the_sampler_may_be_steered_by_a_floor_on_every_triangle_area():
    import torch

    task = H.Task({"name": "heilbronn-square", "count": 13, "equivalence": "square-isometries-and-relabeling"})
    assert set(task.sampler_constraints) == {"min_twice_area"}
    task.check_sampler_constraints({"min_twice_area": 3 * 10**12})
    for bad in ({"min_twice_area": -1}, {"min_twice_area": 0.5}, {"other": 1}):
        with pytest.raises(ValueError):
            task.check_sampler_constraints(bad)
    raw = torch.tensor(task.prior(0), dtype=torch.float64)
    loose = task.constraints(raw, {})
    tight = task.constraints(raw, {"min_twice_area": 9 * 10**13})
    assert float(loose.sum()) == 0 and float(tight.sum()) > 0  # a random design violates a demanding floor
