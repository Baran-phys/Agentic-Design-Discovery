"""Heilbronn's triangle problem in the unit square, as an AgenticDD problem.

A design is n points with integer coordinates, on a grid of 10^7 ticks to the
side of the square. The reward is twice the area of the smallest triangle
spanned by three of the points, in ticks squared. It is an exact integer and
larger is better: reward / (2 * 10^14) is the smallest triangle area.

This file is also a template for your own problem. A problem is a `Task` class
with the methods below and an independent checker (`replay`), both named in
setup.cfg. The host calls `verify` for every design; a result is certified only
if `replay`, run in a separate interpreter, agrees.
"""
from itertools import combinations

import numpy as np

GRID = 10**7
HOST_GRID = 10**9  # the grid of the host's near-copy guard for point sets in the unit cube
EQUIVALENCES = ("square-isometries-and-relabeling", "relabeling")


def _points(obj, count):
    """The list of points if the design is well formed, otherwise None."""
    if not isinstance(obj, dict) or set(obj) != {"points_ticks"}:
        return None
    points = obj["points_ticks"]
    if not isinstance(points, list) or len(points) != count:
        return None
    for p in points:
        if not isinstance(p, list) or len(p) != 2 or any(type(x) is not int or not 0 <= x <= GRID for x in p):
            return None
    return points


def _smallest(points):
    """(twice the smallest area, indices of that triangle). Exact: every product is below 2^63."""
    p = np.asarray(points, dtype=np.int64)
    i, j, k = _triples(len(points))
    a, b, c = p[i], p[j], p[k]
    areas = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    at = int(areas.argmin())
    return int(areas[at]), [int(i[at]), int(j[at]), int(k[at])]


_TRIPLES = {}


def _triples(count):
    if count not in _TRIPLES:
        _TRIPLES[count] = tuple(np.array(list(combinations(range(count), 3))).T)
    return _TRIPLES[count]


def _key(points, equivalence):
    """One string per class of designs that the contract counts as the same."""
    images = [sorted(map(tuple, points))]
    if equivalence == "square-isometries-and-relabeling":
        for swap in (False, True):
            for flip_x in (False, True):
                for flip_y in (False, True):
                    image = []
                    for x, y in points:
                        if swap:
                            x, y = y, x
                        image.append((GRID - x if flip_x else x, GRID - y if flip_y else y))
                    images.append(sorted(image))
    return ";".join(f"{x},{y}" for x, y in min(images))


class Task:
    name = "heilbronn-square"
    version = "heilbronn-square-v1"
    verifier = "heilbronn-min-triangle-v1"
    symmetry = "set"  # the points are exchangeable: the model must not depend on their order
    raw_score_description = "Twice the smallest triangle area in ticks squared, before rounding to the grid"
    reward_display = {"label": "smallest triangle area", "divide_by": 2 * GRID * GRID}  # how figures show the reward

    def __init__(self, spec):
        if not isinstance(spec, dict) or set(spec) != {"name", "count", "equivalence"}:
            raise ValueError("expected the fields name, count and equivalence")
        if type(spec["count"]) is not int or not 3 <= spec["count"] <= 64:
            raise ValueError("count must be an integer in [3, 64]")
        if spec["equivalence"] not in EQUIVALENCES:
            raise ValueError(f"equivalence must be one of {EQUIVALENCES}")
        self.count = spec["count"]
        self.equivalence = spec["equivalence"]
        self.shape = 2, self.count  # the raw design: row 0 holds the x coordinates, row 1 the y coordinates
        self._i, self._j, self._k = _triples(self.count)

    @property
    def specification(self):
        return {"name": self.name, "count": self.count, "equivalence": self.equivalence}

    # ---- raw designs: what the optimizer and the flow model work with
    def prior(self, seed):
        """A random design: the chance baseline and the starting point of an optimizer run."""
        return np.random.default_rng(seed).random(self.shape).tolist()

    random_start = prior

    def nevergrad_space(self, ng, seed):
        space = ng.p.Array(shape=self.shape, lower=0.0, upper=1.0)
        space.value = np.asarray(self.random_start(seed))
        return space, lambda value: value.tolist()

    def _raw(self, raw):
        a = np.asarray(raw)
        if a.shape != self.shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"expected a finite numerical raw design with shape {self.shape}")
        return a.astype(np.float64)

    def encode(self, obj):
        return (np.asarray(obj["points_ticks"], dtype=np.float64).T / GRID).tolist()

    def decode(self, raw):
        """Project into the square and round to the grid. Nothing else is changed."""
        p = np.clip(self._raw(raw).T, 0, 1)
        return {"points_ticks": np.rint(p * GRID).astype(np.int64).tolist()}

    def repair(self, raw, repair, seed):
        """This problem has no repair: a proposal is scored as it is."""
        return self.decode(raw)

    def _areas(self, p):
        a, b, c = p[self._i], p[self._j], p[self._k]
        return np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))

    def raw_score(self, raw):
        return float(self._areas(self._raw(raw).T).min() * GRID * GRID)

    def features(self, obj):
        """A few numbers that summarise a design; the host uses them to test whether reward is learnable."""
        p = np.asarray(obj["points_ticks"], dtype=np.float64) / GRID
        areas = np.sort(self._areas(p))
        wall = np.minimum(p, 1 - p).min(axis=1)
        centre = np.linalg.norm(p - 0.5, axis=1)
        return np.concatenate([np.quantile(v, (0.1, 0.5, 0.9)) for v in (areas, wall, centre)]).tolist()

    # ---- constraints
    def validate(self, repair, constraints):
        if repair != {}:
            raise ValueError("this problem has no repair settings")
        if not isinstance(constraints, dict) or set(constraints) - {"min_twice_area"}:
            raise ValueError("the only constraint is min_twice_area")
        bound = constraints.get("min_twice_area", 0)
        if type(bound) is not int or not 0 <= bound <= GRID * GRID:
            raise ValueError("min_twice_area must be an integer in [0, GRID^2]")

    # ---- constraints that the sampler (Euler PCFM) may be steered by; Marvin chooses the values
    sampler_constraints = {
        "min_twice_area": "every triangle has at least this reward (twice its area in ticks squared, "
                          "an integer from 0 to 10**14); a design that satisfies it has at least this reward"
    }

    def check_sampler_constraints(self, constraints):
        self.validate({}, constraints)

    def constraints(self, tensor, constraints):
        """Violations of the hard constraints as a non-negative tensor (zero where satisfied)."""
        import torch

        box = torch.cat(((-tensor).flatten(), (tensor - 1).flatten()))
        bound = constraints.get("min_twice_area", 0) / (GRID * GRID)
        if bound == 0:
            return box.relu()
        i, j, k = (torch.as_tensor(v, device=tensor.device) for v in (self._i, self._j, self._k))
        x, y = tensor[0], tensor[1]
        areas = ((x[j] - x[i]) * (y[k] - y[i]) - (x[k] - x[i]) * (y[j] - y[i])).abs()
        return torch.cat((box, bound - areas)).relu()

    def admissible(self, obj, constraints):
        points = _points(obj, self.count)
        return points is not None and _smallest(points)[0] >= constraints.get("min_twice_area", 0)

    # ---- exact verification
    def verify(self, obj):
        points = _points(obj, self.count)
        if points is None:
            return {"valid": False, "score": 0, "key": None, "object": None,
                    "witness": {"reason": f"expected {self.count} points with integer coordinates in [0, {GRID}]"}}
        score, triangle = _smallest(points)
        return {"valid": True, "score": score, "key": _key(points, self.equivalence), "object": obj,
                "witness": {"twice_area_ticks2": score, "grid_denominator": GRID, "smallest_triangle": triangle}}

    # ---- what counts as a copy of a training design
    def rms_points(self, obj):
        """The points on the host's grid. Two designs are near-copies when, after the best matching of
        their points over the isometries of the square, the root-mean-square displacement is at most 1/1000."""
        return (np.asarray(obj["points_ticks"], dtype=np.int64) * (HOST_GRID // GRID)).tolist()

    @property
    def qualification_examples(self):
        g = GRID
        valid = [[(7 * i * g) // (10 * self.count) + g // 10, ((i * i) % self.count) * g // self.count] for i in range(self.count)]
        return {"valid": {"points_ticks": valid}, "invalid": {"points_ticks": [[0, 0], [g + 1, 0]]}}


def replay(spec, obj):
    """Independent check. It shares no code path with Task.verify beyond the arithmetic of one triangle."""
    count, equivalence = spec["count"], spec["equivalence"]
    points = _points(obj, count)
    if points is None:
        return {"valid": False}
    score = None
    for a in range(count):
        for b in range(a + 1, count):
            for c in range(b + 1, count):
                (x1, y1), (x2, y2), (x3, y3) = points[a], points[b], points[c]
                area = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
                score = area if score is None else min(score, area)
    return {"valid": True, "score": score, "key": _key(points, equivalence)}
