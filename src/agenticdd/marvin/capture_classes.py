"""Capture guards on verified designs, independent of certificate identity."""

from fractions import Fraction
from itertools import permutations, product
from math import isqrt

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from agenticdd.contract import digest
from agenticdd.discrete_policy import alphabet_sizes
from agenticdd.problems import GRID


class PackingIndex:
    """Lossless candidate filtering for RMS distance modulo relabeling and cube isometries."""

    def __init__(self, rows, tolerance_ticks, points_of=None):
        self.tolerance_ticks = tolerance_ticks
        points_of = points_of or (lambda obj: obj["centers_ticks"])
        self.points = [np.asarray(points_of(r["object"]), dtype=np.int64) for r in rows]
        self.features = [self.signature(p) for p in self.points]
        self.tree = cKDTree(self.features) if rows else None

    @staticmethod
    def signature(points):
        # Fold each center into the cube's fundamental region, then sort each
        # coordinate across spheres. Sorting scalar lists minimizes squared
        # assignment cost. This lower bound is invariant under all isometries.
        folded = np.sort(np.abs(2 * points - GRID), axis=1)
        return np.sort(folded, axis=0).ravel()

    def matches(self, point, feature, allowed=None):
        if self.tree is None:
            return
        limit = len(point) * self.tolerance_ticks**2
        # Features measure twice the coordinate displacement. The integer
        # infinity-norm cutoff contains every possible true neighbour.
        candidates = self.tree.query_ball_point(feature, isqrt(4 * limit), p=np.inf)
        orientations = None
        for i in sorted(candidates):
            if allowed is not None and i not in allowed:
                continue
            delta = self.features[i] - feature
            if delta @ delta > 4 * limit:
                continue
            if orientations is None:
                orientations = list(_orientations(point))
            fixed = self.points[i]
            if _matches_orientations(fixed, orientations, limit):
                yield i


def _orientations(point):
    d = point.shape[1]
    for axes in permutations(range(d)):
        ordered = point[:, axes]
        for flips in product([False, True], repeat=d):
            yield np.where(flips, GRID - ordered, ordered)


def _matches_orientations(fixed, orientations, limit):
    sorted_fixed = np.sort(fixed, axis=0)
    for other in orientations:
        # Independent one-dimensional matching is a lower bound for any
        # joint assignment. The initial maximum test bounds the integer sum.
        delta = sorted_fixed - np.sort(other, axis=0)
        if np.max(np.abs(delta)) > isqrt(limit) or np.sum(delta * delta) > limit:
            continue
        delta = fixed[:, None, :] - other[None, :, :]
        costs = np.minimum(np.einsum("ijk,ijk->ij", delta, delta), limit + 1)
        if (
            np.sum(np.min(costs, axis=1)) > limit
            or np.sum(np.min(costs, axis=0)) > limit
        ):
            continue
        left, right = linear_sum_assignment(costs)
        if costs[left, right].sum() <= limit:
            return True
        if len(costs) * (limit + 1) >= 2**52:
            # The full sum for the largest supported boxes can exceed the
            # exact-integer range of the double-precision assignment solver.
            # Check its optimum with integer weights before rejecting a match.
            import networkx as nx

            n = len(costs)
            graph = nx.DiGraph()
            graph.add_nodes_from((i, {"demand": -1}) for i in range(n))
            graph.add_nodes_from((n + i, {"demand": 1}) for i in range(n))
            graph.add_weighted_edges_from(
                (i, n + j, int(costs[i, j])) for i, j in zip(*np.where(costs <= limit))
            )
            try:
                total, _ = nx.network_simplex(graph)
            except nx.NetworkXUnfeasible:
                continue
            if total <= limit:
                return True
    return False


def point_set(task):
    """How to read a design as integer points on the unit-cube grid, or None.

    The cube packing task has it built in. Any other task whose designs are
    point sets in the unit cube, counted up to relabeling and the isometries of
    the cube, opts in with a method rms_points(object).
    """
    if getattr(task, "name", "") == "unit-cube-packing":
        return lambda obj: obj["centers_ticks"]
    reader = getattr(task, "rms_points", None)
    return reader if callable(reader) else None


class Classes:
    def __init__(self, task, packing_rms):
        self.task = task
        self.packing_rms = None
        self.points_of = point_set(task)
        if self.points_of is not None:
            if not packing_rms or any(
                packing_rms.get(k) != expected
                for k, expected in {
                    "metric": "minimum_rms_per_sphere",
                    "symmetry": "sphere_permutations_and_signed_axis_permutations_about_cube_center",
                    "boundary": "inclusive",
                    "copy_against": "all_training_designs",
                    "distinct": "greedy_representatives_in_ascending_verified_key_order",
                    "denominator": "all_panel_draws",
                }.items()
            ):
                raise ValueError(
                    "cube packing requires a registered matching and RMS guard convention"
                )
            radius = Fraction(packing_rms["tolerance"])
            ticks = radius * GRID
            if radius != Fraction(1, 1000) or ticks.denominator != 1:
                raise ValueError(
                    "capture.packing_rms.tolerance must equal 1/1000 on the packing grid"
                )
            self.packing_rms = packing_rms
            self.tolerance_ticks = int(ticks)
            self.name = f"sphere-rms-{float(radius):g}-matched-cube-isometries"
        elif callable(getattr(task, "capture_class", None)):
            self.name = "adapter-capture-class"
        elif alphabet_sizes(task):
            self.name = "exact-verified-class"
        else:
            raise ValueError(
                "continuous adapter must supply a displacement-tolerant capture_class(object)"
            )

    def _key(self, row):
        if self.name == "exact-verified-class":
            return row["key"]
        return digest(self.task.capture_class(row["object"]))

    def annotate(self, training, panel):
        valid = [r for r in panel if r["valid"]]
        if self.packing_rms is None:
            train = {self._key(r) for r in training}
            for row in valid:
                row["capture_class"] = self._key(row)
                row["training_copy"] = row["capture_class"] in train
            return
        train = PackingIndex(training, self.tolerance_ticks, self.points_of)
        # Tolerance-nearness is not transitive. Choose greedy representatives
        # in deterministic verified-key order, independent of panel draw order.
        valid.sort(key=lambda r: r["key"])
        children = PackingIndex(valid, self.tolerance_ticks, self.points_of)
        representatives = set()
        for i, (row, point, signature) in enumerate(
            zip(valid, children.points, children.features)
        ):
            row["training_copy"] = (
                next(train.matches(point, signature), None) is not None
            )
            representative = next(
                children.matches(point, signature, allowed=representatives), None
            )
            if representative is None:
                representatives.add(i)
                representative = i
            row["capture_class"] = representative
