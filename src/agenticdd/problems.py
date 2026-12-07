"""Trusted mathematical tasks for the repaired-generator discovery protocol.

The host owns the protocol. A task supplies the representation, source of random
starts, fixed repair, exact checker, equivalence relation, and PCFM residual.
No runtime code can be selected by a module path in Marvin message.
"""

import hashlib
import json
from fractions import Fraction
from importlib import metadata
from itertools import permutations, product
from math import isfinite, isqrt

import numpy as np

from agenticdd.verification.packing import SCHEMA_VERSION, check_packing

GRID = 10**9


def _keys(values, required, optional=()):
    if (
        not isinstance(values, dict)
        or set(values) - set(required) - set(optional)
        or set(required) - set(values)
    ):
        raise ValueError(f"expected fields {sorted(required)} and optional fields {sorted(optional)}")


def _integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _raw(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"expected a finite numerical raw action with shape {shape}")
    return a.astype(np.float64)


def _rejected(reason):
    return {"valid": False, "score": 0, "key": None, "object": None, "witness": {"reason": reason}}


def _valid_integer_matrix(rows, count, dim, member):
    return (
        isinstance(rows, list)
        and len(rows) == count
        and all(
            isinstance(row, list) and len(row) == dim and all(type(x) is int and member(x) for x in row)
            for row in rows
        )
    )


def _matrix_key(rows):
    # Commas and semicolons are disjoint from the alphabet of signed integers.
    return ";".join(",".join(map(str, row)) for row in rows)


def projected_ascent(raw, *, project, neighbors, score, steps):
    """Apply a fixed projection and a bounded greedy local ascent.

    ``neighbors`` proposes one finite neighborhood from the current object;
    each proposal is projected and judged by the same search objective. Domain
    checks and exact certification remain separate from this cheap search.
    """
    _integer(steps, 0, 64, "repair steps")
    current = project(raw)
    if steps == 0:
        return current
    value = score(current)
    for _ in range(steps):
        best, best_score = current, value
        for proposal in neighbors(current, value):
            trial = project(proposal)
            trial_score = score(trial)
            if trial_score > best_score:
                best, best_score = trial, trial_score
        if best_score == value:
            break
        current, value = best, best_score
    return current


class UnitCubePacking:
    name = "unit-cube-packing"
    version = "unit-cube-packing-v1"
    verifier = "unit-cube-grid-radius-v1"
    symmetry = "set"

    def __init__(self, spec):
        _keys(spec, ("name", "count", "dimension", "equivalence"))
        self.count = _integer(spec["count"], 2, 256, "count")
        self.dimension = _integer(spec["dimension"], 2, 3, "dimension")
        self.equivalence = spec["equivalence"]
        if self.equivalence not in ("cube-isometries-and-relabeling", "relabeling"):
            raise ValueError("unsupported packing equivalence")
        self.shape = self.dimension, self.count
        self.pairs = np.triu_indices(self.count, k=1)

    @property
    def specification(self):
        return {
            "name": self.name,
            "count": self.count,
            "dimension": self.dimension,
            "equivalence": self.equivalence,
        }

    def prior(self, seed):
        return np.random.default_rng(seed).random(self.shape).tolist()

    random_start = prior

    def nevergrad_space(self, ng, seed):
        space = ng.p.Array(shape=self.shape, lower=0.0, upper=1.0)
        space.value = np.asarray(self.random_start(seed))
        return space, lambda value: value.tolist()

    def encode(self, obj):
        return (np.asarray(obj["centers_ticks"], dtype=np.float64).T / GRID).tolist()

    def features(self, obj):
        p = np.asarray(obj["centers_ticks"], dtype=np.float64) / GRID
        left, right = self.pairs
        distance = np.linalg.norm(p[left] - p[right], axis=1)
        wall = np.minimum(p, 1 - p).min(axis=1)
        nearest = np.full(self.count, np.inf)
        np.minimum.at(nearest, left, distance)
        np.minimum.at(nearest, right, distance)
        return np.concatenate([np.quantile(v, (0.1, 0.5, 0.9)) for v in (distance, wall, nearest)]).tolist()

    def validate(self, repair, constraints):
        _keys(repair, ("steps", "step_size"))
        _integer(repair["steps"], 0, 64, "repair steps")
        step = repair["step_size"]
        if type(step) not in (int, float) or not isfinite(step) or not 0 < step <= 0.5:
            raise ValueError("packing repair step_size must be finite in (0, 0.5]")
        _keys(constraints, (), ("min_radius_ticks",))
        _integer(constraints.get("min_radius_ticks", 0), 0, GRID // 2, "min_radius_ticks")

    def constraints(self, tensor, constraints):
        """One-sided wall and pair violations at the declared radius."""
        import torch

        r = constraints.get("min_radius_ticks", 0) / GRID
        wall = torch.cat(((r - tensor).flatten(), (tensor + r - 1).flatten()))
        if r == 0:
            return wall.relu()
        left, right = torch.triu_indices(self.count, self.count, 1, device=tensor.device)
        distances = torch.linalg.vector_norm(tensor[:, left] - tensor[:, right], dim=0)
        return torch.cat((wall, 2 * r - distances)).relu()

    def admissible(self, obj, constraints):
        score = self._score(obj)
        return score is not None and score >= constraints.get("min_radius_ticks", 0)

    def _score(self, obj):
        if not isinstance(obj, dict) or set(obj) != {"centers_ticks"}:
            return None
        centers = obj["centers_ticks"]
        if not _valid_integer_matrix(centers, self.count, self.dimension, lambda n: 0 <= n <= GRID):
            return None
        wall = min(min(x, GRID - x) for row in centers for x in row)
        distance2 = min(
            sum((x - y) ** 2 for x, y in zip(row, other))
            for i, row in enumerate(centers)
            for other in centers[:i]
        )
        return min(wall, isqrt(distance2) // 2)

    def verify(self, obj):
        score = self._score(obj)
        if score is None:
            return _rejected("expected a packing on the integer unit-cube grid")
        rows = obj["centers_ticks"]
        instance = {"box": ["1"] * self.dimension, "count": self.count}
        certificate = {
            "schema_version": SCHEMA_VERSION,
            "field": "Q",
            "radius": str(Fraction(score, GRID)),
            "centers": [[str(Fraction(x, GRID)) for x in row] for row in rows],
        }
        # The existing rational checker independently tests every submitted inequality.
        checked = check_packing(instance, certificate)
        canonical = sorted(map(tuple, rows))
        if self.equivalence == "cube-isometries-and-relabeling":
            for axes in permutations(range(self.dimension)):
                for flips in product((False, True), repeat=self.dimension):
                    transformed = sorted(
                        tuple(GRID - row[a] if flip else row[a] for a, flip in zip(axes, flips))
                        for row in rows
                    )
                    canonical = min(canonical, transformed)
        return {
            "valid": True,
            "score": score,
            "key": _matrix_key(canonical),
            "object": obj,
            "witness": {
                "radius_ticks": score,
                "grid_denominator": GRID,
                "constraints_checked": checked["constraints_checked"],
            },
        }

    raw_score_description = "Signed continuous wall/pair clearance in radius ticks, before projection or rounding"
    reward_display = {"label": "radius (side of the cube = 1)", "divide_by": GRID}

    def _continuous_radius(self, points):
        left, right = self.pairs
        distance = np.linalg.norm(points[left] - points[right], axis=1)
        return min(points.min(), 1 - points.max(), distance.min() / 2)

    def raw_score(self, raw):
        return float(self._continuous_radius(_raw(raw, self.shape).T) * GRID)

    def repair(self, raw, repair, seed):
        """Project into the box, then ascend the minimum wall/pair clearance.

        Use the near-active constraint normals to avoid ignoring ties and up to
        three trial step sizes. Keep the highest *actual* clearance, including
        the unmodified incumbent. The registered iteration count bounds work.
        """
        left, right = self.pairs
        rng = np.random.default_rng(seed)

        def neighbors(p, before):
            step = repair["step_size"]
            delta = p[left] - p[right]
            distance = np.linalg.norm(delta, axis=1)
            pair = distance / 2
            # Triangular weighting of near-active bottlenecks is bounded in [0,1].
            weight = np.maximum(0, 1 - (pair - before) / step)
            zero = distance == 0
            if np.any(zero):
                delta[zero] = rng.normal(size=(int(zero.sum()), self.dimension))
                distance[zero] = np.linalg.norm(delta[zero], axis=1)
            normal = (weight / 2 / np.maximum(distance, 1e-14))[:, None] * delta
            gradient = np.maximum(0, 1 - (p - before) / step) - np.maximum(0, 1 - (1 - p - before) / step)
            np.add.at(gradient, left, normal)
            np.add.at(gradient, right, -normal)
            gradient /= max(np.linalg.norm(gradient, axis=1).max(), 1e-14)
            for scale in (step, step / 2, step / 4):
                yield p + scale * gradient

        p = projected_ascent(
            _raw(raw, self.shape).T,
            project=lambda x: np.clip(x, 0, 1),
            neighbors=neighbors,
            score=self._continuous_radius,
            steps=repair["steps"],
        )
        return {"centers_ticks": np.rint(p * GRID).astype(np.int64).tolist()}


def _determinant(rows):
    """Bareiss elimination with exact divisions over the integers."""
    a = [list(row) for row in rows]
    sign, previous = 1, 1
    for k in range(len(a) - 1):
        pivot = next((i for i in range(k, len(a)) if a[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            sign = -sign
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                a[i][j] = (a[k][k] * a[i][j] - a[i][k] * a[k][j]) // previous
        previous = a[k][k]
    return sign * a[-1][-1]


def _signed_rows(rows):
    return tuple(sorted(min(tuple(row), tuple(-x for x in row)) for row in rows))


def _signed_matrix_key(rows, transpose):
    # Fix an anchor row to all pluses by column sign changes. Varying the
    # anchor and the column order enumerates the same set of representatives
    # throughout the orbit; each remaining signed row orbit has a unique key.
    best = None
    for matrix in [rows, list(zip(*rows))] if transpose else [rows]:
        for anchor in matrix:
            normalized = [[x * y for x, y in zip(row, anchor)] for row in matrix]
            for perm in permutations(range(len(rows))):
                form = _signed_rows([[row[j] for j in perm] for row in normalized])
                if best is None or form < best:
                    best = form
    return best


class SignDeterminant:
    name = "sign-determinant"
    version = "sign-determinant-v1"
    verifier = "integer-sign-determinant-v1"
    symmetry = "ordered"

    def __init__(self, spec):
        _keys(spec, ("name", "order", "equivalence"))
        self.order = _integer(spec["order"], 2, 12, "order")
        self.shape = self.order, self.order
        self.equivalence = spec["equivalence"]
        if self.equivalence not in (
            "labelled",
            "signed-rows",
            "signed-rows-columns",
            "signed-rows-columns-transpose",
        ):
            raise ValueError("unsupported sign-matrix equivalence")
        if self.equivalence.startswith("signed-rows-columns") and self.order > 6:
            raise ValueError("exhaustive signed-column canonicalization supports orders up to 6")

    @property
    def specification(self):
        return {"name": self.name, "order": self.order, "equivalence": self.equivalence}

    def prior(self, seed):
        return np.random.default_rng(seed).uniform(-1, 1, self.shape).tolist()

    random_start = prior

    def nevergrad_space(self, ng, seed):
        size = self.order**2
        space = ng.p.TransitionChoice((-1, 1), repetitions=size)
        space.value = tuple(np.random.default_rng(seed).choice((-1, 1), size=size).tolist())
        return space, lambda value: np.reshape(value, self.shape).tolist()

    def encode(self, obj):
        return [row.copy() for row in obj["matrix"]]

    def features(self, obj):
        singular = np.linalg.svd(np.asarray(obj["matrix"], dtype=np.float64), compute_uv=False)
        return (singular / self.order).tolist()

    def validate(self, repair, constraints):
        _keys(repair, ("steps",))
        _integer(repair["steps"], 0, 64, "repair steps")
        _keys(constraints, (), ("sign_entries",))
        if constraints.get("sign_entries", True) is not True:
            raise ValueError("this task registers PCFM with sign-entry equations")

    def constraints(self, tensor, constraints):
        return (tensor.square() - 1).flatten()

    def admissible(self, obj, constraints):
        return (
            isinstance(obj, dict)
            and set(obj) == {"matrix"}
            and _valid_integer_matrix(obj["matrix"], self.order, self.order, lambda n: n in (-1, 1))
        )

    def verify(self, obj):
        if not self.admissible(obj, {}):
            return _rejected("expected a square integer matrix with entries in {-1,1}")
        rows = obj["matrix"]
        value = _determinant(rows)
        if self.equivalence == "labelled":
            canonical = rows
        elif self.equivalence == "signed-rows":
            canonical = _signed_rows(rows)
        else:
            canonical = _signed_matrix_key(rows, self.equivalence.endswith("transpose"))
        return {
            "valid": True,
            "score": abs(value),
            "key": _matrix_key(canonical),
            "object": obj,
            "witness": {
                "determinant": value,
                "order": self.order,
                "arithmetic": "integer Bareiss elimination",
            },
        }

    raw_score_description = "Absolute determinant of an already valid sign matrix; off-domain draws are unscored"

    def raw_score(self, raw):
        matrix = _raw(raw, self.shape)
        if not np.all(np.abs(matrix) == 1):
            return None
        return abs(_determinant(matrix.astype(int).tolist()))

    def repair(self, raw, repair, seed):
        """Project every entry to a sign; move to the best single flip per iteration."""

        def neighbors(rows, value):
            for index in np.ndindex(self.shape):
                candidate = rows.copy()
                candidate[index] *= -1
                yield candidate

        # The search ranking uses floating point. Certification uses independent exact arithmetic.
        rows = projected_ascent(
            _raw(raw, self.shape),
            project=lambda x: np.where(x >= 0, 1, -1),
            neighbors=neighbors,
            score=lambda x: round(abs(np.linalg.det(x))),
            steps=repair["steps"],
        )
        return {"matrix": rows.tolist()}


_TASKS = {cls.name: cls for cls in (UnitCubePacking, SignDeterminant)}
ENTRY_POINT_GROUP = "agenticdd.discovery_tasks"


def _installed(name):
    groups = metadata.entry_points()
    if hasattr(groups, "select"):
        group = groups.select(group=ENTRY_POINT_GROUP)
    else:  # Python 3.9's importlib.metadata returns a mapping of group to entries.
        group = groups.get(ENTRY_POINT_GROUP, ())
    return [entry for entry in group if entry.name == name]


def register_task(name, factory):
    """Register a trusted in-process factory under a unique name."""
    if not isinstance(name, str) or not name.strip() or not callable(factory):
        raise ValueError("a task requires a nonempty name and a callable factory")
    if name in _TASKS or _installed(name):
        raise ValueError(f"Duplicate mathematical task name: {name}")
    _TASKS[name] = factory


class _RegisteredTask:
    """Attach immutable factory inputs to adapters that do not expose their own."""

    def __init__(self, implementation, canonical_spec):
        self._implementation = implementation
        self._canonical_spec = canonical_spec

    @property
    def specification(self):
        return json.loads(self._canonical_spec)

    def __getattr__(self, attr):
        return getattr(self._implementation, attr)


def task_specification(task):
    """The host compares this entire JSON value at creation and at each action."""
    if not isinstance(getattr(task, "version", None), str) or not task.version.strip():
        raise ValueError("adapter needs a nonempty implementation version")
    # Direct injection without a specification is supported only for parameterless tasks.
    spec = getattr(task, "specification", {"name": task.name})
    if not isinstance(spec, dict) or spec.get("name") != task.name:
        raise ValueError("adapter specification must identify its implementation")
    return json.loads(json.dumps(spec, sort_keys=True, allow_nan=False))


def get_task(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError("unknown mathematical task")
    name = spec["name"]
    installed = _installed(name)
    count = len(installed) + int(name in _TASKS)
    if count > 1:
        raise ValueError(f"Ambiguous mathematical task name: {name}")
    if count == 0:
        raise ValueError(f"unknown mathematical task: {name}")
    factory = _TASKS[name] if name in _TASKS else installed[0].load()
    if not callable(factory):
        raise ValueError("installed mathematical task entry point must be a factory")
    canonical = json.dumps(spec, sort_keys=True, allow_nan=False)
    task = factory(json.loads(canonical))
    if getattr(task, "name", None) != name:
        raise ValueError("registered implementation does not match the contract task name")
    if not hasattr(task, "specification"):
        task = _RegisteredTask(task, canonical)
    if json.dumps(task_specification(task), sort_keys=True, allow_nan=False) != canonical:
        raise ValueError("registered implementation returned a different task specification")
    return task


def example_contract(name):
    """Illustrative mathematician-owned contracts; scores maximize integer units.

    In the determinant example, columns are labeled. Signed row equivalence is
    an explicit choice and does not identify all Hadamard-equivalent matrices.
    """
    if name == "cube21":
        spec = {
            "name": "unit-cube-packing",
            "count": 21,
            "dimension": 3,
            "equivalence": "cube-isometries-and-relabeling",
        }
        settings = {
            "objective": "Maximize the certified equal-sphere radius in billionths of the cube side.",
            "hard_constraints": "Twenty-one centers on the closed unit-cube grid. Balls must clear every wall and pair.",
            "known_bounds": {
                "upper_radius_ticks": GRID // 2,
                "reference_radius_ticks": 177162268,
                "reference": "N=21 fitted data in the cube21-pcfm-70 comparison",
            },
            "repair": {"steps": 4, "step_size": 0.01},
            "constraints": {"min_radius_ticks": 0},
            "capture_score": 45_000_000,
            "quality_bar": 165_000_000,
        }
    elif name == "sign-determinant":
        spec = {"name": "sign-determinant", "order": 5, "equivalence": "signed-rows"}
        settings = {
            "objective": "Maximize the absolute determinant of a sign matrix with five labeled columns.",
            "hard_constraints": "Square 5 by 5 matrices with every entry exactly -1 or +1.",
            "known_bounds": {
                "attained_score": 48,
                "upper_score": 48,
                "reason": "J-2I attains 48. A sign determinant is divisible by 16 and Hadamard bounds it by 5^(5/2).",
            },
            "repair": {"steps": 1},
            "constraints": {"sign_entries": True},
            "capture_score": 32,
            "quality_bar": 48,
        }
    else:
        raise ValueError("example name must be cube21 or sign-determinant")
    task = get_task(spec)
    return dict(
        version="1",
        task=spec,
        verifier=task.verifier,
        equivalence=task.equivalence,
        budget=2_000_000,
        baseline_trials=1024,
        cheap_trials=8,
        capture_trials=128,
        source_tolerance=0.05,
        invalid_reward=-1,
        seed=8675309,
        costs={"repair_verify": 100, "verify": 1, "sample_step": 1, "fit_update": 4, "nft_update": 4},
        **settings,
    )


def generate_data(task, repair, *, train, reference, seed, constraints=None):
    """Generate a declared per-orbit source with disjoint fit and reference roots.

    This data source retains the first verified representative of each new
    mathematical class. Supplied sampler constraints filter this source before
    fitting. Its reference rate is relative to that conditional, deduplicated source. The independent random-repair baseline is unfiltered.
    Other sources, including supplied witnesses, enter via the same data JSON.
    """
    task.validate(repair, {} if constraints is None else constraints)
    source_spec = json.dumps(
        task_specification(task), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    source_id = hashlib.sha256(source_spec.encode()).hexdigest()
    result, known = {}, set()
    for split, count in (("train", train), ("reference", reference)):
        _integer(count, 1, 20000, f"{split} roots")
        rows = []
        for attempt in range(max(128, 16 * count)):
            provenance = f"{task.name}:{task.version}:{source_id}:{seed}:{split}:{attempt}"
            child_seed = int.from_bytes(hashlib.sha256(provenance.encode()).digest()[:8], "big")
            obj = task.repair(task.random_start(child_seed), repair, child_seed)
            checked = task.verify(obj)
            if checked["valid"] and checked["key"] not in known:
                if constraints is not None and not task.admissible(checked["object"], constraints):
                    continue
                rows.append({"root": provenance, "object": checked["object"]})
                known.add(checked["key"])
                if len(rows) == count:
                    break
        if len(rows) != count:
            raise ValueError(
                f"Could obtain only {len(rows)} of {count} distinct admissible {split} orbits. "
                "Check the source constraints, supply other data or choose an instance with more distinguishable structures."
            )
        result[split] = rows
    return result
