"""A problem of your own from a few declarations and an exact reward function.

Two kinds of design are supported:

* ``kind = "real"``: an array of real numbers with ROWS rows and COLUMNS columns, each in [0, 1],
  rounded to a grid of GRID ticks. A column is one point. With EXCHANGEABLE = True the columns
  are unordered (a point set).
* ``kind = "discrete"``: a sequence of LENGTH entries, each one of the integers in ALPHABET.

The problem file declares the constants and defines ``reward(design)``, which returns an exact
non-negative integer to be maximised, and optionally ``valid(design)`` and ``key(design)``.
A separate checker file defines ``reward`` (and ``valid``) again, as different code.
``build_task`` and ``build_checker`` turn the two files into what the host needs.
"""
import json

import numpy as np

HOST_GRID = 10**9


def _declared(ns, name, kinds, default=None):
    value = ns.get(name, default)
    if not isinstance(value, kinds) or isinstance(value, bool) and bool not in (kinds if isinstance(kinds, tuple) else (kinds,)):
        raise ValueError(f"{name} must be declared as {kinds}")
    return value


class _Problem:
    """What both kinds share. ``design`` below is always the plain Python form handed to reward()."""

    raw_score_description = "The reward of the design after rounding"

    def __init__(self, spec):
        if spec != {"name": self.name}:
            raise ValueError(f'the design type of this problem is exactly {{"name": "{self.name}"}}')

    @property
    def specification(self):
        return {"name": self.name}

    def validate(self, repair, constraints):
        if repair != {} or constraints != {}:
            raise ValueError("this problem has no repair settings and no named constraints")

    def admissible(self, obj, constraints):
        design = self._design(obj)
        return design is not None and bool(self._valid(design))

    def repair(self, raw, repair, seed):
        return self.decode(raw)

    def raw_score(self, raw):
        row = self.verify(self.decode(raw))
        return float(row["score"]) if row["valid"] else -1.0

    def _score(self, design):
        value = self._reward(design)
        if type(value) is not int or not 0 <= value <= self.reward_max:
            raise ValueError(f"reward() must return an exact integer in [0, {self.reward_max}], got {value!r}")
        return value

    def verify(self, obj):
        design = self._design(obj)
        if design is None:
            return {"valid": False, "score": 0, "key": None, "object": None, "witness": {"reason": self._format}}
        if not self._valid(design):
            return {"valid": False, "score": 0, "key": None, "object": None, "witness": {"reason": "valid() is false"}}
        score = self._score(design)
        return {"valid": True, "score": score, "key": self._key(design), "object": obj, "witness": {"reward": score}}

    @property
    def qualification_examples(self):
        return {"valid": self.decode(self.prior(0)), "invalid": {self._field: []}}


class _Real(_Problem):
    def __init__(self, spec):
        super().__init__(spec)
        self.shape = self.rows, self.columns
        self._field = "entries_ticks"
        self._format = (f"expected {{\"entries_ticks\": ...}} with {self.columns} columns of {self.rows} "
                        f"integers in [0, {self.grid}]")

    def _design(self, obj):
        if not isinstance(obj, dict) or set(obj) != {"entries_ticks"}:
            return None
        columns = obj["entries_ticks"]
        if not isinstance(columns, list) or len(columns) != self.columns:
            return None
        for c in columns:
            if not isinstance(c, list) or len(c) != self.rows or any(type(x) is not int or not 0 <= x <= self.grid for x in c):
                return None
        return [tuple(c) for c in columns]

    def _default_key(self, design):
        return json.dumps(sorted(design) if self.exchangeable else design, separators=(",", ":"))

    def prior(self, seed):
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
        return (np.asarray(obj["entries_ticks"], dtype=np.float64).T / self.grid).tolist()

    def decode(self, raw):
        columns = np.clip(self._raw(raw).T, 0, 1)
        return {"entries_ticks": np.rint(columns * self.grid).astype(np.int64).tolist()}

    def features(self, obj):
        p = np.asarray(obj["entries_ticks"], dtype=np.float64) / self.grid
        out = [q for row in p.T for q in np.quantile(row, (0.1, 0.5, 0.9))]
        if self.columns > 1:
            d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)[np.triu_indices(self.columns, 1)]
            out += list(np.quantile(d, (0.0, 0.1, 0.5, 0.9)))
        return [float(x) for x in out]

    def constraints(self, tensor, constraints):
        import torch

        return torch.cat(((-tensor).flatten(), (tensor - 1).flatten())).relu()


class _Discrete(_Problem):
    symmetry = "ordered"
    symmetry_group = "none declared"

    def __init__(self, spec):
        super().__init__(spec)
        self.shape = 1, self.length
        self.categorical_sizes = (len(self.alphabet),) * self.length
        self.categorical_codec_version = "own-problem-symbol-index-v1"
        self._field = "values"
        self._index = {v: i for i, v in enumerate(self.alphabet)}
        self._format = f"expected {{\"values\": ...}} with {self.length} entries from {list(self.alphabet)}"

    def _design(self, obj):
        if not isinstance(obj, dict) or set(obj) != {"values"}:
            return None
        values = obj["values"]
        if not isinstance(values, list) or len(values) != self.length or any(type(v) is not int or v not in self._index for v in values):
            return None
        return list(values)

    def _default_key(self, design):
        return json.dumps(design, separators=(",", ":"))

    def categorical_tokens(self, raw):
        a = np.asarray(raw)
        if (a.shape != self.shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all() or np.any(a != np.floor(a))
                or np.any(a < 0) or np.any(a >= len(self.alphabet))):
            raise ValueError("expected one symbol index per entry")
        return a[0].astype(int).tolist()

    def categorical_raw(self, tokens):
        tokens = list(tokens)
        if len(tokens) != self.length or any(type(t) is not int or not 0 <= t < len(self.alphabet) for t in tokens):
            raise ValueError("expected one symbol index per entry")
        return [tokens]

    def prior(self, seed):
        return np.random.default_rng(seed).integers(len(self.alphabet), size=self.shape).tolist()

    random_start = prior

    def nevergrad_space(self, ng, seed):
        space = ng.p.Array(shape=self.shape, lower=0.0, upper=float(len(self.alphabet) - 1))
        space.value = np.asarray(self.prior(seed), dtype=float)
        return space, lambda value: value.tolist()

    def encode(self, obj):
        return [[self._index[v] for v in obj["values"]]]

    def decode(self, raw):
        a = np.asarray(raw)
        if a.shape != self.shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"expected a finite numerical raw design with shape {self.shape}")
        tokens = np.clip(np.rint(a[0]), 0, len(self.alphabet) - 1).astype(int).tolist()
        return {"values": [self.alphabet[t] for t in tokens]}

    def features(self, obj):
        v = np.asarray(obj["values"], dtype=np.float64)
        counts = [float(np.mean(v == s)) for s in self.alphabet]
        centred = v - v.mean()
        scale = float(centred @ centred) or 1.0
        lags = [float(centred[:-k] @ centred[k:]) / scale for k in range(1, min(4, self.length))]
        return counts + lags

    def constraints(self, tensor, constraints):
        import torch

        x = tensor.flatten()
        return torch.cat((-x, x - (len(self.alphabet) - 1))).relu()


def _common(ns):
    name = _declared(ns, "NAME", str)
    if not name or any(not (ch.isalnum() and ch.islower() or ch.isdigit() or ch == "-") for ch in name) or name[0] == "-":
        raise ValueError("NAME must consist of lower-case letters, digits and hyphens")
    reward = ns.get("reward")
    if not callable(reward):
        raise ValueError("the problem file must define reward(design)")
    reward_max = _declared(ns, "REWARD_MAX", int)
    if reward_max < 1:
        raise ValueError("REWARD_MAX must be a positive integer, an upper bound of the reward")
    unit = ns.get("REWARD_UNIT")
    return name, reward, reward_max, unit


def build_task(ns):
    """The Task class of the problem declared in the namespace ``ns`` (usually ``globals()``)."""
    name, reward, reward_max, unit = _common(ns)
    kind = ns.get("KIND")
    valid = ns.get("valid") or (lambda design: True)
    members = dict(name=name, version=f"{name}-own-v1", verifier=f"{name}-exact-v1", reward_max=reward_max,
                   _reward=staticmethod(reward), _valid=staticmethod(valid))
    if unit is not None:
        members["reward_display"] = {"label": str(unit[0]), "divide_by": int(unit[1])}
    if kind == "real":
        rows, columns = _declared(ns, "ROWS", int), _declared(ns, "COLUMNS", int)
        grid = _declared(ns, "GRID", int, 10**7)
        exchangeable = _declared(ns, "EXCHANGEABLE", bool)
        if not (1 <= rows <= 16 and 1 <= columns <= 256 and rows * columns >= 2):
            raise ValueError("ROWS must be 1 to 16 and COLUMNS 1 to 256, with at least two numbers in all")
        if grid < 10 or HOST_GRID % grid:
            raise ValueError("GRID must be a power of ten between 10 and 10^9")
        members.update(rows=rows, columns=columns, grid=grid, exchangeable=exchangeable,
                       symmetry="set" if exchangeable else "ordered",
                       symmetry_group="relabeling of the columns" if exchangeable else "none declared")
        base = _Real
        if exchangeable and rows <= 3:
            # Near-copies of training designs are recognised as for point sets in a cube.
            members["rms_points"] = lambda self, obj: (np.asarray(obj["entries_ticks"], dtype=np.int64) * (HOST_GRID // self.grid)).tolist()
    elif kind == "discrete":
        length = _declared(ns, "LENGTH", int)
        alphabet = tuple(_declared(ns, "ALPHABET", (list, tuple)))
        if not 2 <= length <= 1024:
            raise ValueError("LENGTH must be 2 to 1024")
        if not 2 <= len(alphabet) <= 64 or len(set(alphabet)) != len(alphabet) or any(type(v) is not int for v in alphabet):
            raise ValueError("ALPHABET must list 2 to 64 distinct integers")
        members.update(length=length, alphabet=alphabet)
        base = _Discrete
    else:
        raise ValueError('KIND must be "real" or "discrete"')
    key = ns.get("key")
    members["_key"] = (lambda self, design: str(key(design))) if callable(key) else base._default_key
    return type("Task", (base,), members)


def build_checker(problem_ns, checker_ns):
    """The independent checker: the format test of the host, then the checker file's own reward and valid."""
    task_class = build_task(problem_ns)
    reward = checker_ns.get("reward")
    if not callable(reward) or reward is problem_ns.get("reward"):
        raise ValueError("the checker file must define its own reward(design), written independently")
    valid = checker_ns.get("valid") or (lambda design: True)

    def replay(spec, obj):
        task = task_class(spec)
        design = task._design(obj)
        if design is None or not valid(design):
            return {"valid": False}
        score = reward(design)
        if type(score) is not int:
            return {"valid": False}
        return {"valid": True, "score": score, "key": task._key(design)}

    return replay
