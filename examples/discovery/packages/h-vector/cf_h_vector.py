"""Finite staircases of standard monomials in two variables, over Q."""
import json

import numpy as np


class Task:
    name = "h-vector"
    version = "two-variable-staircase-v1"
    verifier = "two-variable-order-ideal-v1"
    symmetry = "ordered"
    symmetry_group = "interchange of the two variables in a square bounding box"
    equivalence = "hilbert-function"

    def __init__(self, spec):
        required = {"name", "width", "height", "degree", "equivalence"}
        if ((set(spec) != required and set(spec) != required | {"representation"})
                or spec["name"] != self.name or ("representation" in spec and spec["representation"] != "categorical")):
            raise ValueError("invalid staircase specification")
        self.width, self.height, self.degree = (spec[k] for k in ("width", "height", "degree"))
        if any(type(n) is not int for n in (self.width, self.height, self.degree)):
            raise ValueError("expected integer staircase dimensions and degree")
        if not (2 <= self.width == self.height <= 64 and 0 <= self.degree <= self.width + self.height - 2):
            raise ValueError("use a square box of side 2 through 64 and a degree within it")
        if spec["equivalence"] != self.equivalence:
            raise ValueError("unrecognized staircase equivalence")
        self.specification = dict(spec)
        self.shape = (1, self.width)
        if spec.get("representation") == "categorical":
            self.categorical_sizes = (self.height + 1,) * self.width
            self.categorical_codec_version = "bounded-column-heights-v1"
            self.version = "two-variable-staircase-categorical-v1"

    @property
    def qualification_examples(self):
        return {"valid": {"heights": [2] + [0] * (self.width - 1)},
                "equivalent": {"heights": [1, 1] + [0] * (self.width - 2)},
                "invalid": {"heights": [0, 1] + [0] * (self.width - 2)}}

    def validate(self, repair, constraints):
        if repair != {} or constraints != {}:
            raise ValueError("staircase projection and admissibility are fixed")

    def categorical_tokens(self, raw):
        values = np.asarray(raw)
        if (values.shape != self.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all()
                or np.any(values != np.floor(values)) or np.any(values < 0) or np.any(values > self.height)):
            raise ValueError("Expected bounded integer column heights")
        return values[0].astype(int).tolist()

    def categorical_raw(self, tokens):
        tokens = list(tokens)
        if len(tokens) != self.width or any(type(x) is not int or not 0 <= x <= self.height for x in tokens):
            raise ValueError("Expected one integral height per column")
        return [tokens]

    def prior(self, seed):
        if hasattr(self, "categorical_sizes"):
            return np.random.default_rng(seed).integers(self.height + 1, size=self.shape).tolist()
        return np.random.default_rng(seed).uniform(0, self.height, self.shape).tolist()

    random_start = prior

    def nevergrad_space(self, ng, seed):
        """Search the same bounded raw column heights used by the prior and repair."""
        space = ng.p.Array(shape=self.shape, lower=0.0, upper=float(self.height))
        space.value = np.asarray(self.prior(seed))
        return space, lambda value: value.tolist()

    def decode(self, raw):
        values = np.asarray(raw)
        if values.shape != self.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("invalid staircase encoding")
        heights = sorted(np.clip(np.rint(values[0]), 0, self.height).astype(int).tolist(), reverse=True)
        heights[0] = max(1, heights[0])
        return {"heights": heights}

    @property
    def local_moves(self):
        return {"one-box": self._one_box}

    def _one_box(self, parent, raw, seed):
        """Choose the legal single-box change closest to the flow proposal in squared distance."""
        if not self.admissible(parent, {}):
            raise ValueError("a corner move needs a valid staircase parent")
        proposed = np.asarray(raw)
        if proposed.shape != self.shape or proposed.dtype.kind not in "fiu" or not np.isfinite(proposed).all():
            raise ValueError("invalid staircase proposal")
        heights = list(parent["heights"])
        moves, best_gain = [], 0
        for i, height in enumerate(heights):
            lower = heights[i + 1] if i + 1 < self.width else 0
            upper = heights[i - 1] if i else self.height
            if i == 0:
                lower = max(lower, 1)
            for change in (-1, 1):
                gain = change * (float(proposed[0, i]) - height) - 0.5
                if lower <= height + change <= upper and gain > 0 and gain >= best_gain:
                    if gain > best_gain:
                        moves = []
                        best_gain = gain
                    moves.append((i, change))
        if moves:
            i, change = moves[np.random.default_rng(seed).integers(len(moves))]
            heights[i] += change
        return [heights]

    def repair(self, raw, repair, seed):
        self.validate(repair, {})
        return self.decode(raw)

    def encode(self, obj):
        return [list(obj["heights"])]

    def admissible(self, obj, constraints):
        if not isinstance(obj, dict) or set(obj) != {"heights"}:
            return False
        heights = obj["heights"]
        return (isinstance(heights, list) and len(heights) == self.width
                and all(type(h) is int and 0 <= h <= self.height for h in heights)
                and heights[0] > 0 and heights == sorted(heights, reverse=True))

    def constraints(self, tensor, constraints):
        import torch
        x = tensor.flatten()
        return torch.cat((-x, x - self.height, x[1:] - x[:-1], 1 - x[:1])).relu()

    def features(self, obj):
        return self.verify(obj)["witness"]["h_vector"]

    def verify(self, obj):
        if not self.admissible(obj, {}):
            return {"valid": False, "witness": {"reason": "not a nonempty bounded staircase"}}
        counts = [0] * (self.width + self.height - 1)
        for i, height in enumerate(obj["heights"]):
            for j in range(height):
                counts[i+j] += 1
        return {"valid": True, "score": counts[self.degree], "key": json.dumps(counts, separators=(",", ":")),
                "object": obj, "witness": {"h_vector": counts}}


def replay(spec, obj):
    """Check divisibility closure explicitly, then count standard monomials on one diagonal."""
    if not isinstance(obj, dict) or set(obj) != {"heights"}:
        return {"valid": False}
    heights = obj["heights"]
    if not isinstance(heights, list) or len(heights) != spec["width"] or any(
        type(n) is not int or n < 0 or n > spec["height"] for n in heights
    ):
        return {"valid": False}
    monomials = {(i, j) for i in range(spec["width"]) for j in range(heights[i])}
    if (0, 0) not in monomials or any(i and (i-1, j) not in monomials for i, j in monomials):
        return {"valid": False}
    diagonals = [sum((i, degree - i) in monomials for i in range(spec["width"]))
                 for degree in range(spec["width"] + spec["height"] - 1)]
    return {"valid": True, "score": diagonals[spec["degree"]], "key": json.dumps(diagonals, separators=(",", ":"))}
