"""Installable sign determinant package; the independent checker uses rational elimination."""
from fractions import Fraction
from itertools import permutations

from agenticdd.problems import SignDeterminant


class Task(SignDeterminant):
    def decode(self, raw):
        return self.repair(raw, {"steps": 0}, 0)

    @property
    def symmetry_group(self):
        return self.equivalence

    @property
    def qualification_examples(self):
        rows = [[-1 if i == j else 1 for j in range(self.order)] for i in range(self.order)]
        other = [row[:] for row in rows]
        if self.equivalence != "labelled":
            other[0] = [-x for x in other[0]]
        return {"valid": {"matrix": rows}, "invalid": {"matrix": [[0]]}, "equivalent": {"matrix": other}}


def _orbit_key(rows, equivalence):
    # Binary row words have the same ordering as sign words with -1 preceding +1.
    n = len(rows)
    mask = (1 << n) - 1
    order = tuple(range(n))
    if equivalence not in ("labelled", "signed-rows", "signed-rows-columns", "signed-rows-columns-transpose"):
        raise ValueError("unrecognized sign matrix equivalence")
    by_column = equivalence.startswith("signed-rows-columns")
    variants = [rows, list(zip(*rows))] if equivalence.endswith("-transpose") else [rows]
    best = None
    for matrix in variants:
        for columns in permutations(order) if by_column else [order]:
            words = tuple(sum((matrix[i][j] == 1) << (n - 1 - k) for k, j in enumerate(columns)) for i in order)
            # All column sign choices modulo a simultaneous flip of every row.
            for flips in range(1 << (n - 1)) if by_column else [0]:
                if equivalence == "labelled":
                    form = words
                else:
                    form = tuple(sorted(min(w ^ flips, mask ^ w ^ flips) for w in words))
                if best is None or form < best:
                    best = form
    return ";".join(",".join("1" if word & (1 << j) else "-1" for j in reversed(order)) for word in best)


def replay(spec, obj):
    n = spec["order"]
    if not isinstance(obj, dict) or set(obj) != {"matrix"}:
        return {"valid": False}
    rows = obj["matrix"]
    if not isinstance(rows, list) or len(rows) != n or any(
        not isinstance(row, list) or len(row) != n or any(type(x) is not int or abs(x) != 1 for x in row)
        for row in rows
    ):
        return {"valid": False}
    matrix = [[Fraction(x) for x in row] for row in rows]
    determinant = 1
    for col in range(n):
        pivot = next((row for row in range(col, n) if matrix[row][col]), None)
        if pivot is None:
            determinant = 0
            break
        if pivot != col:
            determinant *= -1
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        determinant *= matrix[col][col]
        for row in range(col + 1, n):
            factor = matrix[row][col] / matrix[col][col]
            for j in range(col + 1, n):
                matrix[row][j] -= factor * matrix[col][j]
    return {"valid": True, "score": abs(int(determinant)), "key": _orbit_key(rows, spec["equivalence"])}
