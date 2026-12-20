"""Lineage rule for FlowTTD parents: rank prior, best-child value, ancestor counts, capped archive."""

import math

import numpy as np

from agenticdd.contract import score_value

RULE = "lineage-puct-v1"
ARCHIVE_CAP = 1000
CHILDREN_KEPT = 2


def validate(value):
    if not isinstance(value, str) or value != RULE:
        raise ValueError(f'parent_selection must be "{RULE}" when supplied')


def _order(rows):
    return sorted(rows, key=lambda k: (-score_value(rows[k]["score"]), k))


def _entry(row, parent, seed):
    return dict(
        object=row["object"],
        score=row["score"],
        visits=0,
        best_child=None,
        parent=parent,
        seed=seed,
        **({"_occurrence": row["_occurrence"]} if not seed and "_occurrence" in row else {}),
    )


def seed_archive(rows):
    """The launch population. Seeds are never removed."""
    return {r["key"]: _entry(r, None, True) for r in rows if r["valid"]}


class LineageSelector:
    """One iteration's choices. `memory` outlives the iteration: `expansions` counts the
    groups drawn so far and `admitted` records that outside designs have entered."""

    def __init__(self, archive, memory):
        self.archive, self.memory = archive, memory
        self.keys = _order(archive)
        n = len(self.keys)
        if not n:
            raise ValueError("No frozen eligible parent")
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.low = score_value(archive[self.keys[-1]]["score"])
        self.scale = score_value(archive[self.keys[0]]["score"]) - self.low or 1
        self.q = np.array([self._value(k) for k in self.keys])
        self.visits = np.array([archive[k]["visits"] for k in self.keys], dtype=float)
        self.prior = np.arange(n, 0, -1, dtype=float) / (n * (n + 1) / 2)
        self.blocked = np.zeros(n, dtype=bool)
        self.children = {}
        for k in self.keys:
            parent = archive[k]["parent"]
            if parent is not None:
                self.children.setdefault(parent, []).append(k)
        self.touched = []

    def _value(self, key):
        row = self.archive[key]
        q = row["score"] if row["best_child"] is None else row["best_child"]
        return float((score_value(q) - self.low) / self.scale)

    def _ancestors(self, key):
        found = []
        parent = self.archive[key]["parent"]
        while parent is not None:
            found.append(parent)
            parent = self.archive[parent]["parent"]
        return found

    def _descendants(self, key):
        found, stack = [], [key]
        while stack:
            for child in self.children.get(stack.pop(), ()):
                found.append(child)
                stack.append(child)
        return found

    def _values(self):
        # The caller adds the chosen parent's own visit and its best child after `choose`.
        for key in self.touched:
            i = self.index[key]
            self.visits[i] = self.archive[key]["visits"]
            self.q[i] = self._value(key)
        self.touched = []
        bonus = math.sqrt(1 + self.memory["expansions"])
        return self.q + self.prior * bonus / (1 + self.visits)

    def priorities(self):
        return dict(zip(self.keys, self._values().tolist()))

    def choose(self):
        values = self._values()
        if self.blocked.all():
            self.blocked[:] = False
        values[self.blocked] = -np.inf
        key = self.keys[int(np.argmax(values))]
        ancestors = self._ancestors(key)
        for name in ancestors:
            self.archive[name]["visits"] += 1
        self.memory["expansions"] += 1
        for name in (key, *ancestors, *self._descendants(key)):
            self.blocked[self.index[name]] = True
        self.touched = [key, *ancestors]
        return key


def _cap(archive, cap):
    gone = {
        k: archive[k]["parent"] for k in _order(archive)[cap:] if not archive[k]["seed"]
    }
    _remove(archive, gone)


def _remove(archive, gone):
    """Drop `gone` (key -> its parent) and attach orphans to their nearest remaining ancestor."""
    for key in gone:
        archive.pop(key, None)
    if not gone:
        return
    for entry in archive.values():
        parent = entry["parent"]
        while parent in gone:
            parent = gone[parent]
        entry["parent"] = parent if parent in archive else None


def insert(archive, groups, cap=ARCHIVE_CAP, kept=CHILDREN_KEPT):
    """Each group adds its best new children; then the archive is capped."""
    for parent, rows in groups:
        new = {r["key"]: r for r in rows if r["key"] not in archive}
        for key in _order(new)[:kept]:
            archive[key] = _entry(new[key], parent, False)
    _cap(archive, cap)


def admit(archive, rows, cap=ARCHIVE_CAP):
    """Public designs from outside FlowTTD enter without a parent, under the cap."""
    new = {r["key"]: r for r in rows if r["key"] not in archive}
    for key in _order(new)[:cap]:
        archive[key] = _entry(new[key], None, False)
    _cap(archive, cap)


def dump(archive, memory):
    return dict(
        rule=RULE,
        expansions=memory["expansions"],
        admitted=bool(memory.get("admitted")),
        representatives={k: e["_occurrence"] for k, e in archive.items() if "_occurrence" in e},
        nodes={
            k: [e["visits"], e["best_child"], e["parent"], e["seed"]]
            for k, e in archive.items()
            if not e["seed"] or e["visits"] or e["best_child"] is not None
        },
    )


def restore(archive, memory, saved, rows_by_key, *, representatives=None):
    """Put a stored state back onto a fresh seed archive. Returns whether it was used."""
    if not saved or saved.get("rule") != RULE:
        return False
    gone = {}
    for key, (visits, best_child, parent, seed) in saved["nodes"].items():
        if seed:
            if key in archive:
                archive[key].update(visits=visits, best_child=best_child)
            else:
                gone[key] = None
            continue
        if key in saved.get("representatives", {}):
            row = (representatives or {}).get(key)
            if row and (row["key"] != key or row.get("_occurrence") != saved["representatives"][key]):
                row = None
        else:
            # Historical states only retained the class.
            row = rows_by_key.get(key)
        if key in archive or row is None or not row["valid"]:
            if key not in archive:
                gone[key] = parent
            continue
        archive[key] = dict(
            _entry(row, parent, False), visits=visits, best_child=best_child
        )
    _remove(archive, gone)
    if not gone:
        for entry in archive.values():
            if entry["parent"] not in archive:
                entry["parent"] = None
    memory.update(expansions=saved["expansions"], admitted=bool(saved.get("admitted")))
    return True
