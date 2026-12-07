"""Read-only, page-local comparisons of a raw action with its own recorded repair."""

import json
import math
from contextlib import closing
from fractions import Fraction

from agenticdd import cycle
from agenticdd.contract import READABLE_ARMS, score_value
from agenticdd.problems import get_task


def _mean(values):
    if not values:
        return None
    average = sum(values, Fraction(0)) / len(values)
    try:
        return float(average)
    except OverflowError:
        return str(average)


def diagnose(root, arm="nft", offset=0, limit=128):
    if (
        arm not in READABLE_ARMS
        or type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 1024
    ):
        raise ValueError("Invalid diagnosis page")
    with closing(cycle._db(root)) as db:
        db.execute("BEGIN")
        state = cycle._load(db)
        total = db.execute("SELECT COUNT(*) FROM actions WHERE arm=?", (arm,)).fetchone()[0]
        rows = [
            json.loads(body)
            for (body,) in db.execute(
                "SELECT body FROM actions WHERE arm=? ORDER BY id LIMIT ? OFFSET ?", (arm, limit, offset)
            )
        ]

    contract = state["contract"]
    bar = score_value(contract["quality_bar"])
    task = get_task(contract["task"])
    if task.version != state["task_version"]:
        raise ValueError("Task version differs from the recorded campaign")
    raw_score = getattr(task, "raw_score", None)
    transitions = dict(both_hit=0, raw_only=0, repaired_only=0, neither_hit=0)
    raw_values, repaired_values, repair_gains, parent_gains = [], [], [], []
    raw_hits = repaired_hits = known_parents = 0
    novel = set()
    for row in rows:
        repaired = score_value(row.get("verified_score", row["reward"])) if row["valid"] else None
        repaired_hit = repaired is not None and repaired >= bar
        repaired_hits += int(repaired_hit)
        if repaired is not None:
            repaired_values.append(repaired)
        if repaired_hit and row["novel_to_source"] and row["key"] != row["parent_key"] and row.get("admissible", True):
            novel.add(row["key"])
        if row.get("parent_at_draw") is True:
            parent = score_value(row["parent_score"])
            known_parents += 1
            if repaired is not None:
                parent_gains.append(repaired - parent)
        value = raw_score(row["raw"]) if callable(raw_score) else None
        if value is None:
            continue
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Nonfinite raw score")
            value = Fraction(value)
        else:
            value = score_value(value)
        raw_values.append(value)
        raw_hit = value >= bar
        raw_hits += int(raw_hit)
        if repaired is not None:
            repair_gains.append(repaired - value)
        transition = (
            ("both_hit" if repaired_hit else "raw_only")
            if raw_hit
            else ("repaired_only" if repaired_hit else "neither_hit")
        )
        transitions[transition] += 1

    return {
        "arm": arm,
        "offset": offset,
        "limit": limit,
        "total": total,
        "observations": len(rows),
        "revision": state["revision"],
        "contract_hash": state["contract_hash"],
        "quality_bar": contract["quality_bar"],
        "raw": {
            "semantics": getattr(task, "raw_score_description", "No raw-score description supplied"),
            "supported": callable(raw_score),
            "scored": len(raw_values),
            "unscored": len(rows) - len(raw_values),
            "quality_hits": raw_hits if raw_values else None,
            "mean": _mean(raw_values),
        },
        "repaired": {
            "valid": len(repaired_values),
            "invalid": len(rows) - len(repaired_values),
            "quality_hits": repaired_hits,
            "mean_valid": _mean(repaired_values),
        },
        "transitions": transitions if raw_values else None,
        "valid_score_pairs": len(repair_gains),
        "mean_repaired_minus_raw": _mean(repair_gains),
        "recorded_parents_at_draw": known_parents,
        "valid_parent_pairs": len(parent_gains),
        "mean_repaired_minus_parent": _mean(parent_gains),
        "distinct_qualifying_novel_keys_different_from_parent": len(novel),
    }
