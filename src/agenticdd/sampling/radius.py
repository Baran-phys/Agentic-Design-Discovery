"""Exploratory radius selection before any post-fit sampling check."""

import json
import math
import time

from agenticdd.contract import digest, encoded, score_value, seed_for
from agenticdd.sampling import capture


VERSION = "parent-tie-or-beat-v1"
GRID = (0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65)
REPLICATES = 4


class Store:
    """Keep calibration cursors and independently committed slots in the campaign ledger."""

    def __init__(self, db):
        self.db = db
        db.execute(
            "CREATE TABLE IF NOT EXISTS radius_evidence("
            "scope TEXT NOT NULL, idx INTEGER NOT NULL, packet BLOB NOT NULL, "
            "checksum TEXT NOT NULL, PRIMARY KEY(scope, idx))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS radius_slots("
            "launch TEXT NOT NULL, group_no INTEGER NOT NULL, sibling INTEGER NOT NULL, "
            "occurrence INTEGER NOT NULL UNIQUE, checksum TEXT NOT NULL, "
            "PRIMARY KEY(launch,group_no,sibling))"
        )

    @staticmethod
    def seal_draw(db, oid, row):
        origin = row["origin"]
        db.execute(
            "INSERT INTO radius_slots VALUES(?,?,?,?,?)",
            (
                origin["radius_launch"],
                origin["group"],
                origin["sibling"],
                oid,
                digest(row),
            ),
        )

    def read(self, scope):
        rows = []
        for idx, packet, checksum in self.db.execute(
            "SELECT idx,packet,checksum FROM radius_evidence WHERE scope=? ORDER BY idx",
            (scope,),
        ):
            row = json.loads(packet)
            if idx != len(rows) or digest(row) != checksum:
                raise ValueError("Invalid persisted radius evidence")
            rows.append(row)
        return rows

    def append(self, scope, idx, row):
        self.db.execute(
            "INSERT INTO radius_evidence VALUES(?,?,?,?)",
            (scope, idx, encoded(row), digest(row)),
        )
        self.db.commit()

    def recorded_draws(self, launch_id, groups, children):
        result = {}
        for i, (group_no, slot, checksum, packet) in enumerate(
            self.db.execute(
                "SELECT s.group_no,s.sibling,s.checksum,o.row_json FROM radius_slots s "
                "LEFT JOIN occurrences o ON s.occurrence=o.id WHERE s.launch=? "
                "ORDER BY s.group_no,s.sibling",
                (launch_id,),
            )
        ):
            if packet is None:
                raise ValueError("Missing persisted radius occurrence")
            row = json.loads(packet)
            g, sibling = divmod(i, children)
            if (
                digest(row) != checksum
                or row["origin"].get("radius_launch") != launch_id
            ):
                raise ValueError(
                    "Invalid persisted radius occurrence checksum or launch"
                )
            if (
                g >= groups
                or (group_no, slot) != (g, sibling)
                or (row["origin"]["group"], row["origin"]["sibling"]) != (g, sibling)
            ):
                raise ValueError("Invalid persisted radius draw order")
            result.setdefault(g, []).append(row)
        return result


def validate(grid, replicates):
    if (
        not isinstance(grid, list)
        or len(grid) < 2
        or any(
            type(r) not in (int, float) or not math.isfinite(r) or not 0 < r <= 1
            for r in grid
        )
        or any(a >= b for a, b in zip(grid, grid[1:]))
    ):
        raise ValueError(
            "radius_grid must have at least two strictly increasing radii in (0, 1]"
        )
    if type(replicates) is not int or replicates < 2:
        raise ValueError(
            "radius_replicates must be at least 2 independent launch resets"
        )


def quote(settings, fit, pilot):
    checkpoints = len(fit["selection_candidates"])
    launches = (
        checkpoints * len(settings["radius_grid"]) * settings["radius_replicates"]
    )
    slots = launches * settings["groups"] * settings["children"]
    measured = [
        pilot.get(k) for k in ("median_sample_seconds", "median_verify_seconds")
    ]
    return dict(
        policy=VERSION,
        checkpoints=checkpoints,
        planned_launches=launches,
        planned_child_slots=slots,
        pilot_kernel_projection_seconds=slots * sum(measured)
        if all(v is not None for v in measured)
        else None,
        timing_basis="Pilot sampling and verification only; parent selection, ledger and checkpoint overhead are additional.",
    )


def _counts(launch, groups, children):
    if len(launch) != groups or any(
        len(group["learned"]) != children for group in launch
    ):
        raise ValueError("Radius selection requires full groups from a complete launch")
    counts = dict(
        slots=groups * children,
        valid_public=0,
        copies=0,
        wins=0,
        ties=0,
        distinct_ties=0,
        distinct_wins=0,
    )
    for group in launch:
        parent = group["parent"]
        score = score_value(parent["score"])
        for row in group["learned"]:
            if not capture.public(row):
                continue
            counts["valid_public"] += 1
            same = row["key"] == parent["key"]
            counts["copies"] += int(same)
            child = score_value(row["score"])
            if child == score:
                counts["ties"] += 1
                counts["distinct_ties"] += int(not same)
            elif child > score:
                counts["wins"] += 1
                counts["distinct_wins"] += int(not same)
    return counts


def sweep(
    *, store, identity, grid, checkpoints, replicates, groups, children, seed, draw
):
    """Run equal-cost complete-launch comparisons, with a durable cursor after each reset."""
    validate(grid, replicates)
    scope = digest(
        [VERSION, identity, grid, checkpoints, replicates, groups, children, seed]
    )
    records = store.read(scope)
    planned = len(grid) * len(checkpoints) * replicates
    plan = ((r, key, i) for r in grid for key in checkpoints for i in range(replicates))
    for rec in records:
        if (rec["radius"], rec["checkpoint"], rec["replicate"]) != next(plan, None):
            raise ValueError(
                "Persisted radius sweep is not a prefix of its declared grid"
            )
    for noise, key, i in plan:
        launch_seed = seed_for({"seed": seed}, "paired-radius-launch", i)
        start = time.monotonic()
        try:
            batch = draw(key, noise, launch_seed, i, digest([scope, key, noise, i]))
        except TimeoutError:
            break
        row = dict(
            checkpoint=key,
            radius=noise,
            replicate=i,
            seed=launch_seed,
            seconds=time.monotonic() - start,
            **_counts(batch, groups, children),
        )
        store.append(scope, len(records), row)
        records.append(row)

    cells = []
    for noise in grid:
        for key in checkpoints:
            launches = [
                r for r in records if r["checkpoint"] == key and r["radius"] == noise
            ]
            if not launches:
                continue
            fields = (
                "slots",
                "valid_public",
                "copies",
                "ties",
                "wins",
                "distinct_ties",
                "distinct_wins",
                "seconds",
            )
            totals = {k: sum(row[k] for row in launches) for k in fields}
            slots = totals["slots"]
            cells.append(
                dict(
                    checkpoint=key,
                    radius=noise,
                    completed_launches=len(launches),
                    **totals,
                    tie_or_beat_rate=(totals["ties"] + totals["wins"]) / slots,
                    distinct_tie_or_beat_rate=(
                        totals["distinct_ties"] + totals["distinct_wins"]
                    )
                    / slots,
                )
            )
    receipt = dict(
        policy=VERSION,
        scope=scope,
        grid=grid,
        replicates=replicates,
        cells=cells,
        complete=len(records) == planned,
        seconds_basis="Elapsed time on the completing attempt of each launch. Campaign charges include interrupted attempts.",
    )
    if receipt["complete"]:
        for name, rate in [
            ("winners", "tie_or_beat_rate"),
            ("distinct_winners", "distinct_tie_or_beat_rate"),
        ]:
            receipt[name] = {
                key: min(
                    (c for c in cells if c["checkpoint"] == key),
                    key=lambda c: (-c[rate], c["radius"]),
                )["radius"]
                for key in checkpoints
            }
    return receipt
