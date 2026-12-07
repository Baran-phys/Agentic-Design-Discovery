"""Both v2 capture arms replay the stream reserved before any draws were observed."""
import json
import sqlite3

import pytest

from agenticdd import cycle
from test_discovery_b_integration import create_case
from test_discovery_cycle import CAPTURE, FIT, IntegerPolicy, step


class TwoRecords(IntegerPolicy):
    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
        return 40 if zero else 30


@pytest.fixture
def case(tmp_path):
    _, advance, task = create_case(
        tmp_path, "best_score", 100, policy=TwoRecords(), baseline_trials=2, cheap_trials=1,
        discovery_protocol=2, capture_trials=64, source_tolerance=.2,
    )
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        step(tmp_path, advance, action, settings)
    return tmp_path, task


@pytest.mark.parametrize("arm", ["nft", "zero_field"])
def test_witness_replays_both_draw_and_repair_seeds_from_capture_reservation(case, arm):
    root, task = case
    index = next(i for i, cert in enumerate(cycle.state(root)["certificates"])
                 if cert["stage"] == "capture" and cert["arm"] == arm)
    result = cycle.replay_certificate(root, index, task=task)
    assert result["verified"] and result["score"] == (41 if arm == "zero_field" else 31)


@pytest.mark.parametrize("tamper", ["reservation_entropy", "panel_entropy", "reservation_revision",
                                    "draw_seed", "repair_seed", "omit_entropy", "invalid_panel_index"])
def test_replay_rejects_mismatched_capture_stream(case, tamper):
    root, task = case
    with sqlite3.connect(root / "discovery.sqlite3") as db:
        state = json.loads(db.execute("SELECT body FROM campaign WHERE id=1").fetchone()[0])
        index, cert = next((i, cert) for i, cert in enumerate(state["certificates"])
                           if cert["stage"] == "capture" and cert["arm"] == "zero_field")
        event = next(e for e in state["history"] if e["action"] == "capture")
        panel = state["capture"][cert["panel"]]
        row = panel["zero_rows"][cert["offset"]]
        if tamper == "reservation_entropy":
            event["capture_entropy"] = "ee" * 32
        elif tamper == "panel_entropy":
            panel["capture_entropy"] = "dd" * 32
        elif tamper == "reservation_revision":
            event["revision"] += 1
        elif tamper == "omit_entropy":
            del event["capture_entropy"]
            del panel["capture_entropy"]
        elif tamper == "invalid_panel_index":
            cert["panel"] = -1
        else:
            row["seed" if tamper == "draw_seed" else "repair_seed"] += 1
        db.execute("UPDATE campaign SET body=? WHERE id=1", (json.dumps(state),))
    with pytest.raises(ValueError):
        cycle.replay_certificate(root, index, task=task)
