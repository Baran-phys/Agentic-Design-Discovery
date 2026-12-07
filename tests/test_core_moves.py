"""A move trial must use matched flow draws and stop at the public capture boundary."""

import pytest
import torch

from agenticdd.core import field
from test_core_flow import BinarySites, setup as state


class Bits(BinarySites):
    name = "bits"

    def decode(self, raw):
        return raw[0]


def case(tmp_path):
    s = state(tmp_path)
    task = Bits()
    s["phase"] = "live"
    s["results"].update(
        capture={"passed": True},
        screen={"sampler": {"sampler": "categorical", "steps": 2, "constraints": {}}},
    )
    cfg = {
        "model": "ordered",
        "width": 16,
        "depth": 2,
        "heads": 2,
        "batch_size": 8,
        "lr": 0.001,
        "updates": 4,
    }
    arch = field.architecture(task, cfg)
    model = field.make_field(arch, torch.device("cpu"), 1)
    opt = field.Policy._optimizer(model, cfg["lr"], "supervised")
    ckpt = field.store(tmp_path, field.pack(arch, model, model, opt))
    s["results"]["fit"] = {"checkpoint": ckpt, "revision": 1, "settings": cfg}
    return s, task


def worker():
    from agenticdd.core import moves

    return moves


def args():
    return {
        "hypothesis": "Forcing the first bit to one increases the population score.",
        "program": {"edits": [{"path": [0], "value": 1}]},
        "pairs": 4,
        "seconds_per_arm": 5.0,
    }


def test_runtime_refuses_precapture_or_unbounded_move_program(tmp_path):
    m = worker()
    s, t = case(tmp_path)
    s["results"]["capture"] = {"passed": False}
    with pytest.raises(ValueError, match="capture"):
        m.execute(
            "move_trial",
            s,
            t,
            args(),
            lambda *a, **k: pytest.fail("untimely draw"),
            lambda: 5,
        )
    s["results"]["capture"] = {"passed": True}
    with pytest.raises(ValueError, match="operator|expression"):
        m.validate(
            "move_trial",
            s,
            t,
            dict(
                args(),
                program={"edits": [{"path": [0], "value": ["eval", "anything"]}]},
            ),
        )


def test_actual_checkpoint_paired_move_uses_same_draw_and_standalone_time_caps(
    tmp_path,
):
    m = worker()
    s, t = case(tmp_path)
    calls = []

    def observe(raw, seed, **kw):
        calls.append((raw, seed, kw["origin"]))
        return {"key": str(raw), "score": sum(raw[0]), "valid": True}

    res = m.execute("move_trial", s, t, args(), observe, lambda: 20)
    assert res["complete"] and res["completed_pairs"] == 4 and len(calls) == 8
    assert (
        res["arms"]["proposal"]["cap_seconds"]
        == res["arms"]["current"]["cap_seconds"]
        == 5.0
    )
    assert res["shared_sampling_seconds"] > 0 and res["comparison_seconds"] <= 5.0
    for i in range(4):
        a, b = [row for row in calls if row[2]["pair"] == i]
        if a[2]["arm"] == "proposal":
            a, b = b, a
        assert a[2]["parent_key"] == b[2]["parent_key"] and a[1] == b[1]
        assert a[2]["raw_flow_proposal"] == b[2]["raw_flow_proposal"] == a[0]
        assert b[0][0][0] == 1 and b[0][0][1:] == a[0][0][1:]


def test_unencodable_move_reports_a_failed_proposal_and_keeps_raw(tmp_path):
    m = worker()
    s, t = case(tmp_path)
    calls = []

    def observe(raw, seed, **kw):
        origin = kw["origin"]
        calls.append(origin)
        failed = bool(origin.get("move_failure"))
        return {
            "valid": not failed,
            "key": None if failed else str(raw),
            "score": -1 if failed else 1,
        }

    cfg = dict(args(), pairs=1, program={"edits": [{"path": [5000], "value": 1}]})
    r = m.execute("move_trial", s, t, cfg, observe, lambda: 20)
    errors = [x for x in calls if "move_failure" in x]
    assert len(errors) == 1 and errors[0]["raw_flow_proposal"]
    assert (
        r["arms"]["proposal"]["invalid"] == 1 and r["arms"]["current"]["invalid"] == 0
    )
