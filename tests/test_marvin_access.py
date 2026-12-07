"""Marvin receives the mathematical brief and can inspect only public campaign data."""

import hashlib
import json
import pytest

from agenticdd.core import cli, runtime
from test_core_host import brief


def create(root, **kwargs):
    contract = {**brief(7), "discovery_protocol": 6}
    return runtime.create(root, contract, development=True, **kwargs)


def test_verbatim_brief_reaches_opening_and_ledger(tmp_path, capsys):
    contract = tmp_path / "c.json"
    contract.write_text(json.dumps({**brief(7), "discovery_protocol": 6}))
    md = b"# Determinants\r\n\r\n  Signed rows.\n"
    path = tmp_path / "brief.md"
    path.write_bytes(md)
    root = tmp_path / "run"
    cli.create(
        [
            str(root),
            "--contract",
            str(contract),
            "--brief",
            str(path),
            "--model",
            "Marvin",
            "--development",
        ]
    )
    from agenticdd.llm import host

    turn = host.request_turn(root / "host")
    assert any(
        md.decode() in m["content"] for m in turn["messages"] if m["role"] == "user"
    )
    with runtime._connect(root) as db:
        assert runtime._read(db)["brief_sha256"] == hashlib.sha256(md).hexdigest()


def test_problem_examples_and_source_are_read_only(tmp_path):
    create(tmp_path)
    handlers = cli.handlers(tmp_path)
    obj = json.loads(handlers["read_problem"](section="object")["text"])
    with runtime._connect(tmp_path) as db:
        task = runtime._task(runtime._read(db))
    assert task.verify(obj["valid_example"])["valid"]
    assert not task.verify(obj["invalid_example"])["valid"]
    assert "def verify" in handlers["read_problem"](section="verifier")["text"]
    assert runtime.inspect(tmp_path)["revision"] == 0
    contract = {
        **brief(7),
        "discovery_protocol": 6,
        "verifier": {"name": task.verifier, "black_box": True},
    }
    root = tmp_path / "private"
    runtime.create(root, contract, development=True)
    assert (
        "def verify"
        not in cli.handlers(root)["read_problem"](section="verifier")["text"]
    )


def test_batch_verification_and_features(tmp_path):
    create(tmp_path)
    runtime.advance(tmp_path, "prior", {}, 0)
    handlers = cli.handlers(tmp_path)
    obj = {"matrix": [[1] * 7 for _ in range(7)]}
    result = handlers["evaluate_design"](object=[obj, {}], reason="Compare validity")
    assert [r["valid"] for r in result["results"]] == [True, False]
    with pytest.raises(ValueError):
        handlers["evaluate_design"](object=[obj] * 17, reason="Too many")
    assert handlers["read_buffer"]()["total"] == 0


def test_analysis_audits_success_and_denies_private_io(tmp_path):
    create(tmp_path)
    analyze = cli.handlers(tmp_path)["analyze"]

    def call(code):
        return analyze(code=code, reason="Inspect public design data")

    good = call(
        "import numpy as np\nimport scipy.spatial\nprint(np.load('buffer.npz',allow_pickle=False)['rewards'].size)"
    )
    assert (
        good["ok"]
        and good["output"].strip() == "0"
        and good["label"] == "computed, not certified"
    ), good
    for code in [
        f"print(open({str(tmp_path / runtime.DATABASE)!r}).read(1))",
        "import socket\nsocket.socket().connect(('127.0.0.1', 1))",
        "import agenticdd",
        "open('buffer.json', 'w').write('replaced')",
        f"open({str(tmp_path / 'outside-analysis')!r}, 'w').write('outside')",
    ]:
        reply = call(code)
        assert not reply["ok"], (code, reply)
        if "socket" in code:
            assert (
                "permitted" in reply["output"].lower()
                or "denied" in reply["output"].lower()
            ), reply
    with runtime._connect(tmp_path) as db:
        events = [
            json.loads(r[0])
            for r in db.execute("SELECT packet FROM events WHERE action='analyze'")
        ]
        assert len(events) == 6 and all(
            "code" in e["result"] and "output" in e["result"] for e in events
        )
        assert (
            db.execute(
                "SELECT SUM(wall) FROM charges WHERE stage='analyze'"
            ).fetchone()[0]
            > 0
        )


def test_large_verification_batch_keeps_every_paid_score(tmp_path, monkeypatch):
    from agenticdd.marvin import designs, prompt

    def verify(root, obj, reason, source):
        i = obj["i"]
        return dict(valid=True, rewards={"score": i}, cost_seconds=1, rank=1,
                    class_key="x" * 1000, nearest=[{"distance": 0.1}] * 100)

    monkeypatch.setattr(designs, "_design", verify)
    batch = [dict(i=i) for i in range(16)]
    reply = prompt.bounded(designs.evaluate_design(tmp_path, batch, "compare scores"))
    assert [r["rewards"]["score"] for r in reply["results"]] == list(range(16))
    assert reply["cost_seconds"] == 16


def test_interrupted_batch_returns_the_finished_verifications(tmp_path, monkeypatch):
    from agenticdd.marvin import designs

    def verify(root, obj, reason, source):
        if not obj:
            raise ValueError("other bucket exhausted")
        return dict(valid=True, rewards={"score": 5}, cost_seconds=1)

    monkeypatch.setattr(designs, "_design", verify)
    reply = designs.evaluate_design(tmp_path, [{"x": 1}, {}, {"x": 2}], "compare")
    assert [r["rewards"]["score"] for r in reply["results"]] == [5]
    assert reply["complete"] is False and reply["next_index"] == 1
    assert "exhausted" in reply["reason"]


def test_analysis_export_keeps_features_and_excludes_sealed_targets(tmp_path):
    import numpy as np
    from agenticdd.marvin.analysis_tool import export_buffer
    from agenticdd.core import ledger

    root = tmp_path / "campaign"
    create(root)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        for i, (name, reward, sealed) in enumerate(
            [("public", 0, False), ("secret", 1, True), ("witness", 48, False)]
        ):
            obj = {
                "matrix": [[1 if j != i else -1 for j in range(7)] for _ in range(7)]
            }
            row = dict(
                task.verify(obj),
                key=name,
                object=obj,
                score=reward,
                sealed=sealed,
                stage="acquire",
                recipe="OnePlusOne",
                origin={"root": f"train:{i}"},
            )
            ledger.append(db, row)
        output = tmp_path / "export"
        output.mkdir()
        export_buffer(output, db, state)
        exported = json.loads((output / "buffer.json").read_bytes())
        assert [x["class_key"] for x in exported] == ["public"]
        assert exported[0]["run_id"] == "train:0"
        assert exported[0]["features"] == task.features(exported[0]["object"])
        with np.load(output / "buffer.npz", allow_pickle=False) as arrays:
            assert arrays["class_key"].tolist() == ["public"]
            assert np.array_equal(arrays["encoded"][0], exported[0]["encoded"])
        db.commit()
    assert (
        cli.handlers(root)["read_buffer"]()["rows"][0]["features"]
        == exported[0]["features"]
    )


def test_restarted_no_llm_driver_reports_unchanged_screen_before_spending(
    tmp_path, monkeypatch
):
    from agenticdd.marvin.tools import record

    create(tmp_path, driver="deterministic")
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["phase"] = "screen"
        result = dict(complete=True, plausible=False, resolution_pass=True)
        state["results"]["screen"] = result
        record(db, state, "screen", result)
        record(db, state, "evaluate_design", {"valid": True})
    monkeypatch.setattr(
        cli.deadline, "advance", lambda *args: pytest.fail("duplicate numerical call")
    )
    result = cli.session(tmp_path, "run")
    assert (
        result["phase"] == "budget_review"
        and result["stop_reason"] == "unchanged_screen"
    )


def test_restarted_driver_can_screen_a_changed_recipe(tmp_path, monkeypatch):
    from agenticdd.core import flow
    from agenticdd.marvin.tools import record

    create(tmp_path, driver="deterministic")
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["phase"] = "screen"
        previous = flow.defaults("screen", state, runtime._task(state))
        failed = dict(complete=True, plausible=False, resolution_pass=True)
        state["results"]["screen"] = failed
        record(db, state, "screen", failed, settings=previous)
        state["launch_recipe"] = dict(
            radius=0.2,
            steps=96,
            sampler="categorical",
            constraints={},
            local_move="none",
        )
        record(db, state, "recipe", {"complete": True})

    attempts = []

    def advance(root, action, settings, revision):
        attempts.append(action)
        return runtime.inspect(root)

    monkeypatch.setattr(cli.deadline, "advance", advance)
    cli.session(tmp_path, "run")
    assert attempts == ["screen"]


@pytest.mark.parametrize(
    "measured,finishing,allowed",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_macos_analysis_checks_process_exit_when_resident_info_vanishes(
    tmp_path, monkeypatch, measured, finishing, allowed
):
    """macOS can lose proc_taskinfo just before waitpid exposes a normal exit."""
    import time
    from agenticdd.marvin import analysis_tool

    class Worker:
        pid = 123456
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if self.returncode is None and (not finishing or timeout is None):
                raise analysis_tool.subprocess.TimeoutExpired("analysis", timeout)
            self.returncode = 0 if self.returncode is None else self.returncode
            return self.returncode

    worker = Worker()
    killed = []
    resident = iter([1024, None] if measured else [None])

    def kill_group(pid, sig):
        assert pid == worker.pid
        killed.append(sig)
        worker.returncode = -sig

    (tmp_path / "input").mkdir()
    monkeypatch.setattr(analysis_tool.sys, "platform", "darwin")
    monkeypatch.setattr(analysis_tool.shutil, "which", lambda *_: None)
    monkeypatch.setattr(analysis_tool.subprocess, "Popen", lambda *a, **k: worker)
    monkeypatch.setattr(analysis_tool, "mac_resident", lambda _: next(resident))
    monkeypatch.setattr(analysis_tool.os, "killpg", kill_group)
    result = analysis_tool.execute(tmp_path, "print(1)", time.monotonic() + 10)
    assert result["ok"] is allowed
    assert bool(killed) is (not allowed)
    if not allowed:
        assert "memory monitoring unavailable" in result["output"]
