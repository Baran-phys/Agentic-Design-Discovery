"""Independent protocol-4 black-box checks through the public module executable."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def cli(*args, check=True):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    call = subprocess.run([sys.executable, "-m", "agenticdd", *map(str, args)],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
    if not check:
        return call
    assert call.returncode == 0, (call.stdout, call.stderr)
    return json.loads(call.stdout)


def write_brief(tmp_path, *, order=5):
    path = tmp_path / "brief.json"
    path.write_text(json.dumps({
        "discovery_protocol": 4,
        "design_type": {"name": "sign-determinant", "order": order, "equivalence": "signed-rows"},
        "verifier": {"name": "integer-sign-determinant-v1"},
        "score": {"direction": "maximize", "bounds": [-1, 100000], "invalid": -1},
        "constraints": {"sign_entries": True},
        "target": 48,
        "budget": {"wall_seconds": 180, "cpu_count": 1, "gpu_count": 0}
    }))
    return path


@pytest.mark.parametrize("with_marvin", [False, True])
def test_core_public_yield_read_is_free_before_data_and_before_proposing_a_move(tmp_path, with_marvin):
    """Reading yields and previewing an illegal live step cannot start acquisition."""
    root = tmp_path / "campaign"
    driver = ["--model", "external-qa"] if with_marvin else ["--no-llm"]
    cli("create", root, "--contract", write_brief(tmp_path), "--development", *driver)
    original = cli("discovery", "read-yields", root)
    if with_marvin:
        req = cli("request", root)
        assert "read_yields" in {tool["name"] for tool in req["tools"]}
        packet = tmp_path / "reply.json"
        packet.write_text(json.dumps({
            "request_id": req["request_id"],
            "response": {"content": "", "tool_calls": [
                {"id": "yield", "name": "read_yields", "arguments": {}}
            ]}
        }))
        cli("respond", root, packet)
    revision = cli("discovery", "inspect", root)["revision"]
    rejection = cli("discovery", "preview", root, "search", "--settings", "{}", "--revision", revision, check=False)
    assert rejection.returncode != 0 or "reject" in rejection.stdout.lower()
    assert "usage:" not in rejection.stderr.lower()
    assert cli("discovery", "read-yields", root) == original


def test_core_no_marvin_cannot_supply_a_marvin_and_silently_spend(tmp_path):
    root = tmp_path / "campaign"
    call = cli("create", root, "--contract", write_brief(tmp_path), "--development",
               "--no-llm", "--model", "external-qa", check=False)
    assert call.returncode != 0
    assert not root.exists()


def test_core_measured_time_is_attributed_to_the_stream_that_produced_the_draws(tmp_path):
    root = tmp_path / "campaign"
    cli("create", root, "--contract", write_brief(tmp_path, order=2), "--development",
        "--qualification", "--no-llm")
    completed = cli("discovery", "run", root)
    assert completed["phase"] == "enumerated"
    census, = cli("discovery", "read-yields", root)["streams"]
    # There are two row types up to sign and three multisets of two such rows.
    assert census["draws"] == 3
    assert census["seconds"] == pytest.approx(completed["measured_seconds"]["actions_wall"])
    assert census["top_entries_per_second"] == pytest.approx(census["top_entries"] / census["seconds"])




