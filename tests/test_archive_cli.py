"""Operator archive commands never need a model or a running campaign."""
import json
import subprocess
import sys
import pytest
from test_campaign_archive import finished


def call(*args, expected=0):
    p = subprocess.run([sys.executable, "-m", "agenticdd", "archive", *args],
                       text=True, capture_output=True)
    assert p.returncode == expected, (p.stdout, p.stderr)
    assert "Traceback" not in p.stderr
    if not expected:
        return json.loads(p.stdout)
    assert p.stderr and not p.stdout


@pytest.mark.parametrize("compact", [False, True])
def test_archive_cli(tmp_path, compact):
    root, out = tmp_path / "campaign", tmp_path / "out"
    path = finished(root, compact)
    data = path.read_bytes()
    packed = call("pack", root, "--out", out)
    assert packed["codec"] == "lzma"
    assert call("verify", out, "--campaign", root)["sha256"] == packed["sha256"]
    call("restore", out, "--campaign", root, expected=2)
    call("release", out, "--campaign", root, expected=2)
    assert path.read_bytes() == data
    path.rename(tmp_path / "kept")
    assert call("restore", out, "--campaign", root)["bytes"] == len(data)
    assert path.read_bytes() == data


def test_bad_codec_cannot_create_output(tmp_path):
    call("pack", tmp_path, "--out", tmp_path / "out", "--codec", "other", expected=2)
    assert not (tmp_path / "out").exists()
