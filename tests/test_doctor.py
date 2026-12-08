"""`agenticdd doctor`: is this Python environment ready for a campaign, and where are its commands?"""
import subprocess
import sys

import pytest

pytest.importorskip("agenticdd_heilbronn")  # pip install ./examples/heilbronn


def test_doctor_reports_a_ready_environment_and_the_full_paths_of_its_commands():
    done = subprocess.run([sys.executable, "-m", "agenticdd", "doctor"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert out.splitlines()[0].startswith("AgenticDD ") and "ready" in out.splitlines()[0]
    assert "torch" in out and "heilbronn-square" in out
    assert f"python:           {sys.executable}" in out
    for name in ("agenticdd", "agenticdd-marvin"):
        line = next(line for line in out.splitlines() if line.startswith(name + ":"))
        assert line.split(":", 1)[1].strip().endswith(name) or "-m agenticdd" in line


def test_doctor_names_what_is_missing(monkeypatch, capsys):
    from agenticdd import doctor

    monkeypatch.setattr(doctor, "NEEDED", ("numpy", "a_library_that_is_not_installed"))
    assert doctor.main([]) == 1
    out = capsys.readouterr().out
    assert "NOT READY" in out and "a_library_that_is_not_installed" in out and "pip install agenticdd" in out
