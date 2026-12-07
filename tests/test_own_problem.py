"""Problems of the user's own: template, check, freeze, contract and the channel's freeze check."""
import json
import subprocess
import sys

import pytest

from agenticdd import contract_new, problem_tools


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICDD_HOME", str(tmp_path / "home"))
    made = []
    yield made
    for name in made:  # the check installs the problem into this environment
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "agenticdd-own-" + name], capture_output=True)
        for module in list(sys.modules):
            if module.startswith(problem_tools._module(name)):
                del sys.modules[module]


def known_example(name, kind):
    folder = problem_tools._folder(name)
    if kind == "real":  # ten points with smallest distance exactly 10^6 ticks
        design = {"entries_ticks": [[i * 10**6, 0] for i in range(10)]}
        reward = 10**12
    else:  # a Barker-like check by hand: the all-ones sequence has autocorrelations 15, 14, ..., 1
        design = {"values": [1] * 16}
        reward = 16**3 - sum(k * k for k in range(1, 16))
    (folder / "examples.json").write_text(json.dumps([{"design": design, "reward": reward, "source": "by hand"}]))


@pytest.mark.parametrize("kind", ["real", "discrete"])
def test_the_template_is_a_working_problem_and_wrong_edits_are_found(home, kind):
    name = "t-" + kind
    home.append(name)
    folder = problem_tools.new(name, kind)
    with pytest.raises(ValueError, match="exists"):
        problem_tools.new(name, kind)
    ok, text = problem_tools.check(name, with_campaign=False)
    assert ok and "no design with a known value" in text
    known_example(name, kind)
    ok, text = problem_tools.check(name, with_campaign=False)
    assert ok and '"known_examples": 1' in text
    with pytest.raises(ValueError, match="complete check"):
        problem_tools.freeze(name)  # the miniature campaign has not run

    checker = folder / (problem_tools._module(name) + "_checker.py")
    good = checker.read_text()
    checker.write_text(good.replace("def valid(design):", "def unused(design):").replace(
        "replay = build_checker", "_r = reward\ndef reward(design):\n    return _r(design) + 1\n\n\nreplay = build_checker"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "verifier and checker disagree" in text
    checker.write_text(good)

    examples = folder / "examples.json"
    right = examples.read_text()
    examples.write_text(right.replace('"reward": ', '"reward": 1'))  # a wrong known value
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "known example 0" in text
    examples.write_text(right)

    problem = folder / (problem_tools._module(name) + ".py")
    exact = problem.read_text()
    problem.write_text(exact.replace("Task = build_task", "_exact = reward\ndef reward(design):\n    return float(_exact(design))\n\n\nTask = build_task"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "exact integer" in text
    problem.write_text(exact)
    assert problem_tools.check(name, with_campaign=False)[0]


def test_a_checked_real_problem_is_frozen_becomes_a_family_and_is_guarded(home, tmp_path):
    name = "t-freeze"
    home.append(name)
    folder = problem_tools.new(name, "real")
    known_example(name, "real")
    ok, text = problem_tools.check(name)  # with the miniature campaign, about a minute
    assert ok, text
    assert "Miniature campaign through every stage: passed" in text and '"live"' in text
    digest = problem_tools.freeze(name)
    assert name in contract_new.families() and problem_tools.changed(name) is None

    out = tmp_path / "contract.json"
    summary = contract_new.new(name, {}, target=2 * 10**13, wall=1800, cpus=2, out=out)
    assert "Place 10 points in the unit square" in summary and "smallest squared distance 0.2" in summary
    contract = json.loads(out.read_text())
    assert contract["design_type"] == {"name": name} and contract["score"]["direction"] == "maximize"
    assert "written by the agent and confirmed by the mathematician" in contract_new.brief(name, contract)

    problem = folder / (problem_tools._module(name) + ".py")
    problem.write_text(problem.read_text() + "\n# a later edit\n")
    assert "changed after it was frozen" in problem_tools.changed(name)
    with pytest.raises(ValueError, match="changed after the check"):
        problem_tools.freeze(name)
    assert digest != problem_tools.digest(name)


def test_names_and_kinds_are_checked(home):
    for bad in ("Has-Capitals", "-leading", "with space", ""):
        with pytest.raises(ValueError):
            problem_tools.new(bad, "real")
    with pytest.raises(ValueError, match="kind"):
        problem_tools.new("fine-name", "graph")
    with pytest.raises(ValueError, match="no problem named"):
        problem_tools.check("never-made")
