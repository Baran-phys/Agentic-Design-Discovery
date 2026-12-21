"""A problem of one's own may declare a fast, cautious reward next to an exact checker."""

import pytest

from agenticdd import own_problem, problem_tools
from test_own_problem import home, known_example  # noqa: F401  (fixture)


def namespace(**extra):
    return dict(NAME="demo", KIND="sequence", LENGTH=6, ALPHABET=[0, 1], REWARD_MAX=10,
                reward=lambda design: sum(design), **extra)


def test_the_declaration_marks_the_task_and_names_the_verifier():
    plain = own_problem.build_task(namespace())({"name": "demo"})
    fast = own_problem.build_task(namespace(FAST_REWARD=True))({"name": "demo"})
    assert (plain.fast_reward, plain.verifier) == (False, "demo-exact-v1")
    assert (fast.fast_reward, fast.verifier) == (True, "demo-fast-v1")
    with pytest.raises(ValueError, match="FAST_REWARD"):
        own_problem.build_task(namespace(FAST_REWARD="yes"))


def edit(folder, name, problem=None, checker=None):
    for suffix, change in ((".py", problem), ("_checker.py", checker)):
        if change:
            path = folder / (problem_tools._module(name) + suffix)
            text = path.read_text()
            assert change[0] in text
            path.write_text(text.replace(*change))


def test_check_accepts_a_cautious_fast_reward_and_refuses_a_generous_one(home):
    name = "t-fast"
    home.append(name)
    folder = problem_tools.new(name, "graph")
    known_example(name, "graph")
    # The fast reward counts one edge less than the exact reward of the checker.
    edit(folder, name, problem=("    return max(0, 120 + edges - 4 * triangles)",
                                "    return max(0, 119 + edges - 4 * triangles)"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "verifier and checker disagree" in text
    edit(folder, name, problem=("REWARD_UNIT = None", "REWARD_UNIT = None\nFAST_REWARD = True"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert ok and '"reward": "fast"' in text and "median_seconds_per_exact_check" in text
    assert '"exact_checks": 20' in text  # a slow exact checker is run on a few designs only
    assert "fast reward" in problem_tools.family(name)["reward"]
    # Now the fast reward is more generous than the exact one.
    edit(folder, name, problem=("    return max(0, 119 + edges - 4 * triangles)",
                                "    return max(0, 121 + edges - 4 * triangles)"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "the fast reward exceeds the exact reward" in text


def test_check_refuses_a_fast_reward_that_accepts_what_the_checker_rejects(home):
    name = "t-fast-valid"
    home.append(name)
    folder = problem_tools.new(name, "graph")
    known_example(name, "graph")
    edit(folder, name, problem=("REWARD_UNIT = None", "REWARD_UNIT = None\nFAST_REWARD = True"),
         checker=("def valid(design):\n    return True", "def valid(design):\n    return sum(map(sum, design)) % 4 == 0"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "the fast reward accepts a design that the exact check rejects" in text


def test_fast_and_numerical_keep_both_labels_and_the_contract_says_so():
    from agenticdd import contract_new

    both = own_problem.build_task(dict(namespace(), FAST_REWARD=True, NUMERICAL=True, REWARD_MAX=10.0))({"name": "demo"})
    assert both.verifier == "demo-fast-numerical-v1"
    for name, fast, numerical in (("demo-exact-v1", False, False), ("demo-fast-v1", True, False),
                                  ("demo-numerical-v1", False, True), ("demo-fast-numerical-v1", True, True)):
        plain, for_marvin = contract_new.verifier_words(dict(fast_reward=fast, numerical=numerical))
        assert ("FAST" in plain) == fast and ("NUMERICAL" in plain) == numerical
        assert ("fast reward" in for_marvin) == fast and ("numerical" in for_marvin) == numerical


def test_the_exact_check_of_a_fast_problem_has_no_time_limit(monkeypatch):
    from agenticdd import admission
    from agenticdd.core import artifacts

    seen = {}

    def replay(spec, site, objects, timeout=60):
        seen["timeout"] = timeout
        return [{"valid": True}]

    monkeypatch.setattr(admission, "independent_replay", replay)
    record, contract = {"installation": "somewhere"}, {"design_type": {"name": "demo"}, "discovery_protocol": 6}
    artifacts.independent(contract, record, type("Task", (), {"name": "demo"})(), {})
    assert seen["timeout"] == 60
    artifacts.independent(contract, record, type("Task", (), {"name": "demo", "fast_reward": True})(), {})
    assert seen["timeout"] is None


def test_the_miniature_campaign_of_the_check_shows_the_exact_verdict(home):
    name = "t-fast-mini"
    home.append(name)
    folder = problem_tools.new(name, "graph")
    known_example(name, "graph")
    edit(folder, name, problem=("    return max(0, 120 + edges - 4 * triangles)",
                                "    return max(0, 119 + edges - 4 * triangles)"))
    edit(folder, name, problem=("REWARD_UNIT = None", "REWARD_UNIT = None\nFAST_REWARD = True"))
    ok, text = problem_tools.check(name)
    assert ok, text
    import json
    account = json.loads(text[text.index("{", text.index("Miniature campaign")):text.rindex("}") + 1])
    exact = account["exact"]
    assert exact["confirmed"] >= 5 and exact["refuted"] == 0 and not exact["owed"]
    assert exact["best"]["exact"] == exact["best"]["fast"] + 1  # the fast reward counts one edge less
    assert "fast reward" in account["note"]


@pytest.mark.parametrize("change", [dict(score=99), dict(valid="false"), dict(key="other")])
def test_known_numerical_reward_is_compared_to_checker_directly(monkeypatch, tmp_path, change):
    import json
    from types import SimpleNamespace

    name = "demo"
    cls = own_problem.build_task(dict(namespace(), FAST_REWARD=True, NUMERICAL=True, REWARD_MAX=10.0))
    task = cls({"name": name})
    obj = task.decode(task.prior(101))
    original = task.verify

    def verify(value):
        row = original(value)
        return dict(row, score=101) if value == obj else row

    def replay(spec, value):
        row = verify(value)
        return dict(row, **change) if value == obj else row

    monkeypatch.setattr(task, "verify", verify)
    problem = SimpleNamespace(NAME=name, Task=lambda spec: task, QUESTION="Describe a question",
                              DESIGN="a long description", REWARD="a real reward", NEW="a better reward")
    monkeypatch.setattr(problem_tools, "_load", lambda n: (problem, SimpleNamespace(replay=replay)))
    monkeypatch.setattr(problem_tools, "_folder", lambda n: tmp_path)
    monkeypatch.setattr(own_problem, "tolerance_units", lambda p: 1)
    (tmp_path / "examples.json").write_text(json.dumps([dict(design=obj, reward=100 / task.scale)]))
    findings, notes = problem_tools.unit_checks(name, designs=3)
    assert any("known example" in finding for finding in findings)
    assert notes["numerical"] is True


def test_problem_metadata_controls_verifier_description(monkeypatch):
    from agenticdd import contract_new

    ordinary = dict(contract_new.FAMILIES["heilbronn-square"])
    text, instructions = contract_new.verifier_words(ordinary)
    assert "FAST" not in text and "NUMERICAL" not in text
    text, instructions = contract_new.verifier_words(dict(ordinary, fast_reward=True, numerical=True))
    assert "FAST" in text and "NUMERICAL" in text
    assert "computed" in instructions and "its exact value" not in instructions
    contract = dict(verifier=dict(name="p-fast-numerical-demo-exact-v1"), budget=dict(wall_seconds=7200, cpu_count=1),
                    target=12, design_type=dict(count=13))
    assert "fast reward" not in contract_new.brief("heilbronn-square", contract)


def test_miniature_rejects_refutations_even_when_qualified(monkeypatch):
    import json
    from types import SimpleNamespace
    from agenticdd import contract_new

    monkeypatch.setattr(problem_tools, "family", lambda name: {})
    monkeypatch.setattr(problem_tools, "_load", lambda name: (SimpleNamespace(Task=lambda spec: SimpleNamespace(reward_max=9)), None))
    monkeypatch.setattr(contract_new, "new", lambda *a, **k: None)
    state = dict(phase="qualified", stop_reason="completed", results={}, best_by_stage={}, exact=dict(refuted=1))
    monkeypatch.setattr(problem_tools.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(state), stderr=""))
    ok, account = problem_tools.miniature("fixture")
    assert not ok and "refuted" in account



def test_default_miniature_allows_a_slow_qualified_checker(monkeypatch):
    from types import SimpleNamespace
    from agenticdd import contract_new
    from agenticdd.core import exact

    monkeypatch.setattr(problem_tools, "family", lambda name: dict(fast_reward=True, median_seconds_per_exact_check=60))
    monkeypatch.setattr(problem_tools, "_load", lambda name: (SimpleNamespace(Task=lambda spec: SimpleNamespace(reward_max=9)), None))
    walls = []
    def contract(*a, **kwargs):
        walls.append(kwargs["wall"])
    monkeypatch.setattr(contract_new, "new", contract)
    monkeypatch.setattr(problem_tools.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout="stop after sizing", stderr=""))
    problem_tools.miniature("slow")
    assert exact.reserve(walls[0], 60.01)[1] >= 5
    problem_tools.miniature("slow", seconds=900)
    assert walls[1] == 900

def test_campaign_replay_uses_the_remaining_time(monkeypatch):
    from agenticdd import admission
    from agenticdd.core import artifacts
    seen = []
    def replay(spec, site, objects, timeout=60):
        seen.append(timeout)
        return [{"valid": True}]
    monkeypatch.setattr(admission, "independent_replay", replay)
    task = type("Task", (), {"name": "demo", "fast_reward": True})()
    artifacts.independent({"design_type": {"name": "demo"}, "discovery_protocol": 6},
                          {"installation": "fixture"}, task, {}, timeout=.25)
    assert seen == [.25]



def test_local_checker_cannot_outlive_a_short_allowance():
    import subprocess
    from agenticdd.core import artifacts
    from test_core_host import brief
    contract = dict(brief(7), discovery_protocol=6)
    with pytest.raises(subprocess.TimeoutExpired):
        artifacts.independent(contract, None, artifacts.resolve(contract), {}, timeout=.0001)
