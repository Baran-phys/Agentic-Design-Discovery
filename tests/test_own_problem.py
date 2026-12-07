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
    elif kind == "sequence":  # by hand: the all-ones sequence has autocorrelations 15, 14, ..., 1
        design = {"values": [1] * 16}
        reward = 16**3 - sum(k * k for k in range(1, 16))
    elif kind == "graph":  # the complete bipartite graph on 5 + 5 vertices: 25 edges, no triangle
        design = {"edges": [int((i < 5) != (j < 5)) for i in range(10) for j in range(i + 1, 10)]}
        reward = 120 + 25
    else:  # twelve queens, one per row and column, no two on a diagonal
        design = {"permutation": [1, 3, 5, 7, 9, 11, 0, 2, 4, 6, 8, 10]}
        reward = 66
    (folder / "examples.json").write_text(json.dumps([{"design": design, "reward": reward, "source": "by hand"}]))


@pytest.mark.parametrize("kind", ["real", "sequence", "graph", "permutation"])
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
        problem_tools.new("fine-name", "tree")
    with pytest.raises(ValueError, match="no problem named"):
        problem_tools.check("never-made")


def namespace(**declared):
    return {"NAME": "t", "REWARD_MAX": 100, "reward": lambda design: 1, **declared}


def test_a_permutation_is_generated_as_its_lehmer_code_and_every_code_is_a_permutation():
    import itertools

    from agenticdd.own_problem import build_task

    task = build_task(namespace(KIND="permutation", SIZE=5))({"name": "t"})
    assert task.categorical_sizes == (5, 4, 3, 2) and task.shape == (1, 4)
    seen = set()
    for code in itertools.product(*(range(k) for k in task.categorical_sizes)):
        obj = task.decode(task.categorical_raw(list(code)))
        p = obj["permutation"]
        assert sorted(p) == list(range(5)) and task.verify(obj)["valid"]
        assert task.categorical_tokens(task.encode(obj)) == list(code)
        assert list(code) == [sum(p[j] < p[i] for j in range(i + 1, 5)) for i in range(4)]  # the definition
        seen.add(tuple(p))
    assert len(seen) == 120
    assert task.decode([[9.7, -3, 1.4, 0.6]]) == {"permutation": [4, 0, 2, 3, 1]}  # out-of-range digits are clipped
    for bad in ({"permutation": [0, 1, 2, 3, 3]}, {"permutation": [0, 1, 2, 3]}, {"permutation": [0, 1, 2, 3, True]}, {"values": [0] * 5}):
        assert not task.verify(bad)["valid"]


def test_a_graph_is_a_sequence_of_edge_entries_and_the_reward_sees_its_adjacency_matrix():
    from agenticdd.own_problem import build_task

    seen = []
    ns = namespace(KIND="graph", VERTICES=4, reward=lambda a: seen.append(a) or sum(map(sum, a)) // 2)
    task = build_task(ns)({"name": "t"})
    assert task.categorical_sizes == (2,) * 6 and task.shape == (1, 6)
    obj = {"edges": [1, 0, 0, 1, 0, 1]}  # the pairs in the order 01 02 03 12 13 23: a path 1-0, 1-2, 2-3
    row = task.verify(obj)
    assert row["valid"] and row["score"] == 3
    assert seen[-1] == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
    assert task.decode(task.encode(obj)) == obj
    colours = build_task(namespace(KIND="graph", VERTICES=4, EDGE_VALUES=[1, 2, 3]))({"name": "t"})
    assert colours.categorical_sizes == (3,) * 6 and colours.decode([[0, 1, 2, 2, 1, 0]]) == {"edges": [1, 2, 3, 3, 2, 1]}
    for bad in ({"edges": [1, 0, 0, 1, 0]}, {"edges": [1, 0, 0, 1, 0, 2]}, {"edges": "101010"}):
        assert not task.verify(bad)["valid"]


def test_the_earlier_name_of_the_sequence_kind_still_builds():
    from agenticdd.own_problem import build_task

    for kind in ("sequence", "discrete"):
        task = build_task(namespace(KIND=kind, LENGTH=3, ALPHABET=[-1, 1]))({"name": "t"})
        assert task.decode([[0, 1, 1]]) == {"values": [-1, 1, 1]}


def test_a_numerical_reward_is_rounded_to_a_fixed_scale_and_labelled():
    import math

    from agenticdd.own_problem import build_checker, build_task

    def reward(design):
        return math.sqrt(sum(v for v in design))

    ns = namespace(KIND="sequence", LENGTH=3, ALPHABET=[0, 1, 2], REWARD_MAX=3.0, NUMERICAL=True, reward=reward)
    task = build_task(ns)({"name": "t"})
    assert task.numerical and task.reward_max == 3_000_000 and task.reward_display == {"label": "reward (numerical)", "divide_by": 10**6}
    row = task.verify({"values": [1, 0, 1]})
    assert row["score"] == 1_414_214 and type(row["score"]) is int
    exact = build_task(namespace(KIND="sequence", LENGTH=3, ALPHABET=[0, 1, 2], reward=reward))({"name": "t"})
    with pytest.raises(ValueError, match="exact integer"):
        exact.verify({"values": [1, 0, 1]})
    with pytest.raises(ValueError, match="finite number"):
        build_task({**ns, "reward": lambda design: float("nan")})({"name": "t"}).verify({"values": [1, 0, 1]})

    # The checker's value may differ from the verifier's by the declared tolerance, and then the verifier's stands.
    close = build_checker(ns, {"reward": lambda design: sum(design) ** 0.5 + 4e-7})
    assert close({"name": "t"}, {"values": [1, 0, 1]}) == {"valid": True, "score": 1_414_214, "key": row["key"]}
    far = build_checker(ns, {"reward": lambda design: sum(design) ** 0.5 + 1e-4})
    assert far({"name": "t"}, {"values": [1, 0, 1]})["score"] == 1_414_314
    wide = build_checker({**ns, "CHECK_TOLERANCE": 1e-3}, {"reward": lambda design: sum(design) ** 0.5 + 1e-4})
    assert wide({"name": "t"}, {"values": [1, 0, 1]})["score"] == 1_414_214


NUMERICAL_EDIT = (
    ("REWARD_MAX = 2 * GRID**2", "NUMERICAL = True\nREWARD_MAX = 1.5"),
    ('REWARD_UNIT = ("smallest squared distance", GRID**2)', 'REWARD_UNIT = ("smallest distance", 1)'),
    ("    return best\n", "    return (best ** 0.5) / GRID\n"),
)


def make_numerical(name):
    """The real-valued template with the smallest distance itself as reward: a floating-point number."""
    folder = problem_tools._folder(name)
    problem = folder / (problem_tools._module(name) + ".py")
    text = problem.read_text()
    for old, new in NUMERICAL_EDIT:
        assert old in text
        text = text.replace(old, new)
    problem.write_text(text)
    checker = folder / (problem_tools._module(name) + "_checker.py")
    text = checker.read_text()
    old = "    return min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for p, q in itertools.combinations(design, 2))"
    assert old in text
    checker.write_text("import math\n" + text.replace(old, "    return min(math.dist(p, q) for p, q in itertools.combinations(design, 2)) / problem.GRID"))
    design = {"entries_ticks": [[i * 10**6, 0] for i in range(10)]}
    (folder / "examples.json").write_text(json.dumps([{"design": design, "reward": 0.1, "source": "by hand"}]))


def test_a_numerical_problem_passes_its_check_and_says_so(home, tmp_path):
    name = "t-numerical"
    home.append(name)
    problem_tools.new(name, "real")
    make_numerical(name)
    ok, text = problem_tools.check(name)  # with the miniature campaign
    assert ok, text
    assert '"reward": "numerical"' in text and "computed in floating point" in text and '"known_examples": 1' in text
    problem_tools.freeze(name)
    summary = contract_new.new(name, {}, target=300000, wall=1800, cpus=2, out=tmp_path / "contract.json")
    assert "NUMERICAL" in summary and "smallest distance (numerical) 0.3" in summary

    examples = problem_tools._folder(name) / "examples.json"
    examples.write_text(examples.read_text().replace("0.1", "0.11"))
    ok, text = problem_tools.check(name, with_campaign=False)
    assert not ok and "known example 0" in text


@pytest.mark.parametrize("kind", ["sequence", "graph", "permutation"])
def test_each_discrete_kind_runs_a_miniature_campaign_through_every_stage(home, kind):
    name = "t-mini-" + kind
    home.append(name)
    problem_tools.new(name, kind)
    known_example(name, kind)
    ok, text = problem_tools.check(name)
    assert ok, text
    assert "Miniature campaign through every stage: passed" in text and '"live"' in text
