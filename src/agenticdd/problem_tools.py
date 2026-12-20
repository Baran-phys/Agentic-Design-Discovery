"""Problems of your own: template, check and freeze. (Filled in below; the registry comes first.)"""
import json
import os
from pathlib import Path


def home():
    """Where the plugin keeps the engine, the user's problems and nothing else."""
    return Path(os.environ.get("AGENTICDD_HOME") or Path.home() / ".agenticdd")


def problems():
    return home() / "problems"


def frozen():
    """Names of the user's frozen problems, with their records."""
    out = {}
    if problems().is_dir():
        for record in sorted(problems().glob("*/frozen.json")):
            try:
                out[record.parent.name] = json.loads(record.read_text())
            except ValueError:
                continue
    return out


# ---------------------------------------------------------------------------------------------
import argparse
import hashlib
import importlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from agenticdd import own_problem

FILES = ("problem.py", "checker.py", "examples.json")

REAL = '''"""TEMPLATE (real-valued design). Replace this text by the problem in the mathematician's words.

As shipped, the template is a complete small problem: place 10 points in the unit square so that the
smallest distance between two of them is as large as possible.
"""
from agenticdd.own_problem import build_task

NAME = "{name}"
KIND = "real"
ROWS, COLUMNS = 2, 10       # a design is COLUMNS points, each with ROWS coordinates in [0, 1]
EXCHANGEABLE = True         # True: the points are unordered (a point set)
GRID = 10**7                # every coordinate is an integer number of ticks, from 0 to GRID
REWARD_MAX = 2 * GRID**2    # an upper bound of the reward
REWARD_UNIT = ("smallest squared distance", GRID**2)   # shown value = reward / divisor; or None

# A reward that is not an exact integer (floating point, an inner optimisation): add the line
#     NUMERICAL = True
# and return a number from reward(); REWARD_MAX is then an upper bound of that number. The reward is rounded
# to 6 decimals (REWARD_SCALE = 10**6), the checker may differ by CHECK_TOLERANCE (default: one unit of the
# last decimal), and every result is labelled numerical: computed, not certified.

# The contract in plain words. The mathematician reads and confirms these four sentences.
QUESTION = "Place 10 points in the unit square so that the smallest distance between two of them is as large as possible."
DESIGN = "10 unordered points; each coordinate is an integer number of ticks, with 10^7 ticks to the side."
REWARD = "The smallest squared distance between two points, in ticks squared: an exact integer, to be maximised."
NEW = "A design that is not a near-copy of a training design (root-mean-square displacement per point above 1/1000 of the side)."


def reward(design):
    """design: a list of COLUMNS tuples of ROWS integers in [0, GRID].

    Return an exact integer from 0 to REWARD_MAX; larger is better. Use integers (or fractions.Fraction)
    only, never floats (unless NUMERICAL = True, see above). To minimise a quantity q, return REWARD_MAX - q.
    """
    best = None
    for i in range(len(design)):
        for j in range(i + 1, len(design)):
            d = sum((a - b) ** 2 for a, b in zip(design[i], design[j]))
            best = d if best is None else min(best, d)
    return best


def valid(design):
    """False for a design that breaks a constraint of the problem. Format and range are checked by the host."""
    return True


Task = build_task(globals())
'''

SEQUENCE = '''"""TEMPLATE (a sequence over a finite alphabet). Replace this text by the problem in the mathematician's words.

As shipped, the template is a complete small problem: a sequence of 16 signs whose aperiodic
autocorrelations are as small as possible (a low-autocorrelation binary sequence).
Use this kind for words, codes, sign sequences, 0/1 vectors and matrices written row by row.
"""
from agenticdd.own_problem import build_task

NAME = "{name}"
KIND = "sequence"
LENGTH = 16                 # a design is a sequence of LENGTH entries
ALPHABET = [-1, 1]          # the values an entry may take
REWARD_MAX = LENGTH**3      # an upper bound of the reward
REWARD_UNIT = None          # or ("name of the quantity", divisor)
# A reward that is not an exact integer (floating point, an inner optimisation): add the line
#     NUMERICAL = True
# and return a number from reward(); REWARD_MAX is then an upper bound of that number. The reward is rounded
# to 6 decimals (REWARD_SCALE = 10**6), the checker may differ by CHECK_TOLERANCE (default: one unit of the
# last decimal), and every result is labelled numerical: computed, not certified.

# The contract in plain words. The mathematician reads and confirms these four sentences.
QUESTION = "Find a sequence of 16 signs whose aperiodic autocorrelations are as small as possible."
DESIGN = "A sequence of 16 entries, each -1 or +1. The order matters."
REWARD = "16^3 minus the sum of the squared aperiodic autocorrelations at shifts 1 to 15: an exact integer, to be maximised."
NEW = "A design that differs from every training design."


def reward(design):
    """design: a list of LENGTH integers from ALPHABET.

    Return an exact integer from 0 to REWARD_MAX; larger is better. Use integers (or fractions.Fraction)
    only, never floats (unless NUMERICAL = True, see above). To minimise a quantity q, return REWARD_MAX - q.
    """
    n = len(design)
    energy = sum(sum(design[i] * design[i + k] for i in range(n - k)) ** 2 for k in range(1, n))
    return REWARD_MAX - energy


def valid(design):
    """False for a design that breaks a constraint of the problem. Format and alphabet are checked by the host."""
    return True


Task = build_task(globals())
'''

GRAPH = '''"""TEMPLATE (a graph, or a colouring of the pairs of vertices). Replace this text by the problem in the mathematician's words.

As shipped, the template is a complete small problem: a graph on 10 vertices with many edges and few
triangles (Mantel's theorem: a triangle-free graph on 10 vertices has at most 25 edges).
"""
from agenticdd.own_problem import build_task

NAME = "{name}"
KIND = "graph"
VERTICES = 10               # the vertices are 0, ..., VERTICES - 1 and are labelled
EDGE_VALUES = [0, 1]        # the values a pair of vertices may take: 0 = no edge, 1 = edge (or colours: [0, 1, 2])
REWARD_MAX = 120 + 45       # an upper bound of the reward
REWARD_UNIT = None          # or ("name of the quantity", divisor)
# A reward that is not an exact integer (floating point, an inner optimisation): add the line
#     NUMERICAL = True
# and return a number from reward(); REWARD_MAX is then an upper bound of that number. The reward is rounded
# to 6 decimals (REWARD_SCALE = 10**6), the checker may differ by CHECK_TOLERANCE (default: one unit of the
# last decimal), and every result is labelled numerical: computed, not certified.

# The contract in plain words. The mathematician reads and confirms these four sentences.
QUESTION = "Find a graph on 10 vertices with as many edges and as few triangles as possible."
DESIGN = "A graph on the vertices 0 to 9: for each of the 45 pairs of vertices, edge or no edge. The vertices are labelled."
REWARD = "120 plus the number of edges minus 4 times the number of triangles (0 if that is negative): an exact integer, to be maximised."
NEW = "A design that differs from every training design as a labelled graph."


def reward(design):
    """design: the symmetric matrix as a list of lists; design[i][j] is the value of the pair {i, j}, design[i][i] is 0.

    Return an exact integer from 0 to REWARD_MAX; larger is better. Use integers (or fractions.Fraction)
    only, never floats (unless NUMERICAL = True, see above). To minimise a quantity q, return REWARD_MAX - q.
    """
    n = len(design)
    edges = sum(design[i][j] for i in range(n) for j in range(i + 1, n))
    triangles = sum(design[i][j] * design[j][k] * design[i][k] for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n))
    return max(0, 120 + edges - 4 * triangles)


def valid(design):
    """False for a design that breaks a constraint of the problem. Format and values are checked by the host.

    A constraint that few random graphs satisfy belongs in the reward as a penalty (as the triangles above),
    not here: the search starts from random designs and needs valid ones among them.
    """
    return True


Task = build_task(globals())
'''

PERMUTATION = '''"""TEMPLATE (a permutation). Replace this text by the problem in the mathematician's words.

As shipped, the template is a complete small problem: 12 queens on a 12 x 12 board, one in each row and
column, with as few pairs on a common diagonal as possible.
For a subset of k elements out of SIZE, use the first k entries of the permutation: sorted(design[:k]),
in reward() and in a function key(design) that returns str(sorted(design[:k])).
"""
from agenticdd.own_problem import build_task

NAME = "{name}"
KIND = "permutation"
SIZE = 12                   # a design is a permutation of 0, ..., SIZE - 1
REWARD_MAX = SIZE * (SIZE - 1) // 2   # an upper bound of the reward
REWARD_UNIT = None          # or ("name of the quantity", divisor)
# A reward that is not an exact integer (floating point, an inner optimisation): add the line
#     NUMERICAL = True
# and return a number from reward(); REWARD_MAX is then an upper bound of that number. The reward is rounded
# to 6 decimals (REWARD_SCALE = 10**6), the checker may differ by CHECK_TOLERANCE (default: one unit of the
# last decimal), and every result is labelled numerical: computed, not certified.

# The contract in plain words. The mathematician reads and confirms these four sentences.
QUESTION = "Place 12 queens on a 12 x 12 board, one in each row and each column, with as few pairs on a common diagonal as possible."
DESIGN = "A permutation p of 0 to 11: the queen of row i stands in column p[i]."
REWARD = "66 minus the number of pairs of queens on a common diagonal: an exact integer, to be maximised."
NEW = "A design that differs from every training design."


def reward(design):
    """design: a list p with the integers 0 to SIZE - 1, each once; p[i] is the image of i.

    Return an exact integer from 0 to REWARD_MAX; larger is better. Use integers (or fractions.Fraction)
    only, never floats (unless NUMERICAL = True, see above). To minimise a quantity q, return REWARD_MAX - q.
    """
    n = len(design)
    attacks = sum(abs(design[i] - design[j]) == j - i for i in range(n) for j in range(i + 1, n))
    return REWARD_MAX - attacks


def valid(design):
    """False for a design that breaks a constraint of the problem. That it is a permutation is checked by the host."""
    return True


Task = build_task(globals())
'''

TEMPLATES = {"real": REAL, "sequence": SEQUENCE, "graph": GRAPH, "permutation": PERMUTATION}
KINDS = tuple(TEMPLATES)

CHECKER = {
    "real": '''"""The independent checker: the same reward, written again as different code."""
import itertools

import {module} as problem
from agenticdd.own_problem import build_checker


def reward(design):
    return min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for p, q in itertools.combinations(design, 2))


def valid(design):
    return True


replay = build_checker(vars(problem), globals())
''',
    "sequence": '''"""The independent checker: the same reward, written again as different code."""
import {module} as problem
from agenticdd.own_problem import build_checker


def reward(design):
    n, total = len(design), 0
    for shift in range(1, n):
        c = 0
        for a, b in zip(design, design[shift:]):
            c += a * b
        total += c * c
    return n ** 3 - total


def valid(design):
    return True


replay = build_checker(vars(problem), globals())
''',
    "graph": '''"""The independent checker: the same reward, written again as different code."""
import itertools

import {module} as problem
from agenticdd.own_problem import build_checker


def reward(design):
    vertices = range(len(design))
    neighbours = [{j for j in vertices if design[i][j] == 1} for i in vertices]
    edges = sum(len(s) for s in neighbours) // 2
    triangles = sum(len(neighbours[i] & neighbours[j]) for i, j in itertools.combinations(vertices, 2) if j in neighbours[i]) // 3
    return max(0, 120 + edges - 4 * triangles)


def valid(design):
    return True


replay = build_checker(vars(problem), globals())
''',
    "permutation": '''"""The independent checker: the same reward, written again as different code."""
import collections

import {module} as problem
from agenticdd.own_problem import build_checker


def reward(design):
    n = len(design)
    attacks = 0
    for diagonal in (collections.Counter(i + p for i, p in enumerate(design)), collections.Counter(i - p for i, p in enumerate(design))):
        attacks += sum(c * (c - 1) // 2 for c in diagonal.values())
    return n * (n - 1) // 2 - attacks


def valid(design):
    return True


replay = build_checker(vars(problem), globals())
''',
}

SETUP = '''[metadata]
name = {dist}
version = 1.0.0
description = An AgenticDD problem written for one campaign

[options]
py_modules = {module}, {module}_checker

[options.entry_points]
agenticdd.discovery_tasks =
    {name} = {module}:Task
agenticdd.discovery_checkers =
    {name} = {module}_checker:replay
'''

EXAMPLES = {
    "real": [{"design": {"entries_ticks": [[i * 10**6, (i * i % 10) * 10**6] for i in range(10)]},
              "reward": 2 * 10**12, "source": "TEMPLATE: replace by designs whose value the mathematician knows"}],
    "sequence": [{"design": {"values": [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1]},
                  "reward": None, "source": "TEMPLATE: replace by designs whose value the mathematician knows"}],
    "graph": [{"design": {"edges": [0] * 45},
               "reward": None, "source": "TEMPLATE: replace by designs whose value the mathematician knows"}],
    "permutation": [{"design": {"permutation": list(range(12))},
                     "reward": None, "source": "TEMPLATE: replace by designs whose value the mathematician knows"}],
}


def _module(name):
    return "agenticdd_own_" + name.replace("-", "_")


def _folder(name):
    if not name or name[0] == "-" or any(not (c.islower() or c.isdigit() or c == "-") for c in name):
        raise ValueError("the name must consist of lower-case letters, digits and hyphens")
    return problems() / name


def digest(name):
    h = hashlib.sha256()
    folder = _folder(name)
    for part, file in (("problem.py", _module(name) + ".py"), ("checker.py", _module(name) + "_checker.py"), ("examples.json", "examples.json")):
        h.update(part.encode() + b"\0" + (folder / file).read_bytes() + b"\0")
    return h.hexdigest()


def new(name, kind):
    folder = _folder(name)
    if folder.exists():
        raise ValueError(f"{folder} exists already; choose another name")
    kind = "sequence" if kind == "discrete" else kind  # the earlier name
    if kind not in KINDS:
        raise ValueError("kind is one of: " + ", ".join(KINDS))
    folder.mkdir(parents=True)
    module = _module(name)
    (folder / f"{module}.py").write_text(TEMPLATES[kind].replace("{name}", name))
    (folder / f"{module}_checker.py").write_text(CHECKER[kind].replace("{module}", module))
    (folder / "setup.cfg").write_text(SETUP.format(dist="agenticdd-own-" + name, module=module, name=name))
    (folder / "pyproject.toml").write_text('[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n')
    example = EXAMPLES[kind]
    (folder / "examples.json").write_text(json.dumps(example, indent=1) + "\n")
    return folder


def _install(name):
    done = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--editable", str(_folder(name))],
                          capture_output=True, text=True)
    if done.returncode:
        raise ValueError("the problem could not be installed:\n" + (done.stderr or done.stdout)[-1500:])


def _load(name):
    folder = str(_folder(name))
    if folder not in sys.path:  # installed after this interpreter started
        sys.path.insert(0, folder)
    importlib.invalidate_caches()
    problem = importlib.import_module(_module(name))
    checker = importlib.import_module(_module(name) + "_checker")
    return problem, checker


EXACT_CHECKS = 20  # random designs on which a fast reward is compared with its exact checker


def unit_checks(name, designs=200):
    """Run in a fresh interpreter by ``check``. Returns the list of findings; an empty list means passed."""
    problem, checker = _load(name)
    findings, notes = [], {}
    if problem.NAME != name:
        return [f"NAME in the problem file is {problem.NAME!r}; it must be {name!r}"], notes
    for field in ("QUESTION", "DESIGN", "REWARD", "NEW"):
        if not isinstance(getattr(problem, field, None), str) or len(getattr(problem, field).strip()) < 10:
            findings.append(f"{field} must be a sentence in plain words")
    spec = {"name": name}
    task = problem.Task(spec)
    rewards, seconds, keys = [], [], set()
    from agenticdd.core import exact

    fast, exact_seconds = exact.enabled(task, 6), []
    for seed in range(designs):
        obj = task.decode(task.prior(seed))
        started = time.perf_counter()
        row = task.verify(obj)
        seconds.append(time.perf_counter() - started)
        skipped = fast and (not row["valid"] or len(exact_seconds) >= EXACT_CHECKS)
        if skipped:
            # The exact checker may be slow: it is run on a few designs that the fast reward accepts.
            other = None
        else:
            started = time.perf_counter()
            other = checker.replay(spec, obj)
            exact_seconds.append(time.perf_counter() - started)
        if task.verify(obj) != row:
            findings.append(f"seed {seed}: two verifications of the same design differ; the reward must be deterministic "
                            "(fix every random seed inside reward())")
            break
        if skipped:
            if not row["valid"]:
                continue
        elif fast:
            # A fast reward may be more cautious than the exact one, never more generous.
            _, reason = exact.verdict(row, other)
            if reason in ("invalid", "score"):
                findings.append(f"seed {seed}: the fast reward accepts a design that the exact check rejects")
                break
            if reason == "key":
                findings.append(f"seed {seed}: verifier and checker give different keys")
                break
            if reason == "lower":
                findings.append(f"seed {seed}: the fast reward exceeds the exact reward ({row['score']} against {other['score']})")
                break
        elif not row["valid"]:
            if other.get("valid"):
                findings.append(f"seed {seed}: the verifier rejects a design that the checker accepts")
            continue
        if not fast and (not other.get("valid") or (other["score"], other["key"]) != (row["score"], row["key"])):
            findings.append(f"seed {seed}: verifier and checker disagree ({row['score']} against {other.get('score')})")
            break
        if task.decode(task.encode(obj)) != obj:
            findings.append(f"seed {seed}: decode(encode(design)) does not give the design back")
            break
        if task.verify(json.loads(json.dumps(obj)))["key"] != row["key"]:
            findings.append(f"seed {seed}: the key changes when the design is written to JSON and read back")
            break
        rewards.append(row["score"])
        keys.add(row["key"])
    numerical = bool(getattr(task, "numerical", False))
    notes.update(reward="fast" if fast else "numerical" if numerical else "exact", random_designs=designs, valid=len(rewards), distinct_rewards=len(set(rewards)), distinct_keys=len(keys),
                 best_random=max(rewards, default=None), median_seconds_per_verification=statistics.median(seconds))
    if fast:
        notes.update(exact_checks=len(exact_seconds), numerical=numerical,
                     median_seconds_per_exact_check=statistics.median(exact_seconds) if exact_seconds else None)
    if len(rewards) < designs // 10:
        findings.append(f"only {len(rewards)} of {designs} random designs are valid: the search cannot start from so few")
    elif len(set(rewards)) < 3:
        findings.append("random designs have fewer than three different rewards: the reward gives the search nothing to follow")
    if task.verify({"nonsense": 1})["valid"] or checker.replay(spec, {"nonsense": 1}).get("valid"):
        findings.append("a malformed design is accepted")
    examples = json.loads((_folder(name) / "examples.json").read_text())
    kinds = (int, float) if numerical else (int,)
    known = [e for e in examples if isinstance(e, dict) and type(e.get("reward")) in kinds and "TEMPLATE" not in str(e.get("source", ""))]
    notes["known_examples"] = len(known)
    allowed = own_problem.tolerance_units(vars(problem))
    for i, example in enumerate(known):
        row = task.verify(example["design"])
        expected = round(example["reward"] * task.scale) if numerical else example["reward"]
        reply = checker.replay(spec, example["design"])
        seen = reply.get("score") if isinstance(reply, dict) else None
        if fast:
            # Known values are exact values: the checker must give them, and the fast reward must not exceed them.
            if (not row["valid"] or exact.verdict(row, reply)[0] != "confirmed"
                    or abs(exact.score_value(seen) - expected) > allowed):
                findings.append(f"known example {i}: expected reward {example['reward']}, the exact check gives "
                                f"{seen if seen is not None else 'invalid'} and the fast reward "
                                f"{row['score'] if row['valid'] else 'invalid'}")
        elif not row["valid"] or abs(row["score"] - expected) > allowed or seen is None or abs(seen - expected) > allowed:
            findings.append(f"known example {i}: expected reward {example['reward']}, the verifier gives "
                            f"{(row['score'] / task.scale if numerical else row['score']) if row['valid'] else 'invalid'}")
    if notes["median_seconds_per_verification"] > 0.02:
        findings.append(f"one verification takes {notes['median_seconds_per_verification'] * 1000:.0f} ms; the data stage "
                        "needs about 300,000 of them, so at most about 20 ms is workable")
    return findings, notes


def family(name):
    """What ``agenticdd contract new`` needs for a frozen (or just checked) problem."""
    problem, _ = _load(name)

    task = problem.Task({"name": name})
    numerical = bool(getattr(task, "numerical", False))

    def build(params):
        if params:
            raise ValueError("a problem of your own takes no parameters: its size is part of the problem file")
        return {
            "design_type": {"name": name},
            "verifier": {"name": task.verifier},
            "score": {"name": "reward", "direction": "maximize", "invalid": -1, "bounds": [-1, task.reward_max]},
            "constraints": {},
        }, None

    plain = lambda text: text.replace("{", "{{").replace("}", "}}")
    display = getattr(task, "reward_display", None)
    reward = plain(problem.REWARD)
    fast = getattr(task, "fast_reward", False) is True
    seconds = None
    if fast:
        path = _folder(name) / "check.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["sha256"] == digest(name) and not record["findings"]:
                seconds = record["notes"].get("median_seconds_per_exact_check")
        reward = ("The search uses a cautious fast reward. The independent computation checks selected "
                  "public designs during search and at the end. " + reward)
    if numerical:
        reward = (f"NUMERICAL: computed in floating point and rounded to a multiple of 1/{task.scale}; the values of this "
                  "campaign are computed, not certified. " + reward)
    return dict(fast_reward=fast, numerical=numerical, median_seconds_per_exact_check=seconds,
                build=build, title=name, question=plain(problem.QUESTION), design=plain(problem.DESIGN), reward=reward,
                unit=(display["label"], display["divide_by"]) if display else ("reward", 1), new=problem.NEW,
                prior="None is supplied. The verifier of this problem was written by the agent and confirmed by the mathematician.")


def miniature(name, seconds=None):
    """A campaign with the smallest floors and no model, through every stage. Returns (passed, account)."""
    from agenticdd import contract_new

    with tempfile.TemporaryDirectory(prefix="agenticdd-check-") as scratch:
        scratch = Path(scratch)
        info = family(name)
        if seconds is None:
            from agenticdd.core import exact

            seconds = 900
            if info.get("fast_reward") is True:
                # Allow the full final pass at the measured median, leaving room for slower checks.
                measured = info.get("median_seconds_per_exact_check")
                seconds = max(seconds, exact.minimum_check_clock(measured, exact.CHECKS_AT_REPORT))
        contract_new.FAMILIES[name] = info
        try:
            # The target is the upper bound of the reward, so that the miniature campaign cannot end early by reaching it.
            ceiling = _load(name)[0].Task({"name": name}).reward_max
            contract_new.new(name, {}, target=ceiling, wall=seconds, cpus=min(2, os.cpu_count() or 1), out=scratch / "contract.json")
        finally:
            contract_new.FAMILIES.pop(name, None)
        cli = [sys.executable, "-m", "agenticdd"]
        made = subprocess.run([*cli, "create", str(scratch / "c"), "--contract", str(scratch / "contract.json"), "--rehearsal",
                               "--development", "--no-llm", "--seed", "1"], capture_output=True, text=True)
        if made.returncode:
            return False, "the campaign could not be created:\n" + (made.stderr or made.stdout)[-1500:]
        ran = subprocess.run([*cli, "run", str(scratch / "c")], capture_output=True, text=True)
        shown = subprocess.run([*cli, "inspect", str(scratch / "c")], capture_output=True, text=True)
        try:
            state = json.loads(shown.stdout)
        except ValueError:
            return False, "the campaign could not be read:\n" + (ran.stderr or shown.stderr)[-1500:]
        account = {"phase": state["phase"], "stop_reason": state["stop_reason"], "stages_done": list(state["results"]),
                   "best_by_stage": {k: v["score"] for k, v in state["best_by_stage"].items()}}
        if "exact" in state:  # a fast-reward problem: the stage bests are fast rewards, the exact check has the last word
            account["note"] = "best_by_stage shows the fast reward; exact shows what the exact check confirmed"
            account["exact"] = state["exact"]
            if state["exact"]["refuted"]:
                return False, json.dumps({**account, "failed": "the checker refuted a fast reward"}, indent=1)
        if state["phase"] not in ("qualified", "target_reached"):
            failed = [f"{k}: {v.get('reason')} {str(v.get('detail', ''))[:300]}" for k, v in state["results"].items()
                      if isinstance(v, dict) and v.get("complete") is False]
            return False, json.dumps({**account, "failed": failed, "stderr": ran.stderr[-600:]}, indent=1)
        return True, json.dumps(account, indent=1)


def check(name, with_campaign=True):
    """All checks of a problem. Writes check.json and returns (passed, text)."""
    folder = _folder(name)
    if not folder.is_dir():
        raise ValueError(f"no problem named {name}; create it with: agenticdd problem new {name}")
    _install(name)
    done = subprocess.run([sys.executable, "-m", "agenticdd.problem_tools", "_unit", name], capture_output=True, text=True)
    try:
        findings, notes = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        findings, notes = ["the problem file does not load or run:\n" + (done.stderr or done.stdout)[-2000:]], {}
    record = {"sha256": digest(name), "passed": False, "notes": notes, "findings": findings}
    (folder / "check.json").write_text(json.dumps(record, indent=1))
    lines = [f"Problem {name}: {json.dumps(notes)}"]
    if not findings and notes.get("known_examples", 0) == 0:
        lines.append("NOTE: examples.json holds no design with a known value. Ask the mathematician for at least one; "
                     "without it nothing ties the verifier to the mathematics.")
    if notes.get("reward") == "fast":
        lines.append("NOTE: this problem declares a fast reward. The search uses it for every design; the exact check of the "
                     "checker file runs on new bests and on reported designs. A design is a result only when the exact check "
                     "confirmed it.")
    if notes.get("reward") == "numerical" or notes.get("numerical"):
        lines.append("NOTE: the reward of this problem is numerical: computed in floating point and rounded. Verifier and "
                     "checker agree up to the declared tolerance. Say so to the mathematician: the results are computed, not certified.")
    if not findings and with_campaign:
        ok, account = miniature(name)
        lines.append("Miniature campaign through every stage: " + ("passed" if ok else "FAILED") + "\n" + account)
        if not ok:
            findings.append("the miniature campaign did not reach its end")
    record.update(passed=not findings, findings=findings, campaign=with_campaign)
    (folder / "check.json").write_text(json.dumps(record, indent=1))
    lines += ["FINDING: " + f for f in findings]
    lines.append("CHECK PASSED" if not findings else "CHECK FAILED: correct the problem and run the check again")
    return not findings, "\n".join(lines)


def freeze(name):
    folder = _folder(name)
    try:
        record = json.loads((folder / "check.json").read_text())
    except (OSError, ValueError):
        raise ValueError("run the check first: agenticdd problem check " + name)
    if not record.get("passed") or not record.get("campaign"):
        raise ValueError("the last complete check did not pass; a problem is frozen only after a passed check")
    if record["sha256"] != digest(name):
        raise ValueError("the problem's files changed after the check; run the check again")
    if record["notes"].get("known_examples", 0) == 0:
        raise ValueError("examples.json holds no design with a known value; add one from the mathematician and check again")
    (folder / "frozen.json").write_text(json.dumps({"name": name, "sha256": record["sha256"], "frozen_at": time.time()}, indent=1))
    return record["sha256"]


def changed(name):
    """A sentence if a frozen problem's files differ from the frozen ones, else None."""
    record = frozen().get(name)
    if record and record["sha256"] != digest(name):
        return (f"The files of the problem {name} changed after it was frozen. The verifier is fixed for the whole campaign: "
                "restore the files. Nothing was sent.")
    return None


def main(argv):
    if argv[:1] == ["_unit"]:
        print(json.dumps(unit_checks(argv[1])))
        return 0
    parser = argparse.ArgumentParser(prog="agenticdd problem", description="Set up a problem of your own, with its exact verifier.")
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("new", help="copy a working template")
    make.add_argument("name")
    make.add_argument("--kind", choices=[*KINDS, "discrete"], required=True,
                      help="real: numbers in [0, 1]; sequence: entries from a finite alphabet; graph: a value on every "
                           "pair of vertices; permutation: of 0..n-1 (also for subsets). discrete is the earlier name of sequence")
    for action, text in (("check", "test the problem, including a miniature campaign"), ("freeze", "fix the problem for campaigns")):
        part = sub.add_parser(action, help=text)
        part.add_argument("name")
    a = parser.parse_args(argv)
    try:
        if a.action == "new":
            folder = new(a.name, a.kind)
            print(f"Template written to {folder}\nEdit {_module(a.name)}.py (the problem), {_module(a.name)}_checker.py "
                  f"(the independent checker) and examples.json (designs with known values).\nThen: agenticdd problem check {a.name}")
        elif a.action == "check":
            ok, text = check(a.name)
            print(text)
            return 0 if ok else 1
        else:
            print(f"Frozen: {a.name} ({freeze(a.name)[:12]}). It is now a family for: agenticdd contract new --family {a.name}")
    except ValueError as error:
        parser.exit(2, f"agenticdd problem: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
