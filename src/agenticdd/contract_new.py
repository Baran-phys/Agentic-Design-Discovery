"""Build a contract before any campaign exists.

    agenticdd contract families
    agenticdd contract new --family NAME [--count N] [--target T] --wall SECONDS --cpus N --out FILE
                           [--brief-out FILE] [--notes TEXT]

The command writes a contract that the host accepts and prints it in plain words,
so that the mathematician can read and confirm it. Nothing is spent: the campaign
clock starts only when a campaign is created from the contract.

A family is a problem that ships with an exact verifier. A problem of your own
becomes a family when it is frozen (``agenticdd problem freeze``).
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path

HEILBRONN_GRID = 10**7
HEILBRONN_BEST = {13: 5403983333822}  # twice the area in ticks squared; Karpov, as listed by Friedman and MathWorld


def _heilbronn(params):
    count = params.get("count")
    if type(count) is not int or not 3 <= count <= 64:
        raise ValueError("count must be an integer from 3 to 64 (the number of points)")
    return {
        "design_type": {"name": "heilbronn-square", "count": count, "equivalence": "square-isometries-and-relabeling"},
        "verifier": {"name": "heilbronn-min-triangle-v1"},
        "score": {"name": "twice_min_triangle_area", "direction": "maximize", "invalid": -1,
                  "bounds": [-1, HEILBRONN_GRID**2]},
        "constraints": {},
    }, HEILBRONN_BEST.get(count)


def _cube(params):
    count = params.get("count")
    if type(count) is not int or not 2 <= count <= 64:
        raise ValueError("count must be an integer from 2 to 64 (the number of spheres)")
    return {
        "design_type": {"name": "unit-cube-packing", "count": count, "dimension": 3,
                        "equivalence": "cube-isometries-and-relabeling"},
        "verifier": {"name": "unit-cube-grid-radius-v1"},
        "score": {"name": "radius_ticks", "direction": "maximize", "invalid": -1, "bounds": [-1, 500000000]},
        "constraints": {"min_radius_ticks": 0},
    }, None


FAMILIES = {
    "heilbronn-square": dict(
        build=_heilbronn,
        question="Place {count} points in the unit square so that the smallest triangle spanned by any three of them is as large as possible.",
        design="{count} points; each coordinate is an integer number of ticks, with 10^7 ticks to the side of the square. "
               "The points are unordered. Designs that differ by a symmetry of the square (the 8 rotations and reflections) "
               "or by relabeling count as the same.",
        reward="Twice the area of the smallest triangle, in ticks squared: an exact integer, to be maximised. "
               "Reward / (2 x 10^14) is the smallest triangle area. Three collinear points give reward 0.",
        unit=("smallest triangle area", 2 * HEILBRONN_GRID**2),
        new="A design that is not a near-copy of a training design: after the best matching of the points over the "
            "symmetries of the square, the root-mean-square displacement per point exceeds 1/1000 of the side.",
        prior="Good configurations are known to have many triangles of nearly equal smallest area, and points on the boundary of the square.",
    ),
    "unit-cube-packing": dict(
        build=_cube,
        question="Place {count} equal spheres in the unit cube so that their common radius is as large as possible.",
        design="{count} sphere centres in the unit cube; each coordinate is an integer number of ticks, with 10^9 ticks to the "
               "side. The spheres are unordered. Designs that differ by a symmetry of the cube or by relabeling count as the same.",
        reward="The largest common radius at which the spheres neither overlap nor leave the cube, in ticks: an exact integer, "
               "to be maximised. Reward / 10^9 is the radius.",
        unit=("radius (side of the cube = 1)", 10**9),
        new="A design that is not a near-copy of a training design (root-mean-square displacement per sphere above 1/1000 "
            "of the side, after the best matching over the symmetries of the cube).",
        prior="None is supplied.",
    ),
}


def families():
    """Shipped families and frozen problems of the user."""
    from agenticdd import problem_tools

    return {**{name: "shipped" for name in FAMILIES}, **{name: "your own, frozen" for name in problem_tools.frozen()}}


def _family(name):
    if name in FAMILIES:
        return FAMILIES[name]
    from agenticdd import problem_tools

    if name in problem_tools.frozen():
        return problem_tools.family(name)
    raise ValueError(f"{name!r} is not among the known families: {', '.join(sorted(families()))}")


def _value(reward, unit):
    label, divide = unit
    if divide in (None, 1):
        return f"{reward:,}"
    return f"{reward:,} ({label} {float(Fraction(reward, divide)):.6g})"


def new(family, params, *, target=None, wall, cpus, out, gpus=0):
    """Write the contract to ``out`` and return its plain-word summary. Raises ValueError with a plain message."""
    info = _family(family)
    sections, best_known = info["build"](dict(params))
    if type(wall) is not int or wall < 60:
        raise ValueError("wall must be the campaign's time in whole seconds, at least 60")
    if type(cpus) is not int or cpus < 1:
        raise ValueError("cpus must be a positive number of CPUs")
    if target is None:
        target = best_known
    if type(target) is not int:
        raise ValueError("this problem has no built-in target: give the target as an exact integer reward "
                         "(usually the best value known to the mathematician, in the reward's unit)")
    contract = {"agenticdd": 1, **sections, "target": target,
                "budget": {"wall_seconds": wall, "cpu_count": cpus, "gpu_count": gpus}}
    _check(contract)
    Path(out).write_text(json.dumps(contract, indent=2) + "\n")
    return summary(family, contract)


def _check(contract):
    """The host's own checks, without creating anything."""
    from agenticdd import public_contract
    from agenticdd.core import artifacts
    from agenticdd.core.profile import validate_contract

    c = public_contract.translate(json.loads(json.dumps(contract)))
    validate_contract(c)
    task = artifacts.resolve(c, None)
    task.validate(artifacts.repair_settings(task), c["constraints"])


def _text(info, contract, key):
    values = dict(contract["design_type"])
    return info[key].format(**values)


def summary(family, contract):
    info = _family(family)
    budget = contract["budget"]
    direction = {"maximize": "to maximise", "minimize": "to minimise"}[contract["score"]["direction"]]
    lines = [
        "CONTRACT IN PLAIN WORDS",
        f"Problem:     {_text(info, contract, 'question')}",
        f"Design:      {_text(info, contract, 'design')}",
        f"Reward:      {_text(info, contract, 'reward')} The goal is {direction} it.",
        f"Constraints: {json.dumps(contract['constraints']) if contract['constraints'] else 'none beyond the design format'}",
        f"Target:      {_value(contract['target'], info['unit'])}. Reaching it does not end the campaign.",
        f"Verifier:    {contract['verifier']['name']} (exact; an independent checker must agree before anything is certified)",
        f"Budget:      {budget['wall_seconds']} seconds of real time from the moment the campaign is created, "
        f"{budget['cpu_count']} CPUs, {budget['gpu_count']} GPUs",
    ]
    return "\n".join(lines)


def brief(family, contract, notes=""):
    """The brief Marvin reads: the family's own text with the contract's values, then the mathematician's notes."""
    info = _family(family)
    d = contract["design_type"]
    size = f", {d['count']} " + ("points in the unit square" if family == "heilbronn-square" else "objects") if "count" in d else ""
    title = {"heilbronn-square": "Heilbronn's triangle problem", "unit-cube-packing": "Equal spheres in the unit cube"}.get(
        family, info.get("title", family))
    parts = [
        f"# Brief: {title}{size}",
        f"**Question.** {_text(info, contract, 'question')}",
        f"**Design.** {_text(info, contract, 'design')}",
        f"**Reward.** {_text(info, contract, 'reward')}",
        f"**Verifier.** `{contract['verifier']['name']}`, with an independent checker.",
        f"**Target.** {_value(contract['target'], info['unit'])}, as confirmed by the mathematician. "
        "Reaching a published value would match the literature; it would not be a discovery. Every stage runs whether or not the target is met.",
        f"**What counts as new.** {info['new']}",
        f"**Prior knowledge.** {info['prior']}",
        "**Budget.** As in the contract.",
    ]
    if notes.strip():
        parts.append("**Notes from the mathematician.**\n\n" + notes.strip())
    return "\n\n".join(parts) + "\n"


def main(argv):
    parser = argparse.ArgumentParser(prog="agenticdd contract", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("families", help="list the problems a contract can be written for")
    make = sub.add_parser("new", help="write a contract and print it in plain words")
    make.add_argument("--family", required=True)
    make.add_argument("--count", type=int)
    make.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="further parameters of an own problem")
    make.add_argument("--target", type=int)
    make.add_argument("--wall", type=int, required=True, help="seconds of real time")
    make.add_argument("--cpus", type=int, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--brief-out", type=Path)
    make.add_argument("--notes", default="", help="the mathematician's own notes, added to the brief")
    a = parser.parse_args(argv)
    if a.action == "families":
        for name, kind in sorted(families().items()):
            print(f"{name}  ({kind})")
        return 0
    params = {} if a.count is None else {"count": a.count}
    for item in a.set:
        key, _, value = item.partition("=")
        params[key] = json.loads(value) if value[:1] in "-0123456789[{\"tf" else value
    try:
        text = new(a.family, params, target=a.target, wall=a.wall, cpus=a.cpus, out=a.out)
        if a.brief_out:
            a.brief_out.write_text(brief(a.family, json.loads(a.out.read_text()), a.notes))
    except ValueError as error:
        parser.exit(2, f"agenticdd contract: {error}\n")
    print(text)
    print(f"\nWritten: {a.out}" + (f" and {a.brief_out}" if a.brief_out else ""))
    print("Show the plain-word contract to the mathematician. Create the campaign only after an explicit yes.")
    return 0
