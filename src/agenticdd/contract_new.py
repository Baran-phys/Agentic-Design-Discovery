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


def new(family, params, *, target=None, wall, cpus, out, gpus=0, ledger_storage=None):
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
    if info.get("fast_reward") is True:
        from agenticdd.core import exact

        seconds = info.get("median_seconds_per_exact_check")
        if seconds is not None:
            contract["verifier"]["median_seconds_per_exact_check"] = seconds
            contract["verifier"]["final_check_capacity"] = exact.timing(contract)["capacity"]
    if ledger_storage is not None:
        contract["ledger_storage"] = ledger_storage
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


def verifier_words(info, contract=None):
    """Read declarations from the family, independently of the verifier name."""
    fast, numerical = info.get("fast_reward") is True, info.get("numerical") is True
    plain = ("(NUMERICAL: floating point, rounded; a second computation must agree up to the declared tolerance; nothing is certified)"
             if numerical else "(exact; an independent checker must agree before anything is certified)")
    marvin = (" The reward is numerical (floating point, rounded): report every value as computed, never as certified or exact."
              if numerical else "")
    if fast:
        plain = "(FAST) The search uses a cautious fast reward. Report only confirmed designs." + (
            " " + plain if numerical else "")
        marvin = (" The search uses a fast reward. Report the highest independently checked value among "
                  "confirmed designs and its fast reward. State how many were refuted and whether checks remain." + marvin)
        if contract:
            count = contract["verifier"].get("final_check_capacity")
            detail = (f" The reserve initially covers {count} checks at the measured speed." if count is not None
                      else " The first timed check determines how many final checks fit in the reserve.")
            detail += (" The current capacity uses the larger of the initial estimate and the median of completed"
                       " checks. It can fall below five during search. Report any checks still owed.")
            plain += detail
            marvin += detail
    return plain, marvin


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
        f"Verifier:    {contract['verifier']['name']} " + verifier_words(info, contract)[0],
        f"Budget:      {budget['wall_seconds']} seconds of real time from the moment the campaign is created, "
        f"{budget['cpu_count']} CPUs, {budget['gpu_count']} GPUs",
    ]
    if "ledger_storage" in contract:
        lines.append(f"Ledger:     {contract['ledger_storage']} for this campaign")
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
        f"**Verifier.** `{contract['verifier']['name']}`, with an independent checker."
        + verifier_words(info, contract)[1],
        f"**Target.** {_value(contract['target'], info['unit'])}, as confirmed by the mathematician. "
        "Reaching a published value would match the literature; it would not be a discovery. Every stage runs whether or not the target is met.",
        f"**What counts as new.** {info['new']}",
        f"**Prior knowledge.** {info['prior']}",
        "**Budget.** As in the contract.",
    ]
    if "ledger_storage" in contract:
        parts.append(f"**Ledger storage.** The contract fixes `{contract['ledger_storage']}` for this campaign.")
    if notes.strip():
        parts.append("**Notes from the mathematician.**\n\n" + notes.strip())
    return "\n\n".join(parts) + "\n"


# One measured campaign with a coding agent as Marvin took 26 minutes where the engine alone needs about 10:
# some 16 minutes of thinking, own programs and further capture panels. The margin is that, rounded up.
THINKING_SECONDS = 1200
SWEEP_FACTOR, CAPTURE_PER_SWEEP, SAFETY = 1.9, 0.8, 1.25


SHARES = {"data_share_default": 0.45, "sampling_share_max": 0.06, "capture_share": 0.05}


def clock_need(quote, cpus, shares):
    """How long the clock must be, from the pilot's quote and the stages' shares of the clock.

    Every stage may use only its share. Three corrections to the pilot's price, each from measurement:
    - The data stage is serial: workers propose in parallel, but one process verifies and records one design at
      a time. The quote divides it by the number of CPUs; the division is undone here (measured with 2 CPUs:
      499 s against a quote of 234 s on Heilbronn, 519 against 324 on a graph, 106 against 74 on a permutation).
    - The radius sweep takes about 1.9 times its price and one capture panel 0.6 to 0.8 times the sweep.
    - The pilot's timing varies between runs, hence the factor 1.25.
    """
    import math

    data = quote.get("source_seconds", 0.0) * max(1, cpus)
    sweep = SWEEP_FACTOR * quote["screen_seconds"]
    panel = CAPTURE_PER_SWEEP * sweep
    if "capture_cost_ratio" in quote:
        # Extrapolate the measured single-child cost to include both diagnostics.
        panel = max(panel * quote["capture_cost_ratio"], quote["planned_capture_seconds"])
    stages = SAFETY * max(data / shares["data_share_default"], sweep / shares["sampling_share_max"],
                          panel / shares["capture_share"])
    engine = quote["suggested_wall_seconds"] - quote.get("source_seconds", 0.0) + data
    needed = math.ceil(max(engine, stages))
    return dict(data_seconds=data, sweep_seconds=sweep, stage_seconds=stages, engine_seconds=math.ceil(engine),
                needed_seconds=needed, comfortable_seconds=max(needed, SAFETY * engine + THINKING_SECONDS))


def clock(contract_path):
    """Compare the contract's clock with what the host's own pilot estimates on this machine.

    A scratch campaign (tutorial floors, no model) runs the first two stages, prior and pilot. The pilot times
    one verification, one fit update and one sample here and prices every later stage at its floor.
    Returns the estimate, a verdict (enough, tight, too_short, unknown) and a text in plain words.
    The contract file is not changed.
    """
    import math
    import subprocess
    import sys
    import tempfile

    contract = json.loads(Path(contract_path).read_text())
    wall, cpus = contract["budget"]["wall_seconds"], contract["budget"]["cpu_count"]
    head = f"CLOCK CHECK (the host's pilot on this machine, {cpus} CPUs, tutorial floors)"
    with tempfile.TemporaryDirectory(prefix="agenticdd-clock-") as scratch:
        scratch = Path(scratch)
        # A long clock for the scratch campaign, so that its pilot is not itself cut short.
        probe = {**contract, "budget": {**contract["budget"], "wall_seconds": max(wall, 14400)}}
        (scratch / "contract.json").write_text(json.dumps(probe))
        cli = [sys.executable, "-m", "agenticdd"]

        def call(*words):
            done = subprocess.run([*cli, *words], capture_output=True, text=True)
            try:
                return json.loads(done.stdout)
            except ValueError:
                return {"error": (done.stderr or done.stdout)[-800:]}

        state = call("create", str(scratch / "c"), "--contract", str(scratch / "contract.json"), "--rehearsal", "--floors",
                     "tutorial", "--development", "--no-llm", "--seed", "1")
        for action in ("prior", "pilot"):
            if "error" not in state:
                state = call("step", str(scratch / "c"), action, "--revision", str(state["revision"]))
                state = call("inspect", str(scratch / "c")) if "error" not in state else state
    pilot = state.get("results", {}).get("pilot", {}) if "error" not in state else {}
    quote = pilot.get("feasibility") or {}
    priced = quote.get("suggested_wall_seconds")
    if not priced or not quote.get("screen_seconds"):
        reason = state.get("error") or pilot.get("reason") or quote.get("status") or "no estimate"
        return dict(needed_seconds=None, recommended_seconds=None, verdict="unknown",
                    text=f"{head}\nThe pilot gave no estimate ({reason}). The clock of the contract was not checked.")
    floors = state.get("floors", {})
    shares = {name: (floors.get("budget." + name) or {}).get("bound") or default for name, default in SHARES.items()}
    need = clock_need(quote, cpus, shares)
    priced, stages, needed, comfortable = need["engine_seconds"], need["stage_seconds"], need["needed_seconds"], need["comfortable_seconds"]
    recommended = max(1800, math.ceil(comfortable / 300) * 300)
    share = lambda name, default=None: shares[name]
    lines = [head,
             f"Engine alone:  about {priced} seconds for this problem at the floors (data, fit, sampling, capture, FlowTTD).",
             f"Stage shares:  the data stage may use {share('data_share_default'):.0%} of the clock, the radius sweep "
             f"{share('sampling_share_max'):.0%} and a capture panel {share('capture_share'):.0%}; for them the clock must be "
             f"at least about {math.ceil(stages)} seconds. The data stage needs about {math.ceil(need['data_seconds'])} seconds; "
             "it verifies and records one design at a time, so more CPUs or a GPU do not shorten it, and a campaign "
             "folder on a network or parallel file system makes it several times slower than this check measures.",
             f"The contract:  {wall} seconds. The clock is real time and also runs while Marvin thinks "
             "(15 to 20 minutes in a measured campaign). Every stage may use only its share of the clock."]
    if wall < needed:
        verdict = "too_short"
        lines.append("TOO SHORT: with this clock a stage would run out of its share of the time and the campaign would end there. "
                     f"Write the contract again with --wall {recommended}.")
    elif wall < comfortable:
        verdict = "tight"
        lines.append(f"TIGHT: the engine fits, but little time is left for Marvin's thinking. Recommended: --wall {recommended}.")
    else:
        verdict = "enough"
        lines.append("The clock is long enough.")
    return dict(needed_seconds=needed, recommended_seconds=recommended, verdict=verdict, text="\n".join(lines))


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
    make.add_argument("--ledger-storage", choices=["compact-v1"], help="opt into compact protocol 6 storage")
    make.add_argument("--notes", default="", help="the mathematician's own notes, added to the brief")
    make.add_argument("--no-clock-check", action="store_true", help="do not run the pilot that checks the clock")
    check = sub.add_parser("clock", help="check a contract's clock against the host's pilot on this machine")
    check.add_argument("contract", type=Path)
    a = parser.parse_args(argv)
    if a.action == "families":
        for name, kind in sorted(families().items()):
            print(f"{name}  ({kind})")
        return 0
    if a.action == "clock":
        print(clock(a.contract)["text"])
        return 0
    params = {} if a.count is None else {"count": a.count}
    for item in a.set:
        key, _, value = item.partition("=")
        params[key] = json.loads(value) if value[:1] in "-0123456789[{\"tf" else value
    try:
        text = new(a.family, params, target=a.target, wall=a.wall, cpus=a.cpus, out=a.out,
                   ledger_storage=a.ledger_storage)
        if a.brief_out:
            a.brief_out.write_text(brief(a.family, json.loads(a.out.read_text()), a.notes))
    except ValueError as error:
        parser.exit(2, f"agenticdd contract: {error}\n")
    print(text)
    print(f"\nWritten: {a.out}" + (f" and {a.brief_out}" if a.brief_out else ""))
    checked = None if a.no_clock_check else clock(a.out)
    if checked:
        print("\n" + checked["text"])
    if checked and checked["verdict"] in ("too_short", "tight"):
        print("Run this command again with the recommended --wall, then show that contract to the mathematician.")
    else:
        print("Show the plain-word contract to the mathematician. Create the campaign only after an explicit yes.")
    return 0
