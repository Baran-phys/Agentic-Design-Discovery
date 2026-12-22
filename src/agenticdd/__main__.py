"""Command line: create and operate discovery campaigns.

    create ROOT --contract FILE [options]      create a campaign from a contract
    COMMAND ROOT [options]                     operate a campaign (inspect, run, request, respond, ...)
    contract families | new [options]          write a contract and show it in plain words (no campaign yet)
    problem new | check | freeze NAME          set up a problem of your own, with its exact verifier
    archive pack | verify | restore            transport a settled protocol 6 database
    doctor                                     is this Python environment ready, and where are its commands
    discovery admit|move-trial|... [options]   package admission and the other discovery commands
"""
import argparse
import json
import sys
from pathlib import Path

LEDGER = "agenticdd.sqlite3"
EARLIER_LEDGERS = ("discovery.sqlite3", "recipe-study.json", "move-trial.sqlite3")
SESSION_COMMANDS = ("request", "respond", "run", "steer", "status", "inspect")
USAGE = __doc__.strip()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["create"] and any(x == "--contract" or x.startswith("--contract=") for x in args[1:]):
        from agenticdd.cli import create_marvin
        return create_marvin(args[1:])
    if args[:1] == ["archive"]:
        from agenticdd.archive_cli import main as archive_main
        return archive_main(args[1:])
    if args[:1] == ["contract"]:
        from agenticdd.contract_new import main as contract_main
        return contract_main(args[1:])
    if args[:1] == ["doctor"]:
        from agenticdd.doctor import main as doctor_main
        return doctor_main(args[1:])
    if args[:1] == ["problem"]:
        from agenticdd.problem_tools import main as problem_main
        return problem_main(args[1:])
    entry = args[1:] if args[:1] == ["discovery"] else args
    if len(entry) >= 2 and (Path(entry[1]) / LEDGER).is_file():
        from agenticdd.core.cli import operate
        return operate(entry)
    if args[:1] == ["discovery"]:
        from agenticdd.cli import main as discovery_main
        return discovery_main(args[1:])
    if args[:1] and args[0] in SESSION_COMMANDS:
        from agenticdd.llm.provider import add_run_arguments
        parser = argparse.ArgumentParser(prog="agenticdd")
        sub = parser.add_subparsers(dest="action", required=True)
        for op in SESSION_COMMANDS:
            part = sub.add_parser(op)
            part.add_argument("campaign", type=Path)
            if op == "respond":
                part.add_argument("packet", type=Path)
            if op == "steer":
                part.add_argument("message")
            if op == "run":
                add_run_arguments(part)
        a = parser.parse_args(args)
        root = a.campaign.resolve()
        if not any((root / name).is_file() for name in EARLIER_LEDGERS):
            parser.error(f"{root} is not a campaign folder")
        from agenticdd.cli import session_command
        out = session_command(root, a.action, packet=getattr(a, "packet", None), message=getattr(a, "message", None),
                              base_url=getattr(a, "base_url", None), context_window=getattr(a, "context_window", None),
                              completion_reserve=getattr(a, "completion_reserve", 0))
        print(json.dumps(out, allow_nan=False, sort_keys=True))
        return None
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
