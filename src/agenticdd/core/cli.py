"""Public CLI and Marvin tools for protocol 4, sharing one numerical dispatcher."""

import argparse
import json
from pathlib import Path

from agenticdd.llm import host
from agenticdd.llm.provider import add_run_arguments, get_client

from agenticdd.cli import ACTION_FIELDS, schema
from agenticdd.core import deadline, runtime


def read(path):
    return json.loads(Path(path).read_bytes())


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False))


def tools_for(root):
    rev = {"expected_revision": {"type": "integer", "minimum": 0}}
    advice = {**rev, "action": {"enum": ["fit", "refit", "trial", "live"]}}
    base = [
        schema(
            "inspect_discovery", "Inspect stage, actions, resource limits and evidence"
        ),
        schema(
            "read_yields",
            "Read measured stage and recipe outcomes without allocating work",
        ),
        schema(
            "preview_discovery",
            "Validate a stage request and inspect the effective settings",
            ACTION_FIELDS,
            ("action", "expected_revision"),
        ),
        schema(
            "advance_discovery",
            "Execute one host-validated stage or block",
            ACTION_FIELDS,
            ("action", "expected_revision"),
        ),
        schema(
            "suggest_discovery_recipe",
            "Use SMAC3 on actual trial evidence",
            advice,
            tuple(advice),
        ),
        schema(
            "read_certificate",
            "Independently replay a public witness",
            {"index": {"type": "integer", "minimum": 0}},
            ("index",),
        ),
    ]

    if runtime.inspect(root)["protocol"] == 6:
        from agenticdd.marvin import tools

        cert = next(tool for tool in base if tool["name"] == "read_certificate")
        cert["description"] = "Read the independent check recorded at certification."
        return base + tools.tools_for(root)
    return base


def handlers(root):
    base = {
        "inspect_discovery": lambda: runtime.inspect(root),
        "read_yields": lambda: runtime.read_yields(root),
        "preview_discovery": lambda action,
        expected_revision,
        settings=None: runtime.preview(root, action, settings or {}, expected_revision),
        "advance_discovery": lambda action,
        expected_revision,
        settings=None: deadline.advance(
            root, action, settings or {}, expected_revision
        ),
        "suggest_discovery_recipe": lambda action, expected_revision: runtime.advice(
            root, action, expected_revision
        ),
        "read_certificate": lambda index: runtime.verify(root, index),
    }
    if runtime.inspect(root)["protocol"] == 6:
        from agenticdd.marvin import tools
        from agenticdd.marvin.session import public_summary
        from agenticdd.marvin.prompt import bounded

        base["read_yields"] = lambda: tools.read_yields(root)
        base["inspect_discovery"] = lambda: public_summary(runtime.inspect(root))
        base["advance_discovery"] = (
            lambda action, expected_revision, settings=None: public_summary(
                deadline.advance(root, action, settings or {}, expected_revision)
            )
        )
        base["read_certificate"] = lambda index: tools.read_certificate(root, index)
        base.update(tools.handlers(root))

        def wrap(fn):
            return lambda **args: bounded(fn(**args))

        return {name: wrap(fn) for name, fn in base.items()}
    return base


def create(argv):
    from agenticdd.cli import create_marvin

    return create_marvin(argv, require_v4=True)


def create_campaign(args, contract, parser):
    if any(
        (args.campaign / n).exists()
        for n in ("host", runtime.DATABASE, "discovery.sqlite3", "campaign.json")
    ):
        parser.error("choose an unused campaign directory")
    data = read(args.data) if args.data else []
    if not isinstance(data, list) or not all(isinstance(obj, dict) for obj in data):
        raise ValueError("prior data must be a list of mathematical objects")
    tutorial, floors_file = getattr(args, "tutorial", False), getattr(args, "floors", None)
    if (args.brief or args.rehearsal or tutorial or floors_file) and contract["discovery_protocol"] != 6:
        parser.error("--brief, --rehearsal, --tutorial and --floors require an AgenticDD v1 contract")
    if floors_file and tutorial:
        parser.error("--floors cannot be combined with --tutorial")
    from agenticdd.marvin import floor_profiles

    floors = ("tutorial" if tutorial
              else str(floors_file) if floors_file and str(floors_file) in floor_profiles.NAMED
              else read(floors_file) if floors_file else None)
    brief = args.brief.read_bytes().decode("utf-8") if args.brief else None
    state = runtime.create(
        args.campaign,
        contract,
        admission=read(args.admission) if args.admission else None,
        development=args.development,
        brief=brief,
        mode="rehearsal"
        if args.rehearsal
        else "qualification"
        if args.qualification or tutorial
        else "discovery",
        floors=floors,
        open_ended=getattr(args, "open_ended", False),
        driver="deterministic" if args.no_llm else "marvin",
        seed=0 if args.seed is None else args.seed,
        device=args.device,
        prior=data,
        calibration_from=args.calibration_from,
    )
    if args.model:
        if contract["discovery_protocol"] == 6:
            from agenticdd.marvin import prompt

            system, _ = prompt.load(
                prompt.checked(args.campaign, state["prompt_receipt"], "MARVIN.md")
            )

        else:
            system = Path(__file__).with_name("MARVIN.md").read_text().rstrip()
        opening = json.dumps(contract)
        if args.rehearsal:
            budget = contract["budget"]
            opening += (
                f"\n\nAgenticDD is running a development rehearsal with a {budget['wall_seconds']}-second "
                f"campaign budget, {budget['cpu_count']} CPUs and {budget['gpu_count']} GPUs. "
                "The executable contract and rehearsal floors govern this session. "
                "A qualified result records completion of the rehearsal. Certification is disabled."
            )
        elif floors is not None:
            opening += (
                "\n\nThis is a development campaign under "
                + ("the tutorial floors" if tutorial else "floors supplied by the operator")
                + ", which are lower than the registered floors. The floors you read from the host govern this "
                "session. Every gate applies as usual. State the set of floors in your report."
            )
        if brief is not None:
            opening += "\n\n" + brief
        state["host"] = host.create_session(
            args.campaign / "host",
            user_prompt=opening,
            system_prompt=system,
            marvin_protocol=6 if contract["discovery_protocol"] == 6 else None,
            model=args.model,
            provider=args.provider,
            max_steps=args.max_steps,
            transport="provider" if args.provider else "external_host",
            tools=tools_for(args.campaign),
        )
    emit(state)


def _repeat_screen(root, summary):
    """A restart must respect an already settled screen at the current settings."""
    if not summary["results"].get("screen", {}).get("complete"):
        return False
    with runtime._connect(root) as db:
        state = runtime._read(db)
        if state["revision"] != summary["revision"]:
            raise ValueError("stale campaign revision")
        for event in reversed(state["history"]):
            if event["action"] == "screen":
                previous = event.get("settings")
                if previous is None:
                    return state.get("launch_recipe") is None
                from agenticdd.core import flow

                return previous == flow.defaults("screen", state, runtime._task(state))
    return False


def _deterministic(root, until=None):
    """Drive a campaign with the defaults and no model. ``until(state)`` stops it early (used by tests)."""
    while True:
        summary = runtime.inspect(root)
        choices = summary["actions"]
        if not choices or (until is not None and until(summary)):
            return summary
        action = choices[0]
        if action == "capture_verdict":
            return summary
        if summary["phase"] == "escalate":
            action = "fit"
        cfg = {}
        if action in ("fit", "refit", "trial", "live"):
            suggestion = runtime.advice(root, action, summary["revision"])
            cfg = dict(suggestion["settings"])
            if summary["phase"] == "escalate":
                # Select a genuinely different admissible architecture for the next fit.
                fits = [summary["results"].get(k, {}) for k in ("fit", "refit")]
                current = max(fits, key=lambda r: r.get("revision", -1))
                cfg["depth"] = min(24, current.get("settings", cfg)["depth"] + 1)
                if cfg["depth"] == current.get("settings", {}).get("depth"):
                    cfg["width"] *= 2
            if summary["protocol"] == 6 and summary["phase"] != "escalate":
                cfg = {"advice_id": suggestion["advice_id"]}
            if action == "live" and summary["protocol"] != 6:
                evidence = summary["results"]["group_probe"]["settings"]
                cfg.update({k: evidence[k] for k in ("radius", "groups", "children")})
        if action == "learnability" and summary["results"].get("learnability", {}).get(
            "warning"
        ):
            cfg["reason"] = (
                "Finite score probe is inconclusive; evaluate the generative reward law independently."
            )
        if action == "capture":
            screen = summary["results"]["screen"]
            if summary["protocol"] != 6 and screen["inactive"]:
                summary = runtime.inspect(root)
                try:
                    runtime.preview(
                        root,
                        "capture",
                        {"exception_reason": "Test plausible reward equivalence once."},
                        summary["revision"],
                    )
                    cfg["exception_reason"] = "Test plausible reward equivalence once."
                except ValueError:
                    action = "refit"
                    cfg = runtime.advice(root, action, summary["revision"])["settings"]
        if (
            summary["protocol"] == 6
            and action == "screen"
            and _repeat_screen(root, summary)
        ):
            settled = summary
        else:
            settled = deadline.advance(root, action, cfg, summary["revision"])
        stop_reason = None
        if settled["protocol"] == 6:
            if action in ("group_probe", "screen") and settled["phase"] == action:
                stop_reason = "unchanged_" + action
            elif (
                action == "capture"
                and settled["phase"] != "capture_verdict"
                and settled["results"].get("capture", {}).get("decision")
                == "inconclusive"
            ):
                stop_reason = (
                    settled["results"]["capture"].get("reason")
                    or "inconclusive_capture"
                )
        if stop_reason:
            # A deterministic driver would use the same settings on its next turn.
            with runtime._writer(root), runtime._connect(root, write=True) as db:
                state = runtime._read(db)
                if state["revision"] != settled["revision"]:
                    continue
                from agenticdd.marvin import figures, tools
                import time

                state.update(
                    phase="budget_review", stop_reason=stop_reason, ended=time.time()
                )
                tools.record(db, state, "driver_stop", dict(reason=stop_reason))
            deadline.finalize(root)
            figures.ensure(root)
            return runtime.inspect(root)


def _close_by_report(root):
    """Marvin ended an open-ended rehearsal with its report: close the campaign and draw the final figures."""
    import time

    from agenticdd.marvin import figures, tools

    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if state["phase"] in runtime.TERMINAL:
            return
        state.update(phase="qualified", stop_reason="marvin_report", ended=time.time())
        tools.record(db, state, "marvin_report", dict(reason="marvin_report", live_iterations=state["live_iterations"]))
    deadline.finalize(root)
    figures.ensure(root)


def _visible_report(path, result, receipt):
    """Keep Marvin's text and show a backend appendix only for its validated figure set."""
    message = result["final_message"]
    if "\n\n" not in message or not result.get("trace_head"):
        return message
    with host._lock(path, read_only=True):
        _, events = host._load(path, torn={})
    if events[-1]["sha256"] != result["trace_head"]:
        raise ValueError("The session changed while reading the report. Retry status.")
    # Match the exact suffix recorded by the backend, even if Marvin wrote similar prose.
    opening = next((e for e in reversed(events) if e["kind"] == "user"
                    and e.get("opening_stage") == "report" and "host_report_appendix" in e), None)
    if not opening:
        return message
    # The opening can omit the JSON receipt for space. Read the backend's
    # declarations in order, stopping before any free-text verdict reasons.
    prefix, capture, tail = opening["content"].partition("\n\nThe backend appends `")
    _, sweep, sweep_tail = prefix.partition("\n\nAgenticDD recorded the full radius sweep in `")
    recorded = {}
    if sweep:
        recorded["radius_sweep"] = sweep_tail.partition("`")[0]
    if capture:
        recorded["capture_evidence"] = tail.partition("`")[0]
    if recorded and all(receipt.get(key) == path for key, path in recorded.items()):
        return message
    return message.removesuffix("\n\n" + opening["host_report_appendix"])


def session(
    root,
    op,
    *,
    packet=None,
    message=None,
    base_url=None,
    context_window=None,
    completion_reserve=0,
):
    root = Path(root)
    if op == "steer" and runtime.inspect(root)["protocol"] == 6:
        from agenticdd.marvin.tools import steer

        answer = steer(root, message)
        if not (root / "host").is_dir():
            return answer or runtime.inspect(root)
    if op == "inspect":
        return runtime.inspect(root)
    if not (root / "host").is_dir():
        if op == "run":
            return _deterministic(root)
        if op == "status":
            return runtime.inspect(root)
        raise ValueError("no Marvin attached to the deterministic campaign")
    path = root / "host"

    reply = read(packet) if op == "respond" else None

    def _campaign():
        with runtime._connect(root) as db:
            return runtime._read(db)

    def closing_report():
        """An open-ended rehearsal past its minimum is ended by Marvin's report (see lifecycle.report_closes)."""
        from agenticdd.marvin import lifecycle

        answer = (reply or {}).get("response") or {}
        return not answer.get("tool_calls") and lifecycle.report_closes(_campaign(), answer.get("content"))

    def ready():
        return runtime.inspect(root)["phase"] in runtime.TERMINAL or closing_report()

    if op == "request":
        return host.request_turn(path)
    if op == "status":
        result = host.status(path)
        if _campaign()["contract"]["discovery_protocol"] == 6:
            snapshot = runtime.inspect(root)
            if warning := snapshot.get("report_warning"):
                result.pop("final_message", None)
                result["report_warning"] = warning
                if "exact" in snapshot:
                    from agenticdd.core.exact import public_summary

                    result["exact"] = public_summary(snapshot["exact"])
            elif result.get("final_message"):
                result["final_message"] = _visible_report(path, result, snapshot.get("report_figures") or {})
        return result
    if op == "respond":
        state = _campaign()
        answer = reply.get("response") or {}
        if (state.get("open_ended") and state["phase"] not in runtime.TERMINAL and not answer.get("tool_calls")
                and not closing_report()):
            raise ValueError(
                "The campaign is still open and a reply without a tool call changes nothing. Continue with a tool "
                "call. To end the campaign after the FlowTTD minimum, reply without tool calls and begin the text "
                "with FINAL REPORT."
            )
        ended_by_report = closing_report() and state["phase"] not in runtime.TERMINAL
        outcome = host.submit_turn(
            path,
            request_id=reply["request_id"],
            response=reply["response"],
            provenance=reply.get("provenance"),
            handlers=handlers(root),
            report_ready=ready,
        )
        if ended_by_report:
            # The host accepted the reply as the end of the search. The campaign closes now, so that the report
            # stage that follows sees a finished campaign and its final figures, as after any other end.
            _close_by_report(root)
        return outcome
    if op == "steer":
        return host.steer(path, message)
    if op == "run":
        manifest = read(path / "session.json")
        if not manifest.get("provider"):
            raise ValueError("external marvin uses request/respond")
        from agenticdd.marvin import session as v6_session

        def keep_going():
            """What the host answers when the model replies in text while the campaign is still open."""
            state = runtime.inspect(root)
            if state["phase"] in runtime.TERMINAL:
                return None
            return (
                f"The campaign has not ended (stage {state['phase']}, permitted actions {state['actions']}). "
                "A reply without a tool call changes nothing and is not a report. Continue with a tool call: "
                "inspect_discovery shows the state, preview_discovery prices an action and advance_discovery runs it. "
                "To put a question to the mathematician, use ask_mathematician."
            )

        def dispatch():
            return host.run_provider(
                path,
                get_client(manifest["provider"], manifest["model"], base_url=base_url),
                handlers(root),
                report_ready=ready,
                recovery_instruction=keep_going,
                context_summary=lambda: handlers(root)["inspect_discovery"](),
                context_window=context_window,
                completion_reserve=completion_reserve,
            )

        while True:
            try:
                return dispatch()
            except v6_session.Paused:
                decision = v6_session.wait_for_operator(root)
                if decision and decision.get("paused"):
                    return {"status": "awaiting_mathematician", "pause": decision}
                if decision and decision.get("default_applied"):
                    host.steer(
                        path,
                        "The contract timeout applied the default. "
                        + json.dumps(decision),
                    )
    raise ValueError("unsupported operation")


def operate(argv):
    cmd = argparse.ArgumentParser(prog="agenticdd discovery")
    sub = cmd.add_subparsers(dest="op", required=True)
    for name in (
        "inspect",
        "status",
        "request",
        "read-yields",
        "evidence",
        "recover",
        "verify",
        "preview",
        "step",
        "respond",
        "steer",
        "run",
        "waive",
        "suggest",
        "iterations",
    ):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        if name in ("preview", "step", "suggest"):
            p.add_argument("action")
        if name in ("preview", "step"):
            p.add_argument("--settings", type=json.loads, default={})
        if name in ("preview", "step", "recover", "waive", "suggest"):
            p.add_argument("--revision", type=int, required=True)
        if name == "waive":
            p.add_argument("--payload", type=Path, required=True)
            p.add_argument("--signature", type=Path, required=True)
        if name == "iterations":
            p.add_argument("--stage", choices=("live", "trial"), default="live")
            p.add_argument("--offset", type=int, default=0)
            p.add_argument("--limit", type=int, default=50)
        if name == "verify":
            p.add_argument("index", type=int)
        if name == "respond":
            p.add_argument("packet", type=Path)
        if name == "steer":
            p.add_argument("message")
        if name == "run":
            add_run_arguments(p)
    a = cmd.parse_args(argv)
    if a.op in ("preview", "step"):
        out = (runtime.preview if a.op == "preview" else deadline.advance)(
            a.root, a.action, a.settings, a.revision
        )
    elif a.op == "iterations":
        with runtime._connect(a.root) as db:
            out = runtime.ledger.iteration_page(db, a.stage, a.offset, a.limit)
    elif a.op == "waive":
        out = runtime.waive(
            a.root, read(a.payload), a.signature.read_text(), a.revision
        )
    elif a.op == "recover":
        out = runtime.recover(a.root, a.revision)
    elif a.op == "suggest":
        out = runtime.advice(a.root, a.action, a.revision)
    elif a.op == "verify":
        out = runtime.verify(a.root, a.index)
    elif a.op == "evidence":
        out = runtime.inspect(a.root)["public_certificates"]
    elif a.op == "read-yields":
        out = runtime.read_yields(a.root)
    else:
        out = session(
            a.root,
            a.op,
            **{k: v for k, v in vars(a).items() if k not in ("root", "op")},
        )
    emit(out)
