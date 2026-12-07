#!/usr/bin/env python3
"""Regenerate the protocol-six reference from real Marvin calls and the registered policy.

Run with --check for regeneration without writing. --refresh-fixture explicitly replaces
the historical example receipts, including their measured runtimes. Normal rebuilds run
the local calls again, compare nonvolatile fields, and print the retained exact replies.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
# ruff: noqa: E402 -- run against this checkout from a clean source tree.
from agenticdd import move_program
from agenticdd.core import artifacts, cli, runtime
from agenticdd.marvin import prompt, session, tools

REFERENCE = prompt.ROOT / "FLOWTTD_REFERENCE.md"
FIXTURE = ROOT / "scripts" / "fixtures" / "protocol6-reference.json"
MARKERS = re.compile(r"^<!-- generated:([\w-]+) -->.*?<!-- /generated -->", re.M | re.S)


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def brief(order, target):
    return dict(
        discovery_protocol=6,
        design_type=dict(name="sign-determinant", order=order, equivalence="labelled"),
        verifier={"name": "integer-sign-determinant-v1"},
        score={
            "name": "absolute_determinant",
            "direction": "maximize",
            "invalid": -1,
            "bounds": [-1, 100000],
        },
        target=target,
        constraints={"sign_entries": True},
        budget={"wall_seconds": 3600, "cpu_count": 1, "gpu_count": 0},
    )


class Campaign:
    def __init__(self, path, contract, calls):
        self.path, self.calls = path, calls
        runtime.create(path, contract, development=True, mode="qualification", seed=0)
        self.registry = cli.tools_for(path)
        self.handlers = cli.handlers(path)

    def call(self, group, label, name, **args):
        try:
            content = compact(self.handlers[name](**args))
        except (ValueError, RuntimeError, TimeoutError) as error:
            content = f"[error] {type(error).__name__}: {error}"
        receipt, _, _ = session.tool_receipt(content, name, args, [], 2000, 3)
        response = json.loads(receipt)
        self.calls.append(
            dict(
                campaign=self.path.name,
                section=group,
                label=label,
                tool=name,
                arguments=args,
                response=response,
            )
        )
        return response

    def stage(self, section, label, action, settings=None, *, preview=False):
        revision = runtime.inspect(self.path)["revision"]
        return self.call(
            section,
            label,
            "preview_discovery" if preview else "advance_discovery",
            action=action,
            settings=settings or {},
            expected_revision=revision,
        )


def collect(directory):
    calls = []
    contracts = {"census": brief(2, 2), "calibration": brief(5, 1000)}
    a = Campaign(directory / "census", contracts["census"], calls)
    singular = {"matrix": [[1, 1], [1, 1]]}
    a.call("opening", "Read the initial state", "inspect_discovery")
    # The reference read uses a static prose section so the example does not quote itself.
    a.call("opening", "Read the glossary", "read_reference", section="B18")
    a.stage("opening", "Price the optional prior import", "prior", preview=True)
    a.call(
        "designs",
        "Score two equal rows",
        "evaluate_design",
        object=singular,
        reason="Equal rows should be singular.",
    )
    a.call(
        "designs",
        "Stage this design for comparison",
        "propose_design",
        object=singular,
        reason="Use equal rows as a singular baseline.",
        source="pattern",
    )
    a.call(
        "designs",
        "Inspect its public representative",
        "read_buffer",
        sort="reward",
        offset=0,
        limit=1,
    )
    a.call(
        "designs",
        "Probe before a model is fitted",
        "ask_flow",
        parent=singular,
        radius=0.1,
    )
    a.call("designs", "Read the public object format", "read_problem", section="object")
    analysis = a.call(
        "designs",
        "Compute the number of exposed design rows",
        "analyze",
        code='import json\nwith open("buffer.json") as f: rows = json.load(f)\nprint(len(rows))',
        reason="Measure the size of the public buffer.",
    )
    if not analysis.get("ok") or analysis.get("output", "").strip() != "1":
        raise ValueError(
            f"Analysis of the one-row public fixture failed: {compact(analysis)}"
        )
    a.call(
        "designs",
        "Pause for a decision",
        "ask_mathematician",
        question="Keep the census target?",
        evidence="The planned census has sixteen labelled matrices.",
        default_if_no_answer="Keep the target.",
    )
    tools.steer(a.path, "Keep the target.")
    a.call(
        "designs",
        "Inspect the recorded answer",
        "read_history",
        stage="ask_mathematician",
        offset=1,
        limit=1,
    )
    a.call(
        "designs",
        "Request a signed floor decision",
        "request_waiver",
        floor="fit_passes",
        proposed_value=9000,
        reason="Demonstrate the operator decision path.",
    )
    tools.steer(a.path, "decline: retain all registered floors")
    a.stage("opening", "Close the prior stage", "prior")
    a.stage("opening", "Verify every labelled two-by-two matrix", "enumerate")
    a.call("opening", "Read a certificate receipt", "read_certificate", index=0)
    a.call("opening", "Read measured yields", "read_yields")

    b = Campaign(directory / "calibration", contracts["calibration"], calls)
    b.stage("pilot", "Start the larger space", "prior")
    codec = "adjacent-differences-v1"
    b.stage(
        "learnability", "Change encoding before the pilot", "codec", {"name": codec}
    )
    b.stage(
        "pilot", "Read the registered pilot settings and price", "pilot", preview=True
    )
    b.call(
        "fit",
        "Request advice before fitting is legal",
        "suggest_discovery_recipe",
        action="fit",
        expected_revision=runtime.inspect(b.path)["revision"],
    )
    # These are actual calls to the paid dispatcher. The stage gate rejects each
    # one before any work is purchased. Both live calls use the intended block size.
    for section, action in (
        ("acquire", "acquire"),
        ("learnability", "learnability"),
        ("fit", "fit"),
        ("fit", "refit"),
        ("screen", "screen"),
        ("screen", "recipe"),
        ("capture", "capture"),
        ("live", "group_probe"),
        ("live", "trial"),
        ("live", "move_trial"),
        ("live", "live"),
        ("live", "live"),
    ):
        settings = {"iterations": 250} if action == "live" else {}
        b.stage(section, f"Attempt {action} before its prerequisites", action, settings)
    pilot = b.stage("pilot", "Run the registered cost calibration", "pilot")
    if pilot.get("results", {}).get("pilot", {}).get("evaluations") != 1000:
        raise ValueError(
            f"fixture could not complete its 1,000 pilot observations: {compact(pilot)}"
        )
    b.call(
        "report",
        "Read the first available report bin",
        "read_history",
        stage="report",
        offset=0,
        limit=1,
    )
    from scripts.fixtures.protocol6_stage_examples import (
        collect_stage_examples,
        known_witness,
    )

    for name, run in (
        ("stage-examples", collect_stage_examples),
        ("known-witness", known_witness),
    ):
        contracts[name] = brief(8, 4096)
        run(Campaign(directory / name, contracts[name], calls))
    called = {r["tool"] for r in calls}
    if called != {t["name"] for t in a.registry}:
        raise ValueError("fixture tool coverage differs from the public registry")
    return dict(contracts=contracts, schemas=a.registry, calls=calls)


def stable(value, key=""):
    """Timing and provenance of a fresh temporary directory differ from the captured run."""
    if key in (
        "measured_seconds",
        "campaign",
        "asked_at",
        "prompt_receipt",
        "seconds",
    ) or (
        key.endswith(("_seconds", "_per_second")) and key not in ("wall_seconds_limit",)
    ):
        return type(value).__name__
    if key == "backend" and value in (
        "Apptainer",
        "isolated Python / Seatbelt",
        "isolated Python / Landlock and seccomp",
    ):
        return "OS-isolated Python"
    if key == "features" and isinstance(value, list):
        # Structural features include singular values computed by LAPACK.
        return [round(x, 12) if isinstance(x, float) else x for x in value]
    if isinstance(value, dict):
        return {k: stable(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def compare(fresh, retained):
    if (
        fresh["contracts"] != retained["contracts"]
        or fresh["schemas"] != retained["schemas"]
    ):
        raise ValueError(
            "fixture contract or public tool schema changed; regenerate and review the receipts"
        )
    if len(fresh["calls"]) != len(retained["calls"]):
        raise ValueError("fixture call count changed")
    for a, b in zip(fresh["calls"], retained["calls"]):
        if stable(a) != stable(b):
            raise ValueError(
                f"fixture drift on {a['campaign']}/{a['label']}:\n"
                f"current {compact(stable(a))}\nretained {compact(stable(b))}"
            )


def field_type(value):
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return {
        str: "string",
        bool: "boolean",
        int: "integer",
        float: "number",
        type(None): "null",
    }[type(value)]


def signatures(registry):
    out = [
        "| Tool | Arguments (optional arguments carry ?) | Purpose |",
        "|---|---|---|",
    ]
    for s in registry:
        fields = s["input_schema"]
        arglist = []
        properties = fields["properties"]
        for name in [
            *fields["required"],
            *sorted(properties.keys() - set(fields["required"])),
        ]:
            spec = properties[name]
            kind = (
                spec.get("type")
                or "/".join(c["type"] for c in spec.get("oneOf", []))
                or "enum"
            )
            arglist.append(f"{name}{'' if name in fields['required'] else '?'} {kind}")
        out.append(
            f"| `{s['name']}` | {', '.join(arglist) or 'none'} | {s['description']} |"
        )
    return "\n".join(out)


def floor_table(policy, sections):
    rows = ["| Component | Registered setting | Value |", "|---|---|---|"]
    for section in sections:

        def visit(prefix, mapping):
            for k, v in mapping.items():
                if k.startswith("_"):
                    continue
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    visit(key, v)
                else:
                    rows.append(f"| `{section}` | `{key}` | {compact(v)} |")

        visit("", policy[section])
    return "\n".join(rows)


MEANINGS = {
    "action": "Requested numerical action",
    "actions": "Legal numerical actions at this revision",
    "added": "Entered the verified training selection",
    "asked_at": "Unix timestamp of the operator question",
    "best_by_stage": "Best verified public score at each reached stage",
    "budget": "Signed allocation or stage quote",
    "capture_attempts": "Purchased capture panels",
    "class_key": "Verifier equivalence class",
    "codec": "Active representation",
    "codecs": "Available representations",
    "cost_seconds": "Time charged",
    "deadline": "Unix timestamp of an authorized default, if supplied",
    "default_if_no_answer": "Recorded default answer",
    "dimension": "Number of encoded coordinates or sites",
    "draws": "Public verification occurrences",
    "driver": "Campaign driver",
    "error": "Host rejection and reason",
    "escalation": "Repeated rejection requires intervention",
    "evidence": "Reason for asking the mathematician",
    "floor": "Requested policy bound",
    "floors": "Applicable registered policy",
    "flowttd_result": "A learned live draw produced the certificate",
    "frozen_recipe": "Capture-admitted launch settings",
    "independently_checked": "Recorded independent checker agreement",
    "index": "Index of the certificate",
    "kind": "Operator decision requested",
    "launch_recipe": "Committed sampler settings",
    "live_iterations": "Completed live iterations",
    "measured_seconds": "Physical costs measured so far",
    "mode": "Qualification or discovery",
    "nearest": "Public neighbors, distances, and rewards",
    "next_offset": "Cursor for the next page",
    "offset": "Cursor of this page",
    "origin": "Producer of the design",
    "pause": "Pending operator question or waiver",
    "paused": "Campaign is awaiting the operator",
    "payload": "Exact document that the operator would sign",
    "pending": "Reserved operation awaiting settlement",
    "phase": "Current numerical stage",
    "prior_phase": "Stage at which the request was opened",
    "prompt_receipt": "Hashes of the fixture’s pinned text and token count",
    "proposed_value": "Requested reduced bound",
    "protocol": "Discovery protocol version",
    "public_certificate_count": "Total public certificate receipts",
    "public_certificates": "Bounded public certificate summaries",
    "question": "Question addressed to the operator",
    "rank": "Rank by descending reward among public buffer designs",
    "raw_valid": "Validity before repair",
    "reason": "Explanation of the recorded outcome",
    "recipe": "Generating recipe",
    "repair_changed": "Repair changed the submitted design",
    "repair_reason": "Recorded repair description",
    "report_figures": "Artifact directory and bin counts",
    "results": "Recorded numerical stage summaries",
    "revision": "Committed campaign revision",
    "rewards": "Rewards in the contract’s units",
    "rows": "Records on this page",
    "score": "Verified primary reward",
    "section": "Reference section",
    "settings": "Effective numerical settings",
    "smac3": "Optional advisor result",
    "stage": "Stage of the observation",
    "staged": "Retained for future elite selection",
    "stop_reason": "Reason the campaign ended",
    "streams": "Measured outcomes by stage and recipe",
    "text": "Requested reference text",
    "total": "Number of records available",
    "valid": "The verifier accepted the submitted object",
    "verified": "The stored certificate matches its independent check",
}


def examples(calls):
    out = []
    for c in calls:
        response = c["response"]
        kind = "Recorded call"
        if c["campaign"] == "stage-examples":
            kind = (
                "Legal preview on fixture inputs"
                if c["tool"] == "preview_discovery"
                else "Measured action on fixture inputs"
            )
        if c["campaign"] == "cube21-rehearsal":
            kind = "Public history read from the recorded CPU rehearsal"
        out.extend(
            [
                f"**{c['label']}.** {kind} in `{c['campaign']}`.",
                "",
                "```json",
                compact(dict(tool=c["tool"], arguments=c["arguments"])),
                "```",
                "",
                "Response",
                "",
                "```json",
                compact(response),
                "```",
                "",
                "| Response field | JSON type | Meaning |",
                "|---|---|---|",
            ]
        )
        for k in sorted(response):
            out.append(
                f"| `{k}` | {field_type(response[k])} | {MEANINGS.get(k, k.replace('_', ' '))} |"
            )
        out.append("")
    return "\n".join(out).strip()


def calibration_table():
    document = (
        ROOT / "docs/marvin-drafts/capture-prototype/CALIBRATION.md"
    ).read_text()
    return "| Scenario |" + document.split("| Scenario |", 1)[1].split("\n\n", 1)[0]


def recovery_examples(calls):
    lines = ["| Fixture | Rejected Marvin call | Recorded error |", "|---|---|---|"]
    for c in calls:
        if "error" in c["response"]:
            request = compact(dict(tool=c["tool"], arguments=c["arguments"]))
            lines.append(
                f"| {c['campaign']} | `{request}` | `{c['response']['error']}` |"
            )
    return "\n".join(lines)


COMPONENTS = {
    "pilot": ["pilot"],
    "acquire": ["data_nevergrad"],
    "fit": ["flow_model", "fit", "smac3"],
    "screen": ["sampling"],
    "capture": ["capture"],
    "live": ["flowttd"],
    "designs": ["marvin_designs", "waivers"],
    "limits": ["budget", "marvin_llm"],
    "report": ["report"],
}


def blocks(fixture):
    calls = fixture["calls"]
    policy = json.loads((prompt.ROOT / "floors.json").read_bytes())
    from scripts.fixtures.protocol6_rehearsal_receipt import walkthrough

    rehearsal = json.loads(
        (FIXTURE.parent / "protocol6-cube21-rehearsal.json").read_bytes()
    )
    result = {
        "tool-signatures": signatures(fixture["schemas"]),
        "walkthrough": walkthrough(rehearsal),
        "example-recovery": recovery_examples(calls),
        "capture-calculation": calibration_table(),
    }
    supplemental = fixture.get("supplemental", [])
    for campaign in dict.fromkeys(c["campaign"] for c in supplemental):
        lines = [
            f"**Full-floor qualification `{campaign}`.** The archived policy and capture-to-live iteration receipts were reconciled against the completed ledger."
        ]
        for c in supplemental:
            if c["campaign"] != campaign:
                continue
            row = c["response"]["rows"][0]
            lines.append(
                f"- Revision {row['revision']}: `{row['action']}`, `{compact(row['result'])}`."
            )
        result["walkthrough"] += "\n\n" + "\n".join(lines)
    for stage, groups in COMPONENTS.items():
        result["floors-" + stage] = floor_table(policy, groups)
    paths = [
        f"`{component}.{setting}`"
        for component, keys in tools.WAIVABLE_MINIMA.items()
        for setting in keys
    ]
    result["floors-designs"] += (
        "\n\nThe operator can lower these named minima by signature: "
        + ", ".join(paths)
        + ". The four expensive-verifier scales also have flat aliases. `steer 'decline: reason'` declines a request."
    )
    for name in dict.fromkeys(c["section"] for c in calls):
        relevant = [
            c
            for c in [
                *calls,
                *rehearsal["history_reads"],
                *fixture.get("supplemental", []),
            ]
            if c["section"] == name and "error" not in c["response"]
        ]
        result["example-" + name] = examples(relevant)
    codecs = next(
        c["response"]["codecs"] for c in calls if c["tool"] == "inspect_discovery"
    )
    result["codec-list"] = (
        "The registered codecs for the labelled sign-matrix fixture are "
        + ", ".join(f"`{k}`" for k in codecs)
        + ". Read `inspect_discovery.codecs` for the campaign's adapter."
    )
    program = {
        "edits": [
            {
                "path": ["matrix", 0, 0],
                "value": ["mul", -1, ["get", "candidate", "matrix", 0, 0]],
            }
        ]
    }
    bound = move_program.work_bound(program)
    result["move-format"] = (
        f"The interpreter validates this single scalar edit with a bound of {bound} work units. "
        "It negates the first entry of the decoded proposal.\n\n```json\n"
        + compact(program)
        + "\n```"
    )
    from agenticdd.problems import get_task
    import torch

    task = get_task(
        dict(name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling")
    )
    constraints = {"min_radius_ticks": 10}
    task.validate(artifacts.repair_settings(task), constraints)
    residual = task.constraints(
        torch.tensor([[0.25, 0.75], [0.25, 0.75]], dtype=torch.float64), constraints
    )
    result["pcfm-format"] = (
        "For a packing contract with `min_radius_ticks=10`, the Euler PCFM recipe uses the following sampler "
        f"fields. The registered residual on two interior points has {residual.numel()} entries. "
        "Available constraint keys depend on the adapter.\n\n```json\n"
        + compact(dict(sampler="pcfm", constraints=constraints))
        + "\n```"
    )
    return result


def render(template, fixture):
    content = blocks(fixture)
    slots = MARKERS.findall(template)
    if set(slots) != set(content) or len(slots) != len(content):
        raise ValueError(
            f"unmatched/multiple reference slots: {set(slots) ^ set(content)}"
        )
    return MARKERS.sub(
        lambda m: "<!-- generated:"
        + m[1]
        + " -->\n"
        + content[m[1]]
        + "\n<!-- /generated -->",
        template,
    )


def _qualified_events(root, db, state):
    from agenticdd.contract import digest
    from agenticdd.marvin.numeric import project

    if (
        state["contract"]["discovery_protocol"] != 6
        or state["mode"] != "qualification"
        or state["phase"] != "qualified"
        or state["stop_reason"] != "capture_and_live_minimum"
    ):
        raise ValueError(
            "the supplied ledger must show a completed protocol-six qualification"
        )
    if state["pending"] or state.get("waivers"):
        raise ValueError(
            "qualification examples require settled work at the registered floors"
        )
    receipt = state["prompt_receipt"]
    for asset in prompt.FILES:
        assets = prompt.checked(root, receipt, asset)
    registered = json.loads((prompt.ROOT / "floors.json").read_bytes())
    grouped = json.loads((assets / "floors.json").read_bytes())
    profile = project(grouped)
    if (
        digest(grouped) != digest(registered)
        or state["floors"] != grouped
        or state["profile"] != profile
        or state["registered_profile"] != profile
        or state["profile_digest"] != digest(profile)
    ):
        raise ValueError(
            "grouped floors and registered profile do not match the archived policy"
        )
    batches = {
        r[0]: r[1:]
        for r in db.execute(
            "SELECT revision, COUNT(*), MIN(idx), MAX(idx), MIN(json_extract(packet,'$.iteration')), "
            "MAX(json_extract(packet,'$.iteration')), COUNT(DISTINCT json_extract(packet,'$.iteration')) "
            "FROM iterations WHERE stage='live' GROUP BY revision"
        )
    }
    events = []
    milestones = set()
    launch = None
    probed = False
    count = blocks = 0
    for revision, action, packet in db.execute(
        "SELECT revision,action,packet FROM events ORDER BY revision"
    ):
        event = json.loads(packet)
        events.append((action, event))
        result = event.get("result", {})
        complete = result.get("complete") is True
        if not complete:
            if action == "capture":
                launch, probed = None, False
            continue
        if event.get("revision") != revision or event.get("action") != action:
            raise ValueError("action receipt does not match its ledger entry")
        if action in ("fit", "refit", "codec"):
            launch, probed = None, False
        if action in ("fit", "refit"):
            rows = result.get("training_rows", 0)
            if (
                rows < profile["training_min"]
                or result.get("examples_processed", 0)
                < rows * profile[action + "_passes"]
                or not result.get("checkpoint")
            ):
                raise ValueError(
                    "fit receipt does not establish its registered corpus and pass floors"
                )
        if action == "capture":
            if result.get("passed") is not True:
                launch, probed = None, False
                continue
            if (
                not {"pilot", "acquire", "learnability", "fit", "screen", "recipe"}
                <= milestones
                or result.get("draws", 0) < profile["panel_draws"]
                or not result.get("guards_passed")
            ):
                raise ValueError(
                    "successful capture lacks its prerequisite stage receipts or panel floors"
                )
            launch = result.get("selected_checkpoint")
            probed = False
        if action == "group_probe":
            probed = bool(launch and result.get("passed") is True)
        if action == "live":
            n = result.get("iterations")
            if (
                not launch
                or not probed
                or result.get("fit_checkpoint") != launch
                or type(n) is not int
                or not 1 <= n <= profile["block_max"]
                or batches.pop(revision, None) != (n, 0, n - 1, count, count + n - 1, n)
            ):
                raise ValueError(
                    "live block lacks current capture, a passing probe, or matching iteration receipts"
                )
            count += n
            blocks += 1
        milestones.add(action)
    if (
        not launch
        or blocks < 2
        or count < profile["live_iterations"]
        or count != state["live_iterations"]
        or batches
    ):
        raise ValueError(
            "qualification requires capture and at least two reconciled live blocks at the full floor"
        )
    return events


def import_completed(root):
    """Import successes as public history reads; never reconstruct an absent Marvin reply."""
    groups = {
        "prior": "opening",
        "pilot": "pilot",
        "acquire": "acquire",
        "learnability": "learnability",
        "fit": "fit",
        "refit": "fit",
        "screen": "screen",
        "recipe": "screen",
        "capture": "capture",
        "group_probe": "live",
        "trial": "live",
        "live": "live",
        "move_trial": "live",
    }
    with runtime._connect(root) as db:
        state = runtime._read(db)
        events = _qualified_events(root, db, state)
    selected = []
    observed = {}
    read = cli.handlers(root)["read_history"]
    for offset, (action, event) in enumerate(events):
        if action not in groups or event.get("result", {}).get("complete") is not True:
            continue
        if (
            action in ("capture", "group_probe")
            and event["result"].get("passed") is not True
        ):
            continue
        if action == "screen" and event["result"].get("resolution_pass") is not True:
            continue
        if observed.get(action, 0) >= (2 if action == "live" else 1):
            continue
        args = dict(stage="all", offset=offset, limit=1)
        result = read(**args)
        if (
            len(result.get("rows", [])) != 1
            or result["rows"][0]["revision"] != event["revision"]
        ):
            raise ValueError("public history does not identify the settled stage")
        selected.append(
            dict(
                campaign=state["campaign"],
                section=groups[action],
                label=f"Read the completed {action} settlement at revision {event['revision']}",
                tool="read_history",
                arguments=args,
                response=result,
            )
        )
        observed[action] = observed.get(action, 0) + 1
    if not selected:
        raise ValueError("ledger contains no completed numerical-stage examples")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--refresh-fixture", action="store_true")
    parser.add_argument(
        "--include-campaign",
        action="append",
        type=Path,
        default=[],
        metavar="ROOT",
        help="include public stage receipts from a qualified, unwaived v6 ledger with reconciled live iterations",
    )
    parser.add_argument(
        "--rehearsal",
        type=Path,
        help="update B16 from the completed noncertifying cube21 CPU ledger",
    )
    args = parser.parse_args()
    if args.rehearsal:
        if not args.refresh_fixture:
            parser.error("--rehearsal requires --refresh-fixture")
        from scripts.fixtures.protocol6_rehearsal_receipt import from_campaign

        receipt = from_campaign(args.rehearsal)
        (FIXTURE.parent / "protocol6-cube21-rehearsal.json").write_text(
            json.dumps(receipt, sort_keys=True, indent=2) + "\n"
        )
    if args.include_campaign and not args.refresh_fixture:
        parser.error("--include-campaign requires --refresh-fixture")
    with tempfile.TemporaryDirectory(prefix="cf-v6-reference-") as work:
        fresh = collect(Path(work))
    if args.refresh_fixture:
        retained = fresh
        if args.include_campaign:
            retained["supplemental"] = [
                c for root in args.include_campaign for c in import_completed(root)
            ]
    else:
        retained = json.loads(FIXTURE.read_bytes())
        compare(fresh, retained)
    before = REFERENCE.read_text()
    after = render(before, retained)
    if args.check and before != after:
        raise SystemExit(
            "generated reference blocks differ; rebuild scripts/build_reference.py"
        )
    if not args.check:
        if args.refresh_fixture:
            FIXTURE.write_text(
                json.dumps(retained, indent=2, sort_keys=True, ensure_ascii=False)
                + "\n"
            )
        REFERENCE.write_text(after)
    # The source snapshotter requires regular files throughout docs. Keep its
    # reader-facing copies byte-identical with the packaged campaign assets.
    for name in ("MARVIN.md", "FLOWTTD_REFERENCE.md"):
        target = ROOT / "docs" / "marvin-drafts" / name
        content = (prompt.ROOT / name).read_bytes()
        if target.is_symlink():
            raise SystemExit(f"{target} must be a regular file")
        if args.check:
            if not target.is_file() or target.read_bytes() != content:
                raise SystemExit(f"{target} differs from the packaged resource")
        else:
            target.write_bytes(content)
    _, receipt = prompt.load()
    print(
        f"{len(fresh['calls'])} calls checked; {receipt['always_loaded_tokens']} always-loaded tokens"
    )


if __name__ == "__main__":
    main()
