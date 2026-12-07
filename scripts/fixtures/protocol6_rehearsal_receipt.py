"""Extract public stage evidence from a settled, noncertifying cube21 rehearsal."""

import json
from pathlib import Path

from agenticdd.core import cli, runtime


STAGES = [
    "prior",
    "pilot",
    "acquire",
    "learnability",
    "fit",
    "screen",
    "recipe",
    "capture",
    "group_probe",
    "live",
]
FIELDS = {
    "prior": "rows",
    "pilot": "evaluations valid_objects reason",
    "acquire": "evaluations completed_roots actual_min_run_evaluations workers training_objects holdout_objects elite_reference_count split_run_counts training_median",
    "learnability": "correlation interval warning shuffled_correlation",
    "fit": "training_rows updates completed_passes",
    "screen": "plausible probe_radius resolution_pass activity_fraction",
    "recipe": "launch_recipe",
    "capture": "decision score_decision reason rehearsal_continuation passed draws parent_groups reference_runs binned_p mmd_p upper_tail_deficit_p guards_passed class_rule packing_rms copy_fraction validity distinct_class_fraction",
    "group_probe": "passed informative_fraction",
    "trial": "iterations applied_updates",
    "live": "iterations updates buffer_refit_count",
    "recover": "preserved_failed_revision resume_phase",
    "analyze": "ok label",
}


def from_campaign(root):
    root = Path(root)
    with runtime._connect(root) as db:
        state = runtime._read(db)
        status = runtime.inspect(root)
        if (
            state["mode"],
            state["driver"],
            state["device"],
            state["phase"],
            state["contract"]["design_type"]["count"],
            state["contract"]["design_type"]["dimension"],
        ) != ("rehearsal", "deterministic", "cpu", "qualified", 21, 3):
            raise ValueError("B16 requires the completed cube21 CPU rehearsal")
        if db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0]:
            raise ValueError("A rehearsal cannot produce a certificate")
        rows = []
        first = []
        refits = []
        for rev, action, packet in db.execute(
            "SELECT revision,action,packet FROM events ORDER BY revision"
        ):
            event = json.loads(packet)
            result = event.get("result", {})
            if action not in FIELDS:
                continue
            if result.get("complete") and action in STAGES and action not in first:
                first.append(action)
            measurements = {k: result[k] for k in FIELDS[action].split() if k in result}
            if result.get("traceback") or event.get("traceback"):
                measurements["exception"] = result.get("detail")
            settings = {}
            if event.get("smac3"):
                settings["advice_id"] = event["smac3"]["advice_id"]
            elif action == "learnability" and event.get("settings", {}).get("reason"):
                settings["reason"] = event["settings"]["reason"]
            if action == "live":
                for receipt in result.get("buffer_refits", []):
                    if receipt.get("complete") and receipt.get("updates", 0) > 0:
                        refits.append(
                            {
                                k: receipt[k]
                                for k in (
                                    "iteration",
                                    "updates",
                                    "training_rows",
                                    "completed_passes",
                                )
                                if k in receipt
                            }
                        )
            rows.append(
                {
                    "revision": rev,
                    "action": action,
                    "phase": event.get("phase"),
                    "complete": result.get("complete"),
                    "settings": settings,
                    "measurements": measurements,
                }
            )
        if (
            first != STAGES
            or len(refits) < 2
            or state["live_iterations"] < state["profile"]["live_iterations"]
        ):
            raise ValueError(
                "Missing stage, completed buffer refits or live iterations"
            )
        for kind in ("capture", "boosting"):
            for ext in ("csv", "png", "pdf"):
                if not (
                    root / state["report_figures"]["directory"] / f"{kind}.{ext}"
                ).is_file():
                    raise ValueError(f"Missing {kind} {ext}")
        calls = []
        for stage, section in (("live", "live"), ("report", "report")):
            args = dict(stage=stage, offset=0, limit=2)
            response = cli.handlers(root)["read_history"](**args)
            if not response["rows"]:
                raise ValueError(f"No measured {stage} rows in the completed rehearsal")
            calls.append(
                dict(
                    campaign="cube21-rehearsal",
                    section=section,
                    label=f"Read the first {stage} rows from the cube21 rehearsal",
                    tool="read_history",
                    arguments=args,
                    response=response,
                )
            )
        return {
            "history_reads": calls,
            "mode": "rehearsal",
            "driver": state["driver"],
            "seed": state["seed"],
            "protocol": 6,
            "phase": state["phase"],
            "design_type": state["contract"]["design_type"],
            "contract_target": state["contract"]["target"],
            "budget": state["contract"]["budget"],
            "campaign": state["campaign"],
            "profile_digest": state["profile_digest"],
            "elapsed_seconds": status["elapsed_seconds"],
            "certificates": 0,
            "events": rows,
            "buffer_refits": refits,
            "live_iterations": state["live_iterations"],
        }


def walkthrough(receipt):
    lines = [
        f"AgenticDD ran cube21 on CPU with the built-in deterministic driver, seed {receipt['seed']}, and the development rehearsal floors. Its contract asks for 21 equal spheres in the unit cube in three dimensions. The verifier measures their radius in billionths of the cube side. The target was {receipt['contract_target']:,} ticks. The run started at the optional prior, reached `{receipt['phase']}`, and logged {receipt['live_iterations']} FlowTTD iterations in {receipt['elapsed_seconds']:.1f} seconds. Rehearsal mode records gate outcomes and can exercise the next stage after a failed gate. It cannot certify a target or establish production admission.",
        "",
        "The table gives Marvin's equivalent calls at the recorded revisions. For each SMAC3-guided action, obtain the displayed advice ID with `suggest_discovery_recipe` at that revision. The other actions use the rehearsal defaults unless a reason is shown. Nevergrad supplied the data. Its training, validation and reference counts come from disjoint optimizer runs.",
        "",
        "| Revision | Stage and equivalent call | Resulting phase | Measured evidence |",
        "|---:|---|---|---|",
    ]
    shown = set()
    for row in receipt["events"]:
        action = row["action"]
        call = f"`{action}`"
        if row.get("complete") and action in STAGES and action not in shown:
            settings = json.dumps(row["settings"], separators=(",", ":"), sort_keys=True)
            call = f'`advance_discovery(action="{action}", settings={settings}, expected_revision={row["revision"] - 1})`'
            shown.add(action)
        evidence = json.dumps(
            row["measurements"], separators=(",", ":"), sort_keys=True
        )
        lines.append(
            f"| {row['revision']} | {call} | `{row['phase']}` | `{evidence}` |"
        )
    lines.extend(
        [
            "",
            "Buffer refits inside the live blocks:",
            "",
            "| Iteration | Updates | Training rows | Completed passes |",
            "|---:|---:|---:|---:|",
        ]
    )
    for r in receipt["buffer_refits"]:
        lines.append(
            "| "
            + " | ".join(
                str(r.get(k, ""))
                for k in ["iteration", "updates", "training_rows", "completed_passes"]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The host wrote the capture and boosting figures and their bin tables. A certifying campaign exposes its first certificate through `read_certificate(index=0)`. This rehearsal recorded zero certificates.",
        ]
    )
    return "\n".join(lines)
