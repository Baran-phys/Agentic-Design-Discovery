"""Marvin-facing observations and logged stage openings for both transports."""

import json
from pathlib import Path

from agenticdd.marvin import prompt
from agenticdd.core import exact, runtime


def public_summary(value):
    from agenticdd.marvin.tools import public_certificate

    summary = {
        k: value[k]
        for k in (
            "protocol",
            "revision",
            "phase",
            "actions",
            "mode",
            "driver",
            "dimension",
            "codec",
            "codecs",
            "draws",
            "pending",
            "pause",
            "live_iterations",
            "capture_attempts",
            "stop_reason",
            "budget",
            "measured_seconds",
            "prompt_receipt",
            "launch_recipe",
            "frozen_recipe",
            "public_certificate_count",
            "report_figures",
            "report_warning",
            "fast_numerical",
            "final_check_capacity",
        )
        if k in value
    }
    if "exact" in value:
        summary["exact"] = exact.public_summary(value["exact"])
    summary["public_certificates"] = [
        public_certificate(c) for c in value["public_certificates"]
    ]
    summary["best_by_stage"] = {
        k: {"score": row.get("score")} for k, row in value["best_by_stage"].items()
    }
    common = (
        "complete",
        "passed",
        "reason",
        "evaluations",
        "correlation",
        "shuffled_correlation",
        "train_rows",
        "heldout_rows",
        "interval",
        "warning",
        "training_objects",
        "split_run_counts",
        "completed_runs_by_split",
        "workers",
        "holdout_objects",
        "elite_threshold",
        "training_median",
        "updates",
        "training_rows",
        "draws",
        "distance",
        "margin",
        "plausible",
        "activity_fraction",
        "resolution_pass",
        "probe_radius",
        "decision",
        "panel_id",
        "verdict",
        "capture_allocation",
        "selected_radius",
        "mmd",
        "mmd_margin",
        "pulls_within",
        "binned_statistic",
        "binned_p",
        "mmd_p",
        "upper_tail_deficit",
        "upper_tail_deficit_p",
        "upper_tail_excess",
        "thresholds",
        "class_rule",
        "packing_rms",
        "parent_groups",
        "parent_sampling",
        "parent_selection_seed",
        "parent_mean_reward",
        "training_mean_reward",
        "reference_runs",
        "bins",
        "score_decision",
        "children_per_parent",
        "resamples",
        "buffer_refit_count",
        "histogram_test",
        "guards_passed",
        "upper_tail_dominance",
        "copy_fraction",
        "validity",
        "reference_split_mmd",
        "selected_checkpoint",
        "sampler",
        "informative_fraction",
        "iterations",
        "applied_updates",
        "distinct_class_fraction",
        "request_harder_target",
    )
    summary["results"] = {
        k: {f: v[f] for f in common if f in v} for k, v in value["results"].items()
    }
    evidence = value["results"].get("capture", {}).get("evidence")
    if evidence:
        summary["results"]["capture"].update(
            mode=evidence["mode"], margin=evidence["margin"],
            reference_noise=evidence["reference_noise"],
            net_win=evidence["arms"]["learned"]["net_win"],
            counts=evidence["process"]["counts"], history_stage="capture_evidence",
        )
    screen = value["results"].get("screen", {})
    sweep = screen.get("radius_sweep", {})
    for cell in sweep.get("cells", []):
        if cell.get("checkpoint") == screen.get("selected_checkpoint") and cell.get(
            "radius"
        ) == screen.get("probe_radius"):
            summary["results"]["screen"].update(
                criterion=sweep["criterion"],
                selected_radius=sweep["selected_radius"],
                selected_group_fractions={
                    key: arm[sweep["criterion"]] for key, arm in cell["arms"].items()
                },
            )
            break
    return summary


def stage_turns(events, label):
    """Count consumed model turns across all visits to this stage, including restarts."""
    issued = {
        e["request_id"]: e.get("discovery_stage")
        for e in events
        if e["kind"] == "requested"
    }
    return sum(
        issued.get(e.get("request_id")) == label
        for e in events
        if e["kind"] == "assistant"
    )


def turn_open(path, manifest, events, append, status):
    from agenticdd.marvin import tools
    from agenticdd.core import runtime

    root = Path(path).parent
    with runtime._connect(root) as db:
        state = runtime._read(db)
    if state.get("pause"):
        resolved = tools.expire(root)
        if not resolved:
            raise Paused("The campaign is paused for the mathematician.")
        append(
            path,
            manifest,
            events,
            "user",
            content="The operator timeout applied the recorded default. "
            + json.dumps(resolved),
        )
    phase = state["phase"]
    stage = (
        "report"
        if phase in runtime.TERMINAL or status in ("awaiting_final_report",)
        else phase
    )
    label = {
        "refit": "fit",
        "recipe": "screen",
        "group_probe": "FlowTTD",
        "live": "FlowTTD",
        "escalate": "capture",
        "capture_verdict": "capture",
    }.get(stage, stage)
    limits = state["floors"]["marvin_llm"]
    cap = (
        limits["turns_flowttd_max"]
        if label == "FlowTTD"
        else limits["turns_per_stage_max"]
    )
    used = stage_turns(events, label)
    limit_reason = None
    total_used = sum(event["kind"] == "assistant" for event in events)
    if total_used >= limits["turns_max"] - 1 and status != "awaiting_final_report":
        limit_reason = "marvin_campaign_turn_limit"
        append(
            path,
            manifest,
            events,
            "report_opened",
            reason=limit_reason,
            content="The final Marvin turn is reserved for the report.",
        )
    elif used >= cap and stage != "report":
        limit_reason = "marvin_stage_turn_limit"
        append(
            path,
            manifest,
            events,
            "report_opened",
            reason=limit_reason,
            content=f"The {label} stage reached its {cap}-turn limit.",
        )
    elif status == "awaiting_final_report" and phase not in runtime.TERMINAL:
        limit_reason = next(
            (e.get("reason") for e in reversed(events) if e["kind"] == "report_opened"),
            "step_cap",
        )
    if limit_reason:
        import time

        with runtime._writer(root), runtime._connect(root, write=True) as db:
            current = runtime._read(db)
            if current["phase"] not in runtime.TERMINAL:
                current.update(
                    phase="budget_review", stop_reason=limit_reason, ended=time.time()
                )
                tools.record(
                    db,
                    current,
                    "marvin_limit",
                    dict(reason=limit_reason, stage=label, turns=used),
                )
        stage = label = "report"
    previous = next(
        (e.get("opening_stage") for e in reversed(events) if "opening_stage" in e), None
    )
    if previous != stage:
        snapshot = prompt.checked(root, state["prompt_receipt"], "FLOWTTD_REFERENCE.md")
        text = prompt.section(prompt.STAGES.get(stage, "B1"), snapshot)
        appendix = None
        if stage == "report":
            from agenticdd.core import deadline
            from agenticdd.marvin import figures

            deadline.finalize(root)
            info = figures.ensure(root)
            snapshot = runtime.inspect(root)
            warning = snapshot.get("report_warning") or info.get("report_warning")
            if warning:
                text += "\n\n" + warning
            if "exact_timing" in state:
                capacity = snapshot.get("final_check_capacity")
                if capacity is not None:
                    text += f"\nThe current reserve allows up to {capacity} final checks."
                status = snapshot.get("exact")
                if status:
                    if state.get("fast_numerical"):
                        text += "\nReport all numerical rewards as computed values."
                    text += ("\n\nThe backend reports the highest checked value among confirmed designs. "
                             "Stage scores are fast rewards. " + json.dumps(exact.public_summary(status)))
            bins = figures.history(root, 0, 10)
            text += "\n\nHost figures and first measured bins: " + json.dumps(
                prompt.bounded({"figures": info, "bins": bins}, 1000)
            )
            if info.get("radius_sweep"):
                report = (root / info["radius_sweep"]).read_text(encoding="utf-8")
                appendix = f"AgenticDD recorded the full radius sweep in `{info['radius_sweep']}`."
                if prompt.tokens(report) <= 1500:
                    appendix += "\n\n" + report.rstrip()
                text += "\n\n" + appendix
            if info.get("capture_evidence"):
                report = (root / info["capture_evidence"]).read_text(encoding="utf-8").rstrip()
                appendix = "\n\n".join(filter(None, (appendix, report)))
                text += (f"\n\nThe backend appends `{info['capture_evidence']}` to the final report. "
                         'Use read_history(stage="capture_evidence") for all panels.')
                if prompt.tokens(report) <= 1500:
                    text += "\n\n" + report
        append(
            path, manifest, events, "user", content=text, opening_stage=stage,
            **({"host_report_appendix": appendix} if appendix else {}),
        )
    return label


def limits(root):
    with runtime._connect(root) as db:
        return runtime._read(db)["floors"]["marvin_llm"]


def _consecutive_rejections(events, identity):
    count = 0
    for event in reversed(events):
        if event["kind"] != "tool" or event.get("skipped_after_rejection"):
            continue
        if event.get("rejection") != identity:
            break
        count += 1
    return count


def rejection_limited(name, args, events, maximum):
    from agenticdd.contract import digest

    return _consecutive_rejections(events, digest([name, args])) >= maximum


def tool_receipt(content, name, args, events, limit, repeated_limit):
    from agenticdd.contract import digest

    failed = content.startswith("[error]")
    identity = digest([name, args]) if failed else None
    prior = _consecutive_rejections(events, identity) if failed else 0
    if failed:
        content = json.dumps(
            {
                "error": content[8:600],
                "escalation": prior + 1 >= repeated_limit,
                **(
                    {"valid_tools": sorted(args["valid_tools"])}
                    if name == "<unknown>"
                    else {}
                ),
            }
        )
    if prompt.tokens(content) > limit:
        try:
            value = json.loads(content)
        except ValueError:
            value = content
        content = json.dumps(
            prompt.bounded(value, limit), ensure_ascii=False, separators=(",", ":")
        )
        if prompt.tokens(content) > limit:
            content = '{"paged":true,"detail":"Use a smaller page."}'
    return content, identity, failed and prior + 1 >= repeated_limit


class Paused(RuntimeError):
    """The provider released its journal writer for an operator decision."""


def wait_for_operator(root):
    import time
    from agenticdd.marvin import tools

    while True:
        with runtime._connect(root) as db:
            pause = runtime._read(db).get("pause")
        if not pause:
            return None
        if pause.get("deadline") is None:
            return {"paused": True, **pause}
        left = pause["deadline"] - time.time()
        if left <= 0:
            return tools.expire(root)
        time.sleep(min(left, 0.25))
