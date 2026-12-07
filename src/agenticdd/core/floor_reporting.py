"""Public floor table, derived from host selections and measured stage receipts."""

import json
from fractions import Fraction
from pathlib import Path

from agenticdd.contract import score_value

PROFILE = Path(__file__).with_name("floors.json")


def _ratio(n, d):
    if n is None or not d:
        return None
    try:
        return n / d
    except OverflowError:
        return str(Fraction(n, d))


def _settings_and_outcomes(state, history):
    latest = {}
    for entry in history:
        action = entry["action"]
        latest[action] = (entry.get("settings", {}), entry.get("result", {}))
    for action, result in state.get("results", {}).items():
        settings, public = latest.get(action, ({}, {}))
        latest[action] = (settings, {**public, **result})
    pending = state.get("pending")
    if pending:
        latest[pending["action"]] = (pending["settings"], {})
    return latest


def _observed_refit_interval(history):
    live = previous = 0
    boundary = None
    interval = None
    for event in history:
        result = event.get("result", {})
        if event["action"] == "live":
            live += result.get("iterations", 0)
            boundary = live if event.get("phase") == "refit" else None
        elif (
            event["action"] == "refit"
            and result.get("complete")
            and boundary is not None
        ):
            interval = boundary - previous
            previous, boundary = boundary, None
    return interval


def _values(state, action, settings, result, history):
    d = state.get("dimension")
    n = result.get("training_rows")
    cfg = dict(settings)
    bs = cfg.get("batch_size")
    updated = result.get("updates")
    examples = result.get("examples_processed")
    planned = cfg.get("updates")
    cfg.update(
        run_length_per_site=_ratio(cfg.get("evaluations_per_root"), d),
        training_size_per_site=_ratio(cfg.get("training_size"), d),
        holdout_ratio=_ratio(cfg.get("holdout_size"), cfg.get("training_size")),
        batch_ratio=_ratio(bs, n),
        planned_passes=_ratio(planned * bs if planned is not None and bs else None, n),
    )
    measured = dict(result)
    for packet, keys in (
        ("architecture", ("width", "depth")),
        ("sampler", ("steps",)),
        ("settings", ("block_updates", "patience", "relative_tolerance")),
    ):
        saved = result.get(packet, {})
        for k in keys:
            measured[f"{packet}.{k}"] = (
                saved.get(k) if packet != "settings" or updated else None
            )
    n_train = len(result["training"]) if "training" in result else None
    n_held = len(result["holdout"]) if "holdout" in result else None
    budget = state.get("contract", {}).get("budget", {}).get("wall_seconds")
    charges = [
        e["wall_seconds"]
        for e in history
        if e["action"] == action and "wall_seconds" in e
    ]
    measured.update(
        training_count=n_train,
        holdout_count=n_held,
        elite_fraction=_ratio(n_train, result.get("distinct_eligible")),
        actual_training_per_site=_ratio(n_train, d),
        actual_holdout_ratio=_ratio(n_held, n_train),
        actual_run_length_per_site=_ratio(result.get("actual_min_run_evaluations"), d),
        observed_batch=_ratio(examples, updated),
        actual_passes=_ratio(examples, n),
        actual_batch_ratio=_ratio(_ratio(examples, updated), n),
        wall_fraction=_ratio(sum(charges), budget) if charges else None,
    )
    if state["profile"].get("version") == 5:
        from agenticdd.sampling.budgets import BUCKETS, bucket_for

        measured["active_optimizer_fraction"] = _ratio(
            result.get("active_optimizer_seconds"), budget
        )
        bucket = bucket_for(action)
        if bucket:
            charges = [
                e["wall_seconds"]
                for e in history
                if e["action"] in BUCKETS[bucket]
                and e.get("pre_capture", True)
                and "wall_seconds" in e
            ]
            measured["bucket_fraction"] = (
                _ratio(sum(charges), budget) if charges else None
            )
    if action == "acquire" and result.get("training_median") is not None:
        counts = state["results"].get("pilot", {}).get("chance_score_counts", {})
        median = score_value(result["training_median"])
        measured["training_quantile"] = _ratio(
            sum(
                count
                for reward, count in counts.items()
                if score_value(reward) <= median
            ),
            sum(counts.values()),
        )
    if action in ("group_probe", "trial", "live"):
        metrics = result.get("metrics", [])
        if metrics:
            measured.update(
                actual_groups=metrics[-1].get("groups"),
                actual_children=metrics[-1].get("k"),
            )
        elif action == "group_probe":
            measured["actual_groups"] = result.get("groups")
            # A settled probe completes every selected child for every reported group.
            if result.get("complete") and result.get("groups") == settings.get(
                "groups"
            ):
                measured["actual_children"] = settings.get("children")
    if action == "live":
        measured["total_live"] = state.get("live_iterations")
        measured["actual_refit_interval"] = _observed_refit_interval(history)
    if action == "admission":
        p = state["profile"]
        minimum = max(p["training_min"], p["training_per_site"] * d) if d else None
        measured["census_ratio"] = _ratio(state.get("cardinality_upper_bound"), minimum)
    if action == "reservation":
        amounts = [
            e["protected_wall_seconds"]
            for e in history
            if e.get("protected_wall_seconds", 0) > 0
        ]
        measured["reserve_fraction"] = _ratio(amounts[-1], budget) if amounts else None
    return cfg, measured


def floor_report(state):
    if state.get("contract", {}).get("discovery_protocol") == 6:
        from agenticdd.marvin import prompt

        snapshot = prompt.checked(state["root"], state["prompt_receipt"], "floors.json")
        registered = json.loads((snapshot / "floors.json").read_bytes())
        from agenticdd.marvin.reporting import floor_table

        return floor_table(state, registered)
    metadata = json.loads(PROFILE.read_bytes())["reporting"]
    if state["profile"].get("version") == 5:
        extra = PROFILE.parent.parent / "sampling" / "floors.json"
        metadata.update(json.loads(extra.read_bytes())["reporting"])
    history = state.get("history", [])
    latest = _settings_and_outcomes(state, history)
    reported_stages = {stage for rule in metadata.values() for stage in rule["stages"]}
    values = {
        action: _values(state, action, cfg, out, history)
        for action, (cfg, out) in latest.items()
        if action in reported_stages
    }
    for action in ("admission", "reservation"):
        values[action] = _values(state, action, {}, {}, history)
    ordered_actions = list(dict.fromkeys(reversed([e["action"] for e in history])))
    if state.get("pending"):
        ordered_actions.insert(0, state["pending"]["action"])
    waivers = {w["payload"]["floor"]: w for w in state.get("waivers", [])}
    report = {}
    for name, bound in state["profile"].items():
        if name in ("version", "reporting"):
            continue
        rule = metadata[name]
        stages = rule["stages"]
        action = next(
            (a for a in ordered_actions + stages if a in stages and a in values), None
        )
        applicable = (
            "applicable" if action or state.get("phase") in stages else "unreached"
        )
        if (
            state.get("finite")
            and stages != ["admission"]
            and not any(a in latest for a in stages)
        ):
            applicable = "not_applicable"
        selected = observed = None
        if action and applicable == "applicable":
            settings, outcome = values[action]
            selected = (
                bound
                if rule["selected"] == "policy"
                else settings.get(rule["selected"])
            )
            observed = outcome.get(rule["observed"])
        report[name] = dict(
            bound=bound,
            registered_bound=state.get("registered_profile", state["profile"])[name],
            used=state.get("observed_floors", {}).get(name),
            waiver=waivers.get(name),
            unit=rule["unit"],
            selected=selected,
            observed=observed,
            applicability=applicable,
        )
    return report
