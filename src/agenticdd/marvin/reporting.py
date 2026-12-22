"""Report registered settings, selections and physical observations separately."""

import json

from agenticdd.contract import score_value


def capture_report(records):
    """Keep earlier purchases visible after a recipe change or a refit."""
    lines = ["## Capture evidence"]
    for record in records:
        lines.extend(["", f"### Panel {record['attempt']} (alpha {record['alpha']})", ""])
        if record.get("interrupted"):
            lines.append("Interrupted before settlement. No admission.")
            continue
        packet = record["evidence"]
        process = packet["process"]
        counts = process["counts"]
        lines.extend([
            f"Panel `{record['panel_id']}` used checkpoint `{packet['selected_checkpoint']}` "
            f"and recipe `{json.dumps(packet['recipe'], sort_keys=True)}`.",
            f"The {packet['mode']} panel stopped at {process['draws']} of {process['budget']} "
            f"learned children with decision **{process['decision']}**. "
            f"The paired comparisons gave {counts['wins']} wins, {counts['ties']} ties "
            f"and {counts['losses']} losses.",
            f"The margin was {packet['margin']}. Split noise was {packet['reference_noise']:.8g} "
            f"across 200 splits of {packet['reference_runs']} reference runs.",
        ])
        if "verdict" in record:
            lines.append(f"Marvin recorded **{record['verdict']}**. {record['reason']}")
        elif packet["mode"] == "evidence":
            lines.append("No verdict was recorded.")
        lines.extend([
            "", "Parents were drawn uniformly with replacement. Counts include invalid draws. "
            f"Copies and distinct classes use `{packet['class_rule']}` on valid designs.",
            "", "| Arm | Net win vs reference | Wins / ties / losses vs parent | Valid | Copies | Distinct classes |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for name in ("learned", "prior", "random_edit"):
            arm = packet["arms"][name]
            own = arm.get("against_parent")
            comparison = f"{own['wins']} / {own['ties']} / {own['losses']}" if own else "—"
            lines.append(f"| {name} | {arm['net_win']} | {comparison} | {arm['valid']} "
                         f"| {arm['copies']} | {arm['distinct_classes']} |")
        lines.extend(["", "Reward histograms give counts at each score.", ""])
        histograms = {"reference": packet["reference_histogram"]}
        histograms.update({k: v["histogram"] for k, v in packet["arms"].items()})
        for name, hist in histograms.items():
            lines.append(f"- {name} " + ", ".join(
                f"{score} ({hist[score]})" for score in sorted(hist, key=score_value)
            ))
        lines.extend(["", "Exact stopping wealth", "",
                      f"- Pass `{process['pass_wealth']}`", f"- Worse `{process['worse_wealth']}`"])
    return "\n".join(lines)


def floor_table(state, registered):
    policy = state["floors"]
    waived = {r["payload"]["floor"]: r for r in state["waivers"]}
    aliases = {
        "training_min": "data_nevergrad.training_min",
        "elite_reference_min": "data_nevergrad.elite_reference_min",
        "fit_passes": "fit.fit_passes",
        "live_iterations": "flowttd.live_iterations_min",
    }
    waived.update({aliases[k]: v for k, v in list(waived.items()) if k in aliases})
    used = state.get("observed_floors", {})
    rows = {}
    for section, settings in policy.items():
        if not isinstance(settings, dict) or section == "changes_from_v4_v5":
            continue
        for key, bound in settings.items():
            if not key.startswith("_"):
                path = f"{section}.{key}"
                rows[path] = dict(
                    bound=bound,
                    registered_bound=registered[section][key],
                    waiver=waived.get(path),
                    used=used.get(key),
                    selected=None,
                    observed=None,
                )

    def setrow(path, selection=None, observation=None):
        rows[path].update(selected=selection, observed=observation, used=observation)

    elapsed = state["contract"]["budget"]["wall_seconds"]
    mode = state["contract"].get("capture")
    if mode:
        for key in ("statistics", "or_better", "mmd_features", "resamples", "copy_fraction_max",
                    "validity_min", "distinct_class_fraction_min", "bins_max"):
            rows.pop("capture." + key, None)
        for name in ("mode", "margin", "reference_noise", "verdict", "decision",
                     "validity", "copy_fraction", "distinct_class_fraction"):
            rows["capture." + name] = dict(bound=None, registered_bound=None,
                                            waiver=None, selected=None, observed=None, used=None)
        rows["capture.parent_sampling"]["bound"] = "uniform_with_replacement"
        setrow("capture.mode", mode)
        setrow("capture.margin", state["contract"]["capture_margin"])
    storage = state["contract"].get("ledger_storage")
    if storage:
        rows["ledger_storage"] = dict(bound=None, registered_bound=None, waiver=None,
                                     selected=storage, observed=storage, used=storage)
    rule = state["contract"].get("parent_selection")
    if rule:
        rows["flowttd.parent_selection"] = dict(bound=None, registered_bound=None, waiver=None,
                                                selected=rule, observed=rule, used=rule)
    history = state.get("history", [])
    results = state.get("results", {})
    previous_buffer_refit = 0
    setrow(
        "marvin_llm.always_loaded_tokens_max",
        policy["marvin_llm"]["always_loaded_tokens_max"],
        state["prompt_receipt"]["always_loaded_tokens"],
    )
    for row in history:
        action = row["action"]
        cfg = row.get("settings", {})
        result = row.get("result", {})
        if action in ("fit", "refit"):
            architecture = result.get("architecture", {})
            for name in ("width", "depth", "heads"):
                configured = cfg.get(name)
                for suffix in ("min", "default"):
                    setrow(
                        f"flow_model.{name}_{suffix}",
                        configured,
                        architecture.get(name),
                    )
            setrow(
                "flow_model.backend",
                cfg.get("model"),
                architecture.get("model"),
            )
            setrow(
                "flow_model.positional_encoding",
                observation=architecture.get("positional_encoding"),
            )
            # This optional architecture setting has no registered floor.
            if "endpoint_skip" in architecture:
                rows["flow_model.endpoint_skip"] = dict(
                    bound=None, registered_bound=None, waiver=None,
                    selected=cfg.get("endpoint_skip"),
                    observed=architecture["endpoint_skip"],
                    used=architecture["endpoint_skip"],
                )
            elif "architecture" in result:
                rows.pop("flow_model.endpoint_skip", None)
            n = result.get("training_rows")
            planned = cfg.get("updates")
            batch = cfg.get("batch_size")
            count = result.get("examples_processed")
            setrow(
                f"fit.{action}_passes",
                planned * batch / n if planned and batch and n else None,
                count / n if n and count is not None else None,
            )
            for k, setting in (
                ("batch_default", "batch_size"),
                ("batch_min", "batch_size"),
                ("lr_default", "lr"),
                ("validation_block_min", "block_updates"),
            ):
                setrow(
                    "fit." + k,
                    cfg.get(setting),
                    cfg.get(setting) if result.get("updates") else None,
                )
        elif action == "screen":
            for name in ("corruption", "effective_radius", "corruption_count"):
                path = "sampling." + name
                if name in result:
                    rows[path] = dict(bound=None, registered_bound=None, waiver=None,
                                      selected=cfg.get(name), observed=result[name], used=result[name])
                elif "sampler" in result:
                    rows.pop(path, None)
            setrow(
                "sampling.local_move_default",
                cfg.get("local_move"),
                result.get("sampler", {}).get("local_move"),
            )
            for k, setting in (
                ("steps_min", "steps"),
                ("radius_grid", "radius_grid"),
                ("radius_sweep_parents", "parents"),
                ("radius_sweep_children", "children"),
                ("probe_draws", "draws"),
            ):
                setrow(
                    "sampling." + k,
                    cfg.get(setting),
                    cfg.get(setting) if result.get("complete") else None,
                )
            setrow(
                "sampling.step_check",
                policy["sampling"]["step_check"],
                result.get("resolution"),
            )
            setrow(
                "sampling.radius_criterion",
                policy["sampling"]["radius_criterion"],
                result.get("radius_sweep", {}).get("criterion"),
            )
        elif action == "capture_verdict":
            setrow("capture.verdict", cfg.get("verdict"), result.get("verdict"))
        elif action == "capture" and mode:
            setrow("capture.verdict")
            setrow("capture.panel_draws", cfg.get("draws"), result.get("draws", 0))
            alpha = result.get("capture_allocation", {}).get("alpha")
            setrow("capture.alpha", alpha, alpha)
            packet = result.get("evidence", {})
            setrow("capture.reference_noise", None, packet.get("reference_noise"))
            setrow("capture.reference_runs_min", policy["capture"]["reference_runs_min"],
                   packet.get("reference_runs"))
            setrow("capture.parent_sampling", "uniform_with_replacement", result.get("parent_sampling"))
            for name in ("decision", "validity", "copy_fraction", "distinct_class_fraction"):
                setrow("capture." + name, None, result.get(name))
        elif action == "capture":
            if "packing_rms" in result:
                setrow("capture.packing_rms", policy["capture"]["packing_rms"], result["packing_rms"])
            if "histogram_test" in policy["capture"]:
                setrow(
                    "capture.histogram_test",
                    policy["capture"]["histogram_test"],
                    result.get("histogram_test"),
                )
            for k, field in (
                ("validity_min", "validity"),
                ("distinct_class_fraction_min", "distinct_class_fraction"),
                ("copy_fraction_max", "copy_fraction"),
                ("panel_draws", "draws"),
            ):
                setrow(
                    "capture." + k,
                    cfg.get("draws") if k == "panel_draws" else policy["capture"][k],
                    result.get(field),
                )
            if "resamples" in policy["capture"]:
                if "parent_sampling" in policy["capture"]:
                    setrow("capture.parent_sampling", policy["capture"]["parent_sampling"], result.get("parent_sampling"))
                for name, field in (("resamples", "resamples"), ("alpha", "alpha"),
                                    ("bins_max", "bins"), ("reference_runs_min", "reference_runs"),
                                    ("bin_expected_count_min", "minimum_expected_count")):
                    setrow("capture." + name, policy["capture"][name], result.get(field))
            else:
                setrow("capture.margin", policy["capture"]["margin"], result.get("mmd_margin"))
        elif action == "group_probe":
            setrow(
                "flowttd.informative_fraction_min",
                policy["flowttd"]["informative_fraction_min"],
                result.get("informative_fraction"),
            )
        elif action == "trial":
            setrow(
                "smac3.trial_iterations",
                cfg.get("iterations"),
                result.get("iterations"),
            )
            setrow(
                "smac3.trusted_trials",
                policy["smac3"]["trusted_trials"],
                result.get("observed_trials"),
            )
        elif action == "live":
            for refit in result.get("buffer_refits", []):
                position = refit["iteration"]
                setrow(
                    "flowttd.refit_interval", policy["flowttd"]["refit_interval"],
                    position - previous_buffer_refit,
                )
                previous_buffer_refit = position
                plan = refit["settings"]
                setrow(
                    "fit.refit_passes",
                    plan["updates"] * plan["batch_size"] / refit["training_rows"],
                    refit["completed_passes"],
                )
            setrow("flowttd.block_max", cfg.get("iterations"), result.get("iterations"))
            setrow(
                "flowttd.live_iterations_min",
                policy["flowttd"]["live_iterations_min"],
                state.get("live_iterations"),
            )
        elif action == "acquire":
            for k in ("data_share_min", "data_share_default", "data_share_max"):
                setrow(
                    "budget." + k,
                    cfg.get("share"),
                    sum(
                        e.get("wall_seconds", 0)
                        for e in history
                        if e["action"] == "acquire"
                    )
                    / elapsed,
                )
        if row.get("smac3", {}):
            advice_id = row["smac3"].get("advice_id")
            if advice_id:
                setrow("smac3.apply_by", "advice_id", advice_id)
    data = results.get("acquire", {})
    if "training" in data:
        training = data["training"]
        setrow(
            "data_nevergrad.elite_reference_min",
            policy["data_nevergrad"]["elite_reference_min"],
            len(data.get("elite_reference", [])),
        )
        if 'train_per_run_max' in policy['data_nevergrad'] and 'split_run_counts' in data:
            from collections import Counter
            for key, splits in (('train_per_run_max', ('training','holdout')), ('reference_per_run_max', ('elite_reference',))):
                observed = max((max(Counter(r['root'] for r in data.get(split, []) if r.get('origin')!='marvin').values(), default=0) for split in splits), default=0)
                setrow('data_nevergrad.'+key, policy['data_nevergrad'][key], observed)
            setrow('data_nevergrad.elite_reference_runs_min', policy['data_nevergrad']['elite_reference_runs_min'], data.get('split_run_counts', {}).get('elite_reference'))
        count = data.get("marvin_training_count", 0)
        setrow(
            "marvin_designs.training_fraction_max",
            policy["marvin_designs"]["training_fraction_max"],
            count / len(training) if training else None,
        )
        chance = results.get("pilot", {}).get("chance_score_counts", {})
        median = data.get("training_median")
        if chance and median is not None:
            setrow(
                "data_nevergrad.chance_quantile",
                policy["data_nevergrad"]["chance_quantile"],
                sum(
                    n
                    for v, n in chance.items()
                    if score_value(v) <= score_value(median)
                )
                / sum(chance.values()),
            )
    if "pilot_evaluations_min" in used:
        setrow(
            "pilot.evaluations_min",
            policy["pilot"]["evaluations_min"],
            used["pilot_evaluations_min"],
        )
    for row in rows.values():
        if row["used"] is not None and row["observed"] is None:
            row["observed"] = row["used"]
    return rows
