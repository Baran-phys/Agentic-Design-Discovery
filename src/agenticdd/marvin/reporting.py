"""Report registered settings, selections and physical observations separately."""

from agenticdd.contract import score_value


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
            for name in ("width", "depth", "heads"):
                configured = cfg.get(name)
                for suffix in ("min", "default"):
                    setrow(
                        f"flow_model.{name}_{suffix}",
                        configured,
                        result.get("architecture", {}).get(name),
                    )
            setrow(
                "flow_model.backend",
                cfg.get("model"),
                result.get("architecture", {}).get("model"),
            )
            setrow(
                "flow_model.positional_encoding",
                observation=result.get("architecture", {}).get("positional_encoding"),
            )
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
