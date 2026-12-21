"""Numerical policy shared by the protocol 6 host and its stage workers."""

from fractions import Fraction
from math import floor

from agenticdd.contract import score_value


def project(grouped):
    """Project the grouped, signed policy into the worker parameter names."""
    b, pilot = grouped["budget"], grouped["pilot"]
    model, fit, sampler = grouped["flow_model"], grouped["fit"], grouped["sampling"]
    capture, live, smac = grouped["capture"], grouped["flowttd"], grouped["smac3"]
    if sampler["local_move_default"] != "none":
        raise ValueError("sampling.local_move_default must be 'none'")
    p = {
        "version": grouped["version"],
        **{k: v for k, v in grouped["data_nevergrad"].items() if not k.startswith("_")},
        "pilot_share_max": b["pilot_share_max"],
        "source_share_min": b["data_share_min"],
        "source_share_default": b["data_share_default"],
        "source_share_max": b["data_share_max"],
        "fit_share": b["fit_share"],
        "screen_share_max": b["sampling_share_max"],
        "capture_share": b["capture_share"],
        "other_share": b["other_share"],
        "post_share_min": b["flowttd_share_min"],
        "reserve_share": b["reserve_share"],
        "reserve_min_seconds": b["reserve_min_seconds"],
        "pilot_evaluations_min": pilot["evaluations_min"],
        "chance_valid_min": pilot["chance_valid_min"],
        "enumerate_multiple": pilot["enumerate_multiple"],
        "width": model["width_min"],
        "depth": model["depth_min"],
        "heads": model["heads_min"],
        "width_default": model["width_default"],
        "depth_default": model["depth_default"],
        "heads_default": model["heads_default"],
        **{
            k: fit[k]
            for k in (
                "fit_passes",
                "refit_passes",
                "batch_min",
                "batch_default",
                "batch_fraction_max",
                "lr_default",
                "validation_block_min",
            )
        },
        # Protocol 6 prices updates from actual passes. These are unit lower bounds only.
        "fit_updates": 1,
        "refit_updates": 1,
        "steps": sampler["steps_min"],
        "steps_default_max": sampler["steps_default_max"],
        "local_move_default": sampler["local_move_default"],
        "resolution_draws": sampler["step_check"]["draws_min"],
        "histogram_distance_max": sampler["step_check"]["histogram_distance_max"],
        "radius_grid": sampler["radius_grid"],
        "radius_sweep_parents": sampler["radius_sweep_parents"],
        "radius_sweep_children": sampler["radius_sweep_children"],
        "screen_draws": sampler["probe_draws"],
        "marvin_fraction_max": grouped["marvin_designs"][
            "training_fraction_max"
        ],
        **{
            k: capture[k]
            for k in (
                "activity_fraction",
                "panel_draws",
                "validity_min",
                "copy_fraction_max",
                "distinct_class_fraction_min",
                "escalation_after_failed_panels",
            )
        },
        **{
            k: live[k]
            for k in (
                "children",
                "groups",
                "refit_interval",
                "block_default",
                "block_tuning",
                "block_max",
                "collapse_window_children",
                "collapse_distinct_class_fraction_min",
            )
        },
        "informative_fraction": live["informative_fraction_min"],
        "live_iterations": live["live_iterations_min"],
        "trial_iterations": smac["trial_iterations"],
        "trusted_trials": smac["trusted_trials"],
    }
    if "resamples" in capture:
        if "plausibility_role" in capture:
            if capture["plausibility_role"] != "report_only":
                raise ValueError("invalid capture.plausibility_role")
            p["plausibility_role"] = capture["plausibility_role"]
        if "parent_sampling" in capture:
            if capture["parent_sampling"] != "uniform_without_replacement":
                raise ValueError("capture.parent_sampling must be uniform_without_replacement")
            p["parent_sampling"] = capture["parent_sampling"]
        if "packing_rms" in capture:
            p["packing_rms"] = capture["packing_rms"]
        for k in (
            "resamples",
            "bins_max",
            "bin_expected_count_min",
            "reference_runs_min",
        ):
            if type(capture[k]) is not int or capture[k] < (
                2 if k == "reference_runs_min" else 1
            ):
                raise ValueError(f"invalid capture.{k}")
            p[k] = capture[k]
        if not 0 < capture["alpha"] < 1:
            raise ValueError("invalid capture.alpha")
        p["alpha"] = capture["alpha"]
        return p
    p["mmd_multiplier"] = capture["margin"]["multiplier"]
    if "histogram_test" in capture:
        test = capture["histogram_test"]
        if (
            test["rule"] != "covariance_chi_square"
            or not 0 < test["alpha"] < 1
            or type(test["bin_expected_count_min"]) is not int
            or test["bin_expected_count_min"] < 1
        ):
            raise ValueError("invalid capture.histogram_test policy")
        p["histogram_test"] = dict(test)
        p["bin_expected_count_min"] = test["bin_expected_count_min"]
    else:
        # Historical protocol-six ledgers pinned the per-bin rule and its plot settings.
        p["bin_expected_count_min"] = grouped["report"]["bin_expected_count_min"]
        p["pull_bound"] = max(grouped["report"]["pull_bands"])
    return p


def per_run_candidates(rows, cap):
    """Spend each run’s contribution on its best distinct eligible objects."""
    from collections import defaultdict

    kept, seen, per_root = [], set(), defaultdict(set)
    for row in sorted(rows, key=lambda r: (-score_value(r["score"]), r["key"])):
        key, root = row["key"], row["root"]
        slots = per_root[root]
        if not row.get("valid", True) or key in slots or len(slots) >= cap:
            continue
        slots.add(key)
        if key not in seen:
            kept.append(row)
            seen.add(key)
    return kept


def split_elites(
    public, validation, reference, marvin, profile, training_size=None
):
    """Set one exact training threshold, then apply it to independent runs."""
    if "train_per_run_max" in profile:
        public = per_run_candidates(public, profile["train_per_run_max"])
        validation = per_run_candidates(validation, profile["train_per_run_max"])
        reference = per_run_candidates(reference, profile["reference_per_run_max"])
    ordered = sorted(public, key=lambda row: (-score_value(row["score"]), row["key"]))
    training = ordered[: floor(len(ordered) * profile["elite_fraction"])]
    threshold = training[-1]["score"] if training else None
    blocked = {r["key"] for r in validation} | {r["key"] for r in reference}
    existing = {r["key"] for r in public} | blocked

    def qualifies(row):
        return (
            threshold is not None
            and row.get("valid", True)
            and score_value(row["score"]) >= score_value(threshold)
        )

    accepted = []
    limit = Fraction(str(profile["marvin_fraction_max"]))
    cap = len(training) if limit == 1 else floor(len(training) * limit / (1 - limit))
    if training_size is not None:
        cap = min(cap, floor(training_size * limit))
    for row in sorted(
        marvin, key=lambda r: (-score_value(r["score"]), r["key"] or "")
    ):
        if len(accepted) >= cap:
            break
        if qualifies(row) and row["key"] not in existing:
            accepted.append({**row, "origin": "marvin", "root": "marvin"})
            existing.add(row["key"])
    if training_size is not None:
        training = training[: max(0, training_size - len(accepted))]
    return dict(
        training=training + accepted,
        elite_threshold=threshold,
        holdout=[r for r in validation if qualifies(r)],
        elite_reference=[r for r in reference if qualifies(r)],
        marvin_training_count=len(accepted),
    )


def pilot_price(
    state, pilot, n, holdout, source_rate, distinct, initial_updates, refit_updates
):
    """Project actual floor counts using the pilot's measured serial kernel rates."""
    from math import ceil

    p = state["profile"]
    budget = state["contract"]["budget"]
    total = budget["wall_seconds"]
    reserve = max(p["reserve_min_seconds"], total * p["reserve_share"])
    length = max(
        p["run_evaluations_min"],
        p["run_evaluations_per_site"] * state.get("dimension", 1),
    )
    # Without a separate reference-yield estimate, use the training elite fraction.
    source_draws = (
        ceil(
            (n + holdout + p["elite_reference_min"]) / (p["elite_fraction"] * distinct)
        )
        + 8 * length
    )
    new_data = "train_per_run_max" in p
    source_detail = {}
    if new_data:
        caps = p["train_per_run_max"], p["reference_per_run_max"]
        yield_fraction = p["elite_fraction"] * distinct
        estimates = dict(
            training=ceil(n / (caps[0] * yield_fraction)),
            holdout=ceil(holdout / (caps[0] * yield_fraction)),
            elite_reference=max(
                p["elite_reference_runs_min"],
                ceil(p["elite_reference_min"] / (caps[1] * yield_fraction)),
            ),
            probe_holdout=8,
        )
        source_draws = length * sum(estimates.values())
        source_detail = dict(
            source_runs_by_split=estimates, source_workers=budget["cpu_count"]
        )
        if pilot.get("median_nft_update_seconds", 0) <= 0:
            return dict(
                status="incomplete_calibration", reason="NFT update time is missing"
            )
    initial_fit = initial_updates * pilot["median_fit_update_seconds"]
    verify = pilot["median_verify_seconds"]
    sample = pilot["median_sample_seconds"]
    positions = (
        len(p["radius_grid"]) * p["radius_sweep_parents"] * p["radius_sweep_children"]
    )
    screen = (positions + p["screen_draws"]) * (sample + 3 * verify) + p[
        "resolution_draws"
    ] * (3 * sample + 2 * verify)
    capture = p["panel_draws"] * (sample + verify)
    panel_pricing = {}
    if "capture" in state["contract"]:
        base = capture
        capture = p["panel_draws"] * (2 * sample + 3 * verify)
        panel_pricing["capture_cost_ratio"] = capture / base if base else 1
    live = p["children"] * p["groups"] * p["live_iterations"]
    # Qualification ends at its iteration floor. Continuing discovery refits
    # at that boundary too, if it coincides with a scheduled buffer refit.
    final_refit = new_data and (state.get("mode") == "discovery" or bool(state.get("open_ended")))
    refits = (p["live_iterations"] - (0 if final_refit else 1)) // p["refit_interval"]
    post = (
        live * (sample + verify)
        + refits * refit_updates * pilot["median_fit_update_seconds"]
    )
    if new_data:
        nft = p["live_iterations"] * pilot["median_nft_update_seconds"]
        post += nft
        source_detail.update(
            nft_seconds=nft,
            refit_seconds=refits * refit_updates * pilot["median_fit_update_seconds"],
        )
    source = source_draws * source_rate / (budget["cpu_count"] if new_data else 1)
    before = pilot.get("elapsed_seconds", 0) + source + initial_fit + screen + capture
    costs = {
        "pilot": (pilot.get("elapsed_seconds", 0), p["pilot_share_max"]),
        "data": (source, state.get("source_share") or p["source_share_default"]),
        "fit": (initial_fit, p["fit_share"]),
        "sampling": (screen, p["screen_share_max"]),
        "capture": (capture, p["capture_share"]),
    }
    required = max(
        [t / share for t, share in costs.values()]
        + [
            (before + post) / (1 - p["reserve_share"]),
            before + post + p["reserve_min_seconds"],
            before / (1 - p["post_share_min"] - p["reserve_share"]),
            (before + p["reserve_min_seconds"]) / (1 - p["post_share_min"]),
        ]
    )
    if "exact_timing" in state and state["contract"]["discovery_protocol"] == 6:
        from agenticdd.core import exact

        seconds = state["exact_timing"]["seconds"]
        reserve += exact.reserve(total, seconds)[0]
        initial = state["contract"]["verifier"].get("median_seconds_per_exact_check")
        required = max(required, exact.minimum_wall(p, seconds, before, post, admission_seconds=initial))
    return dict(
        status="estimated_insufficient" if required > total else "estimated_affordable",
        calibration_id=pilot["calibration_id"],
        suggested_wall_seconds=ceil(required),
        reserve_seconds=reserve,
        **source_detail,
        source_evaluations=source_draws,
        source_seconds=source,
        minimum_fit_updates=initial_updates,
        fit_seconds=initial_fit,
        screen_sweep_slots=3 * positions,
        screen_seconds=screen,
        planned_capture_seconds=capture,
        **panel_pricing,
        live_proposals=live,
        refits=refits,
        refit_updates=refit_updates,
        nominal_post_seconds=post,
        allocated_cpu_seconds=ceil(required * budget["cpu_count"]),
        allocated_gpu_seconds=ceil(required * budget["gpu_count"]),
        caveat=(
            "Assumes each run fills its cap and an elite fraction of its retained entries qualifies. Data time extrapolates pilot verification at ideal worker scaling; optimizer, IPC and serial ledger overhead are additional. Refit and NFT time use pilot measurements, one NFT update per iteration, and a constant-size buffer. Extra trials and repeat panels cost additional time."
            if new_data
            else "Projects observed distinct yield at the elite fraction, a single candidate checkpoint, and a passing panel. Excludes validation, NFT update time, optional trials and repeat panels."
        ),
    )
