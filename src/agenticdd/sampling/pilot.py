"""Price pre-fit resources independently of a yet-unmeasured conditional sampler."""

from math import ceil

from agenticdd.sampling.fit import active_floor


def pilot_projection(
    state, pilot, source_seconds, source_draws, update_seconds, updates
):
    p = state["profile"]
    budget = state["contract"]["budget"]
    wall = budget["wall_seconds"]
    cpus, gpus = budget["cpu_count"], budget["gpu_count"]
    fit_seconds = max(active_floor(state, refit=False), update_seconds)
    pilot_seconds = pilot["elapsed_seconds"]
    source_share = state.get("source_share", p["source_share_default"])
    requirements = {
        "pilot": pilot_seconds / p["pilot_share_max"],
        "source": source_seconds / source_share,
        "fit": fit_seconds / p["fit_share"],
    }
    limiting = [stage for stage, seconds in requirements.items() if seconds > wall]
    minimum = max(requirements.values())
    # If two operator waivers set inconsistent shares, buying time cannot
    # create a fit bucket large enough to hold its fractional active floor.
    incompatible = p["fit_active_share_min"] > p["fit_share"]
    suggested = None if incompatible else ceil(minimum)

    verified = pilot["median_verify_seconds"]
    learned = pilot["median_sample_seconds"]
    group_size = p["groups"] * p["children"]
    panel = ceil(p["panel_draws"] / group_size) * group_size
    live = group_size * p["live_iterations"]
    return dict(
        status="estimated_insufficient"
        if limiting
        else "pre_capture_estimated_affordable",
        limiting_pre_capture_stages=limiting,
        incompatible_fit_shares=incompatible,
        calibration_id=pilot["calibration_id"],
        suggested_wall_seconds=suggested,
        resource_basis=f"{cpus} allocated CPU(s), {gpus} allocated GPU(s)",
        allocated_cpu_seconds=cpus * suggested if suggested is not None else None,
        allocated_gpu_seconds=gpus * suggested if suggested is not None else None,
        pilot_seconds=pilot_seconds,
        source_evaluations=source_draws,
        source_seconds=source_seconds,
        minimum_fit_updates=updates,
        fit_seconds=fit_seconds,
        formal_capture_draws_by_arm={
            "learned": panel,
            "zero": panel,
            "random_edit": panel,
        },
        nominal_formal_capture_seconds=panel * (learned + 3 * verified),
        live_proposals=live,
        frozen_control_proposals=live,
        unconditional_rate_live_projection_seconds=2 * live * (learned + verified),
        full_qualification_seconds=None,
        caveat=(
            "Source time projects the pilot's distinct yield and excludes optimizer overhead. "
            "Fit time excludes validation. Conditional capture and live rates require an "
            "actual launch measurement, including selection, controls, verification and NFT "
            "updates. Their unconditional-rate projections do not price full qualification."
        ),
    )
