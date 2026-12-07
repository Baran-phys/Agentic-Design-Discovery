"""Small policy for exercising AgenticDD's control flow without certification."""

from copy import deepcopy


def policy(registered):
    result = deepcopy(registered)
    settings = {
        "budget": dict(
            pilot_share_max=0.15,
            data_share_default=0.25,
            other_share=0.10,
            sampling_share_max=0.15,
            reserve_min_seconds=2,
            flowttd_share_min=0.15,
        ),
        "pilot": dict(evaluations_min=24, chance_valid_min=24),
        "data_nevergrad": dict(
            training_min=64,
            training_per_site=1,
            holdout_min=16,
            elite_reference_min=40,
            elite_reference_runs_min=20,
            run_evaluations_min=16,
            run_evaluations_per_site=0,
            chance_quantile=0.5,
        ),
        "flow_model": dict(
            width_min=32,
            width_default=32,
            depth_min=2,
            depth_default=2,
            heads_min=4,
            heads_default=4,
        ),
        "fit": dict(
            fit_passes=2,
            refit_passes=1,
            batch_min=4,
            batch_default=4,
            validation_block_min=4,
        ),
        "sampling": dict(
            steps_min=2,
            steps_default_max=4,
            radius_grid=[0.1, 0.3],
            radius_sweep_parents=8,
            radius_sweep_children=2,
            probe_draws=8,
            step_check={
                "rule": "point_estimate",
                "histogram_distance_max": 0.02,
                "draws_min": 16,
            },
        ),
        "capture": dict(panel_draws=32, resamples=40),
        "flowttd": dict(
            groups=4,
            children=4,
            refit_interval=2,
            live_iterations_min=5,
            block_default=3,
            block_tuning=2,
        ),
        "smac3": dict(trial_iterations=2, trusted_trials=2),
    }
    for component, values in settings.items():
        result[component].update(values)
    result["status"] = "Development rehearsal only; certification disabled"
    return result
