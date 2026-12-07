"""SMAC3 advice for the next paid supervised refit after a closed capture.

The supervised weights and AdamW moments advance between fits. Their capture
outcomes describe successive warm starts and need not predict a causal effect
of a recipe. Only the host's next paid capture can admit the resulting model.
"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from agenticdd.contract import integer, recovery_training_arm, seed_for, validate_action
from agenticdd.training_validation import minimum_updates


def _fixed_settings(recipe):
    return {k: v for k, v in recipe.items() if k not in ("updates", "lr")}


def _shortfall(panel, arm, tolerance):
    """Signed count deficit for the rule that actually governed this panel."""
    if "distribution_by_arm" in panel:
        return panel["distribution_by_arm"][arm]["shortfall"]
    n = panel["capture_trials"]
    learned = panel["by_policy"][panel["arm_checkpoints"][arm]]["rate"]
    source = panel["source_rate"]
    control = max(panel["baseline_rate"], panel["zero_rate"])
    low, high = 0, n + 1
    while low < high:
        mid = (low + high) // 2
        rate = mid / n
        if source > 0 and rate + tolerance >= source and rate > control:
            high = mid
        else:
            low = mid + 1
    return low - round(learned * n)


def _explore_rate(lower, upper, excluded, seed, directory, minimum=1):
    """Ask SMAC's initial design to explore a gap at the minimum update cost."""
    from ConfigSpace import ConfigurationSpace, Float
    from smac import Scenario
    from smac.initial_design.sobol_design import SobolInitialDesign

    cuts = sorted({lower, upper} | {rate for updates, rate in excluded
                                    if updates == minimum and lower < rate < upper})
    gaps = sorted(zip(cuts, cuts[1:]), key=lambda ends: ends[1] - ends[0], reverse=True)
    for left, right in gaps:
        margin = (right - left) / 4
        if round(left + margin, 13) >= round(right - margin, 13):
            continue
        space = ConfigurationSpace(seed=seed)
        space.add(Float("log10_lr", (left + margin, right - margin)))
        scenario = Scenario(space, seed=seed, n_trials=2, output_directory=Path(directory))
        design = SobolInitialDesign(scenario, n_configs=2, max_ratio=1.)
        for config in design.select_configurations():
            rate = 10 ** float(config["log10_lr"])
            if (minimum, round(math.log10(rate), 12)) not in excluded:
                return rate
    raise ValueError("No distinct learning rate remains in the affordable SMAC fit space")


def suggest(state, max_updates):
    """Return a full fit recipe within the host's current update allowance.

    Search one update through 1024 (or the largest earlier update count), capped
    by affordability. Search one decade either side of the first learning rate,
    capped at one. Use log scales for both parameters. Keep architecture and
    batch size fixed. Only aggregate capture outcomes sharing the latest sampler,
    training data membership, and architecture can inform this suggestion.
    """
    from ConfigSpace import Configuration, ConfigurationSpace, Constant, Float, Integer
    from smac import AlgorithmConfigurationFacade, Scenario
    from smac.initial_design.sobol_design import SobolInitialDesign
    from smac.model.random_forest.random_forest import RandomForest
    from smac.runhistory.dataclasses import TrialInfo, TrialValue

    from agenticdd.campaign_model import _RankedChallengers

    integer(max_updates, "affordable fit updates", 1)
    contract = state["contract"]
    minimum = minimum_updates(contract)
    if max_updates < minimum:
        raise ValueError(f"Affordable allowance is below minimum fit updates ({minimum})")
    arm = recovery_training_arm(state)
    lineage = state["arms"][arm]["fit_lineage"]
    latest = lineage[-1]
    prior = latest["settings"]
    fixed = _fixed_settings(prior)
    largest_fit = max(entry["settings"]["updates"] for entry in lineage)
    limit = min(max_updates, max(1024, largest_fit))
    initial_lr = lineage[0]["settings"]["lr"]
    anchor = math.log10(initial_lr)
    lower = max(math.log10(math.nextafter(0., 1.)), anchor - 1)
    # A decade of subnormal rates can contain only a handful of distinct
    # floats. In that case include enough representable rates for another fit.
    numeric_floor = math.log10(initial_lr + 16 * (len(lineage) + 2) * math.ulp(initial_lr))
    upper = min(0., max(numeric_floor, anchor + 1))
    seed = seed_for(contract, "supervised-fit-adviser") % (2**32)
    space = ConfigurationSpace(seed=seed)
    space.add(Constant("updates", minimum) if limit == minimum else Integer("updates", (minimum, limit), log=True))
    # ConfigSpace rounds floating hyperparameters to 13 decimal places. Search
    # the logarithm so small, positive learning rates remain representable.
    space.add(Float("log10_lr", (lower, upper)))
    observations = []
    seen = set()
    panels = state["capture"]
    for panel in panels:
        i = panel["fit_round"]
        if not 1 <= i <= len(lineage) or panel["settings"] != panels[-1]["settings"]:
            continue
        if "distribution_by_arm" in panels[-1]:
            current = panels[-1]["distribution_by_arm"][arm]["registration"]
            historic = panel.get("distribution_by_arm", {}).get(arm, {}).get("registration", {})
            if historic.get("reference_hash") != current["reference_hash"]:
                continue
        fit = lineage[i - 1]
        recipe = fit["settings"]
        if (fit["checkpoint"] != panel["arm_checkpoints"].get(arm)
                or fit["source"] != latest["source"] or fit.get("added_keys") != latest.get("added_keys")
                or _fixed_settings(recipe) != fixed or not minimum <= recipe["updates"] <= limit):
            continue
        log_lr = math.log10(recipe["lr"])
        if not lower <= log_lr <= upper or i in seen:
            continue
        config = Configuration(space, {"updates": recipe["updates"], "log10_lr": log_lr})
        observations.append((i, config, _shortfall(panel, arm, contract["source_tolerance"])))
        seen.add(i)

    # Rebuild from committed receipts, so a preview and a restart at the same
    # revision return the same ask without mutable optimizer files.
    with TemporaryDirectory(prefix="agenticdd-fit-smac-") as directory:
        scenario = Scenario(space, name="capture-recovery", seed=seed,
                            n_trials=len(observations) + len(lineage) + 32,
                            deterministic=False, output_directory=Path(directory))
        if observations:
            design = SobolInitialDesign(scenario, n_configs=0, additional_configs=[observations[0][1]])
        else:
            design = SobolInitialDesign(scenario, n_configs=3, max_ratio=1.)
        model = RandomForest(space, n_trees=32, min_samples_split=2, min_samples_leaf=1,
                             min_impurity_decrease=0, log_y=False, seed=seed, n_jobs=1)
        optimizer = AlgorithmConfigurationFacade(
            scenario, target_function=None, initial_design=design, model=model,
            random_design=AlgorithmConfigurationFacade.get_random_design(scenario, probability=0),
            acquisition_maximizer=_RankedChallengers(space, challengers=256, seed=seed),
            intensifier=AlgorithmConfigurationFacade.get_intensifier(scenario, max_config_calls=1),
            logging_level=False,
        )
        for fit_round, config, shortfall in observations:
            # The round identifies the particular realized warm start and capture.
            optimizer.tell(TrialInfo(config=config, seed=fit_round), TrialValue(cost=shortfall), save=False)
        excluded = {(entry["settings"]["updates"], round(math.log10(entry["settings"]["lr"]), 12))
                    for entry in lineage if _fixed_settings(entry["settings"]) == fixed}
        for _ in range(16):
            config = optimizer.ask().config
            updates, log_lr = int(config["updates"]), float(config["log10_lr"])
            rate = 10 ** log_lr
            if (updates, round(math.log10(rate), 12)) not in excluded:
                recipe = dict(prior, updates=updates, lr=rate)
                validate_action("refit", recipe)
                return recipe
        rate = _explore_rate(lower, upper, excluded, seed, directory, minimum=minimum)
        recipe = dict(prior, updates=minimum, lr=rate)
        validate_action("refit", recipe)
        return recipe
