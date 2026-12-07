"""Read-only SMAC3 advice for a registered, deterministic N=21 development panel.

Each completed radius supplies one measured aggregate utility over the same five
fits. The host owns the ordered history, scientific endpoint, and expenditure.
An ask only exists in a disposable SMAC run and never dispatches an evaluation.
"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory


RADIUS_BOUNDS = (0.01, 0.28)
MIN_MODEL_RADII = 3


def _radius(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("radius must be numeric")
    if not RADIUS_BOUNDS[0] <= value <= RADIUS_BOUNDS[1]:
        raise ValueError(f"radius must be numeric and within {RADIUS_BOUNDS}")
    # ConfigSpace represents continuous configuration values to 13 decimals.
    return round(float(value), 13)


def _observations(history, seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    measured = {}
    for row in history:
        radius = _radius(row["radius"])
        if radius in measured:
            raise ValueError("duplicate radius on this fixed development panel")
        utility = row["utility"]
        if isinstance(utility, bool) or not isinstance(utility, (int, float)) or not math.isfinite(utility):
            raise ValueError("utility must be a finite number")
        measured[radius] = float(utility)
    return measured


def _prediction(radius, count):
    return {
        "radius": radius,
        "distinct_radii": count,
        "status": "insufficient_history",
        "units": "gate_aware_development_utility",
        "predicted_utility": None,
        "surrogate_std": None,
        "uncertainty_kind": None,
    }


def _advise(measured, *, seed, limit, query_radius, exclude=()):
    try:
        from ConfigSpace import Configuration, ConfigurationSpace, Float
        from smac import AlgorithmConfigurationFacade, Scenario
        from smac.acquisition.maximizer.random_search import RandomSearch
        from smac.initial_design.sobol_design import SobolInitialDesign
        from smac.model.random_forest.random_forest import RandomForest
        from smac.runhistory.dataclasses import TrialInfo, TrialValue
    except ImportError as exc:
        raise ImportError("Install the adviser with pip install 'agenticdd[smac]'") from exc

    class SortedRandomSearch(RandomSearch):
        """Use SMAC's EI-ranked random pool as the one-dimensional maximizer."""

        def _maximize(self, previous_configs, n_points):
            return super()._maximize(previous_configs, n_points, _sorted=True)

    count = len(measured)
    with TemporaryDirectory(prefix="agenticdd-smac-") as temporary:
        space = ConfigurationSpace(seed=seed)
        space.add(Float("radius", bounds=RADIUS_BOUNDS, default=0.08))
        scenario = Scenario(space, name="frozen-panel", seed=seed, n_trials=limit,
                            deterministic=True, output_directory=Path(temporary))
        # Seed the design with observed coordinates once enough measurements
        # exist. The selector skips these completed configurations and fits EI.
        configs = [Configuration(space, {"radius": radius}) for radius in measured]
        if count >= MIN_MODEL_RADII:
            design = SobolInitialDesign(scenario, n_configs=0, additional_configs=[configs[0]])
        else:
            design = SobolInitialDesign(scenario, n_configs=min(MIN_MODEL_RADII + len(exclude), limit), max_ratio=1.0)
        model = RandomForest(space, n_trees=32, min_samples_split=2, min_samples_leaf=1,
                             min_impurity_decrease=0, log_y=False, seed=seed, n_jobs=1)
        encoder = AlgorithmConfigurationFacade.get_runhistory_encoder(scenario)
        optimizer = AlgorithmConfigurationFacade(
            scenario,
            target_function=None,
            model=model,
            initial_design=design,
            runhistory_encoder=encoder,
            random_design=AlgorithmConfigurationFacade.get_random_design(scenario, probability=0),
            acquisition_maximizer=SortedRandomSearch(space, challengers=512, seed=(seed + count) % 2**32),
            intensifier=AlgorithmConfigurationFacade.get_intensifier(scenario, max_config_calls=1),
            logging_level=False,
        )
        for config, utility in zip(configs, measured.values()):
            # Zero labels the single fixed panel, not a simulator or optimizer seed.
            optimizer.tell(TrialInfo(config=config, seed=0), TrialValue(cost=-utility), save=False)
        origin = None
        if query_radius is None:
            space.seed((seed + count) % 2**32)
            config = optimizer.ask().config
            while float(config["radius"]) in exclude:
                config = optimizer.ask().config
            query_radius = float(config["radius"])
            origin = config.origin
        else:
            config = Configuration(space, {"radius": query_radius})
        result = _prediction(query_radius, count)
        if origin is not None:
            result["origin"] = origin
        if count >= MIN_MODEL_RADII:
            # The adaptive ask just trained this model on the encoded history.
            # A pure prediction trains it explicitly, using the identical rows.
            if origin is None:
                x, cost = encoder.transform()
                model.train(x, cost)
            mean, variance = model.predict(config.get_array().reshape(1, -1))
            result.update(status="fitted", predicted_utility=-float(mean.item()),
                          surrogate_std=math.sqrt(float(variance.item())),
                          uncertainty_kind="uncalibrated_forest_tree_standard_deviation")
        return result


def suggest(history, *, seed, limit, exclude=()):
    """Preview the next radius from the completed trials in this single study."""
    measured = _observations(history, seed)
    excluded = {_radius(value) for value in exclude}.difference(measured)
    if type(limit) is not int or len(measured) + len(excluded) >= limit:
        raise ValueError("limit must exceed the number of completed and excluded radii")
    return _advise(measured, seed=seed, limit=limit, query_radius=None, exclude=excluded)


def predict(history, *, radius, seed):
    """Estimate the gate-aware aggregate utility and descriptive forest spread."""
    radius = _radius(radius)
    measured = _observations(history, seed)
    if len(measured) < MIN_MODEL_RADII:
        return _prediction(radius, len(measured))
    return _advise(measured, seed=seed, limit=len(measured) + 1, query_radius=radius)
