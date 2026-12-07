"""SMAC ask/tell on host receipts. No numerical trial runs inside a free query."""

import math
from pathlib import Path
import tempfile

from agenticdd.contract import seed_for
from agenticdd.campaign_model import _RankedChallengers


def propose(action, state, task, settings):
    from ConfigSpace import Categorical, Configuration, ConfigurationSpace, Float
    from smac import AlgorithmConfigurationFacade, Scenario
    from smac.initial_design.sobol_design import SobolInitialDesign
    from smac.model.random_forest.random_forest import RandomForest
    from smac.runhistory.dataclasses import TrialInfo, TrialValue

    from agenticdd.core.flow import _fit
    from agenticdd.core.posttraining import _scope

    fit = action in ("fit", "refit")
    seed = seed_for({"seed": state["seed"]}, "smac4", action, state.get("codec")) % (
        2**31
    )
    space = ConfigurationSpace(seed=seed)
    space.add(Float("log10_lr", (-5.0, -2.0)))
    version = state["contract"].get("discovery_protocol")
    p = state["profile"]
    tune_radius = not fit and version not in (5, 6)
    if version == 6 and fit:
        from agenticdd.core.flow import _fit_rows

        n = len(_fit_rows(state, action == "refit"))
        batches = [
            b
            for b in (p["batch_min"], p["batch_default"], 2 * p["batch_default"])
            if b <= n * p["batch_fraction_max"]
        ]
        batches = sorted(set(batches))
        if not batches:
            raise ValueError("no batch_size meets the fit floors")
        space.add(Categorical("batch_size", batches))
    if version == 6 and action == "trial":
        grid = (
            state["results"]["screen"]
            .get("radius_sweep", {})
            .get("grid", p["radius_grid"])
        )
        space.add(Categorical("radius", grid))
        # Keep the verified slots in a development iteration constant. At the
        # minimum 16x8 geometry no other factorisation satisfies both floors.
        slots = settings["children"] * settings["groups"]
        children = [
            k for k in range(p["children"], slots // p["groups"] + 1) if slots % k == 0
        ]
        space.add(Categorical("children", children))
    if tune_radius:
        space.add(Float("radius", (0.05, 1.0)))
    scope = None
    if not fit:
        if tune_radius:
            scope = _scope(
                state, state["results"]["screen"]["sampler"], _fit(state), settings
            )
        else:
            # Trial execution verifies this receipt against the selected weights and radius.
            scope = state["results"]["capture"]["launch_digest"]
    history = state.get("history", [])
    observations = []
    if fit:
        # Lexicographic objective. The bounded monotone loss component
        # preserves loss ordering within each screen outcome.
        screens = {
            e["result"]["fit_checkpoint"]: e["result"]["plausible"]
            for e in history
            if e["action"] == "screen"
            and "fit_checkpoint" in e.get("result", {})
            and "plausible" in e["result"]
        }
        previous = _fit(state)
        for e in history:
            r = e.get("result", {})
            if (
                e["action"] not in ("fit", "refit")
                or not (r.get("complete") if version == 6 else r.get("plateau"))
                or r["checkpoint"] not in screens
            ):
                continue
            if version == 6 and (
                e["action"] != action
                or r.get("start_checkpoint") != previous.get("start_checkpoint")
            ):
                continue
            if r.get("corpus") != previous.get("corpus") or r[
                "architecture"
            ] != previous.get("architecture"):
                continue
            loss = r["best_loss"]
            cost = float(not screens[r["checkpoint"]]) + loss / (1 + loss)
            values = {"log10_lr": math.log10(r["settings"]["lr"])}
            if version == 6:
                if r["settings"]["batch_size"] not in batches:
                    continue
                values["batch_size"] = r["settings"]["batch_size"]
            observations.append((values, cost))
    else:
        for e in history:
            r = e.get("result", {})
            if (
                e.get("action") == "trial"
                and r.get("scope") == scope
                and r.get("complete")
                and r.get("trial_value") is not None
            ):
                cfg = e["settings"]
                if version == 6:
                    if (
                        not r.get("updates")
                        or r.get("iterations") != p["trial_iterations"]
                        or cfg["children"] * cfg["groups"]
                        != settings["children"] * settings["groups"]
                    ):
                        continue
                    if action == "live" and cfg["radius"] != settings["radius"]:
                        continue
                values = {"log10_lr": math.log10(cfg["lr"])}
                if version == 6 and action == "trial":
                    if cfg["radius"] not in grid or cfg["children"] not in children:
                        continue
                    values.update(radius=cfg["radius"], children=cfg["children"])
                if tune_radius:
                    values["radius"] = cfg["radius"]
                observations.append((values, -r["trial_value"]))
    observations = [
        (Configuration(space, values=values), target)
        for values, target in observations
        if -5 <= values["log10_lr"] <= -2
        and (version == 6 or 0.05 <= values.get("radius", 0.65) <= 1.0)
    ]
    with tempfile.TemporaryDirectory() as work:
        scenario = Scenario(
            space,
            n_trials=max(16, len(observations) + 2),
            seed=seed,
            output_directory=Path(work),
            deterministic=False,
        )
        design = (
            SobolInitialDesign(
                scenario, n_configs=0, additional_configs=[observations[0][0]]
            )
            if observations
            else SobolInitialDesign(scenario, n_configs=4, max_ratio=1.0)
        )
        optimizer = AlgorithmConfigurationFacade(
            scenario,
            target_function=None,
            initial_design=design,
            model=RandomForest(
                space,
                n_trees=16,
                min_samples_leaf=1,
                min_samples_split=2,
                n_jobs=1,
                seed=seed,
                log_y=False,
            ),
            random_design=AlgorithmConfigurationFacade.get_random_design(
                scenario, probability=0
            ),
            acquisition_maximizer=_RankedChallengers(space, challengers=128, seed=seed),
            intensifier=AlgorithmConfigurationFacade.get_intensifier(
                scenario, max_config_calls=1
            ),
            logging_level=False,
        )
        valid = len(observations)
        seen = set()
        for j, (prior, target) in enumerate(observations):
            optimizer.tell(
                TrialInfo(config=prior, seed=j), TrialValue(cost=target), save=False
            )
            seen.add(tuple(prior[k] for k in sorted(prior)))
        for _ in range(max(16, valid + 1)):
            config = optimizer.ask().config
            if tuple(config[k] for k in sorted(config)) not in seen:
                break
        else:
            raise ValueError("No unseen admissible SMAC configuration proposed")
    recipe = dict(settings, lr=10 ** float(config["log10_lr"]))
    if version == 6 and fit:
        recipe["batch_size"] = int(config["batch_size"])
        recipe["updates"] = max(
            p[action + "_updates"],
            math.ceil(n * p[action + "_passes"] / recipe["batch_size"]),
        )
    extra = {}
    if version == 6 and action == "trial":
        recipe["children"] = int(config["children"])
        recipe["groups"] = slots // recipe["children"]
        extra["equal_cost_geometries"] = [
            dict(children=k, groups=slots // k) for k in children
        ]
    if tune_radius or (version == 6 and action == "trial"):
        recipe["radius"] = float(config["radius"])
    return dict(
        **extra,
        optimizer="SMAC3",
        settings=recipe,
        observations=valid,
        scope=scope,
        trusted=valid >= p["trusted_trials"]
        if version == 6
        else False
        if fit
        else sum(
            1
            for e in history
            if e.get("action") == "trial"
            and e.get("result", {}).get("scope") == scope
            and e["result"].get("complete")
            and e["result"].get("updates", 0) > 0
        )
        >= state["profile"]["trusted_trials"],
    )
