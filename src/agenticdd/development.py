"""Fixed-horizon recipe trials on a frozen development checkpoint and parent archive."""
from contextlib import closing
from copy import deepcopy

from agenticdd import cycle, local_actions, stages, success
from agenticdd.contract import CLOSED_CAPTURE_PHASES, capture_recovery_pending, digest, integer, keys, number, recovery_training_arm, score_value, seed_for


def frozen_sampler(config, captured, contract):
    """Reconstruct the numerical sampler from its capture and a frozen-parent trial recipe."""
    sampler = dict(captured)
    sampler.update({k: config[k] for k in ("sampler", "steps") if k in config})
    if sampler["sampler"] != "pcfm":
        sampler.pop("constraints", None)
    if "constraint_index" in config:
        options = contract.get("constraint_options", [contract["constraints"]])
        index = config["constraint_index"]
        integer(index, "constraint index", 0)
        if index >= len(options):
            raise ValueError("Unknown contract constraint option")
        sampler["constraints"] = options[index]
    return sampler


class FrozenParentStrategy:
    """FlowTTD samples development parents with common random numbers at a fixed horizon."""
    version = "frozen-parent-development-v1"

    def validate(self, contract, space):
        description = space.to_serialized_dict()
        limits = {}
        for field in description["hyperparameters"]:
            name, kind = field["name"], field["type"]
            if kind in ("uniform_int", "uniform_float"):
                values = [field["lower"], field["upper"]]
            elif kind in ("ordinal", "categorical"):
                values = field["sequence"] if kind == "ordinal" else field["choices"]
            elif kind == "constant":
                values = [field["value"]]
            else:
                raise ValueError(f"Unsupported frozen-parent parameter type for {name}")
            limits[name] = values
            if name == "radius":
                for value in values:
                    number(value, "parent perturbation radius", 0, 1, strict=True)
            elif name == "sampler":
                if any(value not in ("midpoint", "pcfm", "categorical") for value in values):
                    raise ValueError("Unsupported frozen-parent sampler")
            elif name == "local_action":
                if 'local_actions' not in contract or kind not in ('constant', 'ordinal', 'categorical'):
                    raise ValueError('Local action recipes require a signed menu of named choices')
                for value in values:
                    local_actions.option(contract, value)
            elif name == "group_size" and success.enabled(contract):
                if kind == 'uniform_float' or any(type(v) is not int or not 2 <= v <= contract['research']['horizon'] for v in values):
                    raise ValueError('The development panel must contain at least one full sibling group')
            elif name in ("steps", "constraint_index"):
                low, high = (1, 4096) if name == "steps" else (
                    0, len(contract.get("constraint_options", [contract["constraints"]])) - 1
                )
                if kind == "uniform_float" or any(type(v) is not int or not low <= v <= high for v in values):
                    raise ValueError(f"Expected integral {name} in the registered range [{low}, {high}]")
            else:
                raise ValueError(f"Unsupported frozen-parent recipe parameter: {name}")
        if "radius" not in limits or space.parent_conditions_of["radius"]:
            raise ValueError("Every recipe must declare its parent perturbation radius")

        def implies_pcfm(condition):
            if condition["type"] in ("AND", "OR"):
                parts = (implies_pcfm(c) for c in condition["conditions"])
                return any(parts) if condition["type"] == "AND" else all(parts)
            if condition.get("parent") != "sampler":
                return False
            if condition["type"] == "EQ":
                return condition["value"] == "pcfm"
            return condition["type"] == "IN" and set(condition["values"]) == {"pcfm"}

        if "constraint_index" in limits:
            fixed_pcfm = limits.get("sampler") == ["pcfm"] and not space.parent_conditions_of["sampler"]
            restricted = any(implies_pcfm(c) for c in description["conditions"] if c["child"] == "constraint_index")
            if not fixed_pcfm and not restricted:
                raise ValueError("constraint_index requires a PCFM-only activation condition")

    def sampler(self, config, snapshot, contract, task):
        from agenticdd.contract import validate_action
        sampler = frozen_sampler(config, snapshot["sampler"], contract)
        validate_action("capture", sampler)
        if (sampler["sampler"] == "categorical") != bool(getattr(task, "categorical_sizes", None)):
            raise ValueError("Development sampler is incompatible with the captured policy representation")
        number(config["radius"], "radius", 0, 1, strict=True)
        constraint = sampler.get("constraints", contract["constraints"])
        spec = local_actions.option(contract, config.get('local_action', 'default'))
        task.validate(spec['repair'], constraint)
        if sampler["sampler"] == "pcfm" and not all(task.admissible(row["object"], constraint) for row in snapshot["parents"]):
            raise ValueError("Selected constraints exclude a development parent")
        return sampler

    def quote(self, config, snapshot, contract, task, horizon):
        sampler = self.sampler(config, snapshot, contract, task)
        return horizon * stages.draw_cost(contract, sampler, config.get('local_action', 'default'))

    def evaluate(self, config, snapshot, horizon, *, task, policy, store, contract):
        sampler = self.sampler(config, snapshot, contract, task)
        model = store.get(snapshot["checkpoint"])
        parents = snapshot["parents"]
        receipts = []
        constraints = sampler.get("constraints", contract["constraints"])
        seen = {parent["key"] for parent in parents}
        qualifying = set()
        choice = config.get('local_action', 'default') if 'local_actions' in contract else None
        for i in range(horizon):
            parent = parents[seed_for(contract, "development-parent", i // config.get('group_size', 1)) % len(parents)]
            seed = seed_for(contract, "development-draw", i)
            raw = stages.draw(task, policy, model, parent["object"], config["radius"], [seed], sampler, constraints)[0]
            rs = seed_for(contract, "development-repair", i)
            row = stages.repaired(task, contract, raw, rs, retain_input=True, parent=parent['object'], local_action=choice)
            obj = row['repaired_input']
            admissible = stages.satisfies_constraints(task, row, contract, constraints)
            if admissible and row["key"] not in seen and score_value(row["score"]) >= score_value(contract["quality_bar"]):
                qualifying.add(row["key"])
            receipts.append(dict(raw=raw, repaired=obj, valid=row["valid"], admissible=bool(admissible),
                                 key=row["key"], witness=row["witness"], verified_score=row["score"],
                                 parent_key=parent["key"], seed=seed, repair_seed=rs, sampler_constraints=constraints,
                                 contract_version=contract["version"], contract_hash=digest(contract)))
            if success.any_public_hit(contract):
                receipts[-1]["object"] = row["object"]
            if choice is not None:
                receipts[-1].update(local_action=choice, move_output=row['move_output'],
                                    local_action_cost=local_actions.option(contract, choice)['cost'])
        spec = contract["research"]
        valid_count = sum(r["admissible"] for r in receipts)
        utility = len(qualifying)/horizon
        if spec["utility"] == "mean_score":
            utility = float(sum(score_value(r["verified_score"] if r["admissible"] else contract["invalid_reward"])
                                for r in receipts) / horizon)
        return dict(utility=utility, gate_pass=valid_count/horizon >= spec["minimum_valid_fraction"],
                    cost=self.quote(config, snapshot, contract, task, horizon), receipts=receipts,
                    admissible_draws=valid_count, distinct_qualifying=len(qualifying))


def historical_constraints(state):
    """Recover the sampler approved before each trial and completed live iteration."""
    contract = state["contract"]
    captured = None
    trials, iterations = {}, {}
    next_iteration = 0
    panels = iter(state["capture"])
    for event in state["history"]:
        outcome = event.get("stage_outcome", event.get("outcome"))
        if event.get("action") == "capture" and outcome in ("search", *CLOSED_CAPTURE_PHASES):
            panel = next(panels, None)
            if panel is None or panel["settings"] != event["settings"]:
                raise ValueError("Capture receipt disagrees with registered stage settings or gate result")
            passed = panel["passes"][success.designated_arm(contract)]
            if event.get("refit_advice"):
                trained = recovery_training_arm(dict(contract=contract, iterations=next_iteration))
                if panel.get("recovery_training_arm") != trained:
                    raise ValueError("Capture receipt disagrees with the supervised recovery arm")
                passed = passed and panel["passes"][trained]
            if passed != (outcome == "search"):
                raise ValueError("Capture receipt disagrees with registered stage settings or gate result")
            if outcome == "search":
                captured = event["settings"]
        if event.get("mode") == "snapshot":
            if captured is not None and "result" in event and "effective_recipe" in event:
                if state["development_snapshot"]["strategy"] == FrozenParentStrategy.version:
                    sampler = frozen_sampler(event["effective_recipe"], captured, contract)
                    trials[event["revision"]] = sampler.get("constraints", contract["constraints"])
                elif (len(contract.get("constraint_options", [])) > 1
                      and any("sampler_constraints" not in row for row in event["result"]["receipts"])):
                    raise ValueError("Custom strategy receipt lacks the selected sampler constraints")
        elif event.get("action") == "search" and outcome in ("refit", "search"):
            if captured is None:
                raise ValueError("Missing passed capture for live search")
            stop = next_iteration + event["settings"]["iterations"]
            constraints = captured.get("constraints", contract["constraints"])
            iterations.update(dict.fromkeys(range(next_iteration, stop), constraints))
            next_iteration = stop
    return trials, iterations


def live_constraints_at(iterations, row):
    iteration = row["iteration"]
    if iteration not in iterations:
        raise ValueError("Missing sampler constraints for the recorded live iteration")
    expected = iterations[iteration]
    if "sampler_constraints" in row and row["sampler_constraints"] != expected:
        raise ValueError("Receipt sampler constraints differ from the capture for its iteration")
    return expected


def strategy(task):
    return getattr(task, "development_strategy", FrozenParentStrategy())


def validate(contract, task):
    if "research" not in contract:
        return
    from agenticdd.recipe_spaces import load_space
    from ConfigSpace import Configuration
    r = contract["research"]
    keys(r, {"space", "utility", "horizon", "minimum_valid_fraction", "default_recipe", "max_live_iterations"},
         {"active_space", "controllers"})
    if "terminal_utility" not in contract:
        raise ValueError("Declare a terminal campaign utility")
    for field in ("horizon", "max_live_iterations"):
        integer(r[field], field, 1)
    number(r["minimum_valid_fraction"], "minimum valid fraction", 0, 1)
    impl = strategy(task)
    if success.enabled(contract):
        if r["utility"] != "contract_gain":
            raise ValueError("An explicit campaign target requires contract_gain for development")
    elif type(impl) is FrozenParentStrategy and r["utility"] not in ("mean_score", "qualifying_class_fraction"):
        raise ValueError("Unknown frozen-parent utility")
    space = load_space(r["space"])
    impl.validate(contract, space)
    Configuration(space, r["default_recipe"])
    if "controllers" in r:
        from agenticdd.contract import validate_action
        controllers = r["controllers"]
        keys(controllers, {"snapshot_trials", "live_block", "snapshot_policy", "default_policy", "stopping_rule"})
        integer(controllers["snapshot_trials"], "controller snapshot trials", 0)
        if (controllers["snapshot_policy"], controllers["default_policy"], controllers["stopping_rule"]) != (
            "accept_smac", "fixed_recipe", "budget_or_registered_gate"
        ):
            raise ValueError("Unknown fixed controller policy or stopping rule")
        validate_action("search", controllers["live_block"])
        if controllers["live_block"]["iterations"] > r["max_live_iterations"]:
            raise ValueError("Controller live block exceeds the registered limit")
    if "active_space" in r:
        from agenticdd.recipe_spaces import validate_subspace
        validate_subspace(space, load_space(r["active_space"]))


def freeze(s, task):
    arm = s["arms"][success.designated_arm(s["contract"])]
    # This panel is recreated only after a new capture, before any development or live decisions.
    snap = dict(checkpoint=arm["checkpoint"], parents=[deepcopy(arm["archive"][k]) for k in sorted(arm["archive"])],
                sampler=deepcopy(s["sampler"]), fit=s["fits"], task_version=task.version,
                strategy=strategy(task).version, policy=s["policy_version"], device=s["device"])
    if success.enabled(s["contract"]):
        snap["utility_before"] = success.value(s)
        known = success.source_keys(s).union(s.get("certified_classes", {}))
        snap["known_class_hashes"] = sorted(digest(key) for key in known)
    s["development_snapshot"] = snap
    r = s["contract"]["research"]
    s["development_context"] = dict(contract_version=s["contract"]["version"], contract_hash=s["contract_hash"],
                                     snapshot_hash=digest(snap), horizon=r["horizon"], utility=r["utility"])


def spaces(s):
    from agenticdd.recipe_spaces import load_space
    r = s["contract"]["research"]
    return load_space(r["space"]), load_space(s.get("recipe_space", r.get("active_space", r["space"])))


def history(s, envelope, active):
    from agenticdd.recipe_spaces import project
    rows = []
    for e in s["history"]:
        if e.get("mode") != "snapshot" or e.get("context") != s.get("development_context") or "result" not in e:
            continue
        snapshot = s["development_snapshot"]
        if (snapshot["strategy"] == FrozenParentStrategy.version
                and any("sampler_constraints" not in row for row in e["result"]["receipts"])):
            # Older frozen-parent workers checked only their selected constraint. Their observed
            # gate and utility remain comparable when that constraint was the signed default.
            c = s["contract"]
            sampler = frozen_sampler(e["effective_recipe"], snapshot["sampler"], c)
            if sampler.get("constraints", c["constraints"]) != c["constraints"]:
                continue
        compatible = project(envelope, active, e["effective_recipe"])
        if compatible is not None:
            rows.append(dict(recipe=compatible, utility=e["result"]["utility"], gate_pass=e["result"]["gate_pass"]))
    return rows


def advise_state(s, recipe=None, *, diagnostics=False):
    from agenticdd import campaign_model
    if "development_context" not in s or capture_recovery_pending(s):
        raise ValueError("A passed capture must freeze the development snapshot first")
    envelope, active = spaces(s)
    rows = history(s, envelope, active)
    seed = seed_for(s["contract"], "adviser") % 2**32
    if diagnostics:
        out = campaign_model.diagnostics(active, rows, seed=seed)
    elif recipe is None:
        out = campaign_model.suggest(active, rows, seed=seed)
    else:
        out = campaign_model.forecast(active, rows, recipe, seed=seed)
    return dict(out, context=s["development_context"], space_version=s.get("space_version", 1))


def advice(root, recipe=None, *, diagnostics=False):
    return advise_state(cycle.state(root), recipe, diagnostics=diagnostics)


def predict(root, recipe):
    if not isinstance(recipe, dict):
        raise ValueError("A prediction requires a recipe object")
    return advice(root, recipe)


def set_space(root, serialized, expected_revision):
    from agenticdd.recipe_spaces import load_space, validate_subspace
    with cycle._writer(root), closing(cycle._db(root)) as db:
        s = cycle._load(db)
        integer(expected_revision, "expected revision", 0)
        if (expected_revision != s["revision"] or s["pending"] or capture_recovery_pending(s)
                or s["phase"] in ("stopped", "baseline_sufficient", "target_reached")):
            raise ValueError("Stale revision or inactive campaign")
        envelope, _ = spaces(s)
        new_space = load_space(serialized)
        validate_subspace(envelope, new_space)
        retained = history(s, envelope, new_space)
        s["recipe_space"] = deepcopy(serialized)
        s["space_version"] = s.get("space_version", 1) + 1
        e = dict(action="set-recipe-space", revision=s["revision"], charged=0,
                 space=serialized, space_version=s["space_version"], compatible_observations=len(retained),
                 contract_hash=s["contract_hash"], contract_version=s["contract"]["version"])
        s["history"].append(e)
        s["revision"] += 1
        cycle._save(db, s)
        return e


def proposal(s, task, recipe):
    from agenticdd.recipe_spaces import canonical_recipe
    if "development_context" not in s or s["phase"] not in ("search", "refit"):
        raise ValueError("Snapshot trials require a passed capture in an active campaign")
    envelope, active = spaces(s)
    full = canonical_recipe(envelope, active, recipe)
    impl = strategy(task)
    reservation = impl.quote(full, s["development_snapshot"], s["contract"], task, s["development_context"]["horizon"])
    integer(reservation, "trial cost", 1)
    if success.enabled(s["contract"]) and type(impl) is not FrozenParentStrategy:
        reservation += s["development_context"]["horizon"] * s["contract"]["costs"]["verify"]
    return full, reservation


def decision(s, recipe):
    try:
        alternative = advise_state(s)
    except ValueError as exc:
        if "challenger pool exhausted" not in str(exc):
            raise
        alternative = None
    selected = advise_state(s, recipe)
    return dict(selected=selected, suggestion=alternative,
                override=alternative is not None and alternative["recipe"] != selected["recipe"])
