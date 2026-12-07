"""Numerical stage transitions. Only the host constructs rewards and certificates."""

import random
from copy import deepcopy

from agenticdd import capture_statistics, comparator
from agenticdd.contract import reward_mode, REFIT_ARMS, campaign_arms, digest, keys, recovery_training_arm, score_value, seed_for
from agenticdd import local_actions, success
from agenticdd.learning import distribution, labels, qualifying_class_reward, select_parent


def verified(task, obj, invalid_reward):
    row = task.verify(obj)
    if not isinstance(row, dict) or type(row.get("valid")) is not bool:
        raise ValueError("Verifier did not give a conclusive verdict")
    if not row["valid"]:
        return {
            "valid": False,
            "score": invalid_reward,
            "key": None,
            "object": None,
            "witness": row.get("witness"),
        }
    if (
        not isinstance(row.get("key"), str)
        or not row["key"]
        or row.get("witness") is None
        or "object" not in row
    ):
        raise ValueError("Incomplete witness or equivalence key")
    if score_value(row["score"]) < score_value(invalid_reward):
        raise ValueError("Contract failure reward is above a valid score")
    return {k: row[k] for k in ("valid", "score", "key", "object", "witness")}


def bind_data(data, task, contract):
    keys(data, {"train", "reference"})
    verified_data = {}
    roots, classes = {}, {}
    for split, rows in data.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or invalid {split} population")
        verified_data[split] = []
        for entry in rows:
            keys(entry, {"root", "object"})
            root = entry["root"]
            if not isinstance(root, str) or not root or roots.setdefault(root, split) != split:
                raise ValueError("Root lineage crosses the data split")
            row = verified(task, deepcopy(entry["object"]), contract["invalid_reward"])
            if success.enabled(contract) and not satisfies_constraints(task, row, contract):
                raise ValueError("Source object violates signed admissibility constraints")
            if not row["valid"] or classes.setdefault(row["key"], split) != split:
                raise ValueError("Invalid data or equivalent objects across splits")
            verified_data[split].append(dict(root=root, repaired_input=entry["object"],
                                             contract_version=contract["version"], contract_hash=digest(contract), **row))
    return verified_data


def repaired(task, c, raw, seed, *, retain_input=False, parent=None, local_action=None):
    if local_action is None:
        moved, repair = raw, c["repair"]
    else:
        moved, repair = local_actions.prepare(task, c, parent, raw, seed, local_action)
    submitted = task.repair(deepcopy(moved), deepcopy(repair), seed)
    result = verified(task, deepcopy(submitted), c["invalid_reward"])
    if local_action is not None:
        result.update(local_action=local_action, move_output=moved)
    if retain_input:
        result.update(repaired_input=submitted, contract_version=c["version"], contract_hash=digest(c))
    return result


def satisfies_constraints(task, row, contract, sampler_constraints=None):
    """Test the signed admissibility rule and any further restrictions used for this draw."""
    if not row["valid"] or not task.admissible(row["object"], contract["constraints"]):
        return False
    return (sampler_constraints is None or sampler_constraints == contract["constraints"]
            or bool(task.admissible(row["object"], sampler_constraints)))


def baseline_quality(row, contract, task, *, require_admissible=False):
    if not row["valid"] or score_value(row["score"]) < score_value(contract["quality_bar"]):
        return False
    if require_admissible or reward_mode(contract) == "qualifying_new_class":
        return satisfies_constraints(task, row, contract)
    return True


def baseline(s, task):
    c = s["contract"]
    rows = []
    hit = None
    first_novel = None
    utility = c.get("terminal_utility", {}).get("kind")
    needs_novelty = (utility == "new_classes" if utility is not None
                     else reward_mode(c) == "qualifying_new_class")
    targeted = success.enabled(c)
    certificate_charge = 0
    target_trial = None
    stop_trial = None
    known = {x["key"] for rows0 in s["data"].values() for x in rows0}
    for i in range(c["baseline_trials"]):
        seed = seed_for(c, "baseline", i)
        raw = task.random_start(seed)
        repair_seed = seed_for(c, "baseline-repair", i)
        row = repaired(task, c, raw, repair_seed, retain_input=True)
        rows.append(dict(raw=raw, seed=seed, repair_seed=repair_seed, **row))
        if targeted:
            rows[-1]["commit_revision"] = s["pending"]["revision"]
            certificate_charge += success.consider(s, task, row, dict(stage="baseline", arm="baseline", offset=i), known)
            if success.reached(s):
                target_trial = i + 1
        if baseline_quality(row, c, task, require_admissible=needs_novelty):
            if hit is None:
                hit = i + 1
            if first_novel is None and row["key"] not in known:
                first_novel = i + 1
            stop_trial = first_novel if needs_novelty else hit
            if not targeted and stop_trial is not None and stop_trial <= c["cheap_trials"]:
                break
        if target_trial is not None:
            break
    s["baseline"] = {
        "rows": rows,
        "stop_on": "first_novel_quality_trial" if needs_novelty else "first_quality_trial",
        "first_quality_trial": hit,
        "first_novel_quality_trial": first_novel,
        "cost_bound": (first_novel or len(rows)) * c["costs"]["repair_verify"],
        "right_censored": first_novel is None,
    }
    if targeted:
        s["baseline"].update(stop_on="contract_target", first_target_trial=target_trial,
            cost_bound=len(rows) * c["costs"]["repair_verify"] + certificate_charge,
            right_censored=target_trial is None, certificate_charge=certificate_charge)
        s["phase"] = "fit"
        return
    s["phase"] = "baseline_sufficient" if stop_trial is not None and stop_trial <= c["cheap_trials"] else "fit"


def entry(row, parent=None):
    return {
        "object": row["object"],
        "key": row["key"],
        "score": row["score"],
        "witness": row["witness"],
        "parent": parent,
        "visits": 0,
        "best_child": None,
    }


def seed_parent(archive, row, origin):
    """Preserve visits and lineage when a better public representative of a class appears."""
    current = archive.get(row["key"])
    if current is None:
        archive[row["key"]] = dict(entry(row), origin=origin)
    elif score_value(row["score"]) > score_value(current["score"]):
        current.update(object=deepcopy(row["object"]), score=row["score"], witness=deepcopy(row["witness"]), origin=origin)


def initialize_fit(s, task, rows, checkpoint, unit, recipe):
    c, arms = s["contract"], s["arms"]
    initial = {}
    for row in rows:
        if row["key"] not in initial or score_value(row["score"]) > score_value(
            initial[row["key"]]["score"]
        ):
            initial[row["key"]] = entry(row)
    if success.enabled(c):
        protected = set(s.get("training_validation", {}).get("heldout_keys", ()))
        if "training_validation" in s:
            protected.update(r["key"] for r in s["data"]["reference"])
        held_roots = set(s.get("training_validation", {}).get("heldout_roots", ()))
        for certificate in s["certificates"]:
            if (certificate["stage"] == "acquisition" and certificate["key"] not in protected
                    and certificate.get("root") not in held_roots):
                seed_parent(initial, certificate, dict(stage="acquisition", offset=certificate["offset"]))
        for i, row in enumerate(s["baseline"]["rows"]):
            if baseline_quality(row, c, task, require_admissible=True) and row["key"] not in protected:
                seed_parent(initial, row, dict(stage="baseline", offset=i))
    for name in campaign_arms(c):
        arms[name] = {
            "checkpoint": checkpoint,
            "reference": checkpoint,
            "archive": deepcopy(initial),
            "promoted": {},
            "draws": 0,
            "quality_cost": {},
            "updates": 0,
            "cost": unit + s["setup_cost"],
            "first_hit_cost": None,
            "dataset_version": 0,
            "trained_keys": [],
            "certificate_keys": [],
            "fit_lineage": [{"checkpoint": checkpoint, "source": "train", "settings": recipe}],
        }
        if success.enabled(c):
            comparator.start_arm(s, name)


def fit(s, task, policy, store, recipe, refit):
    if s["contract"].get("discovery_protocol") == 3:
        from agenticdd.training_validation import validated_fit
        return validated_fit(s, task, policy, store, recipe, refit)
    c = s["contract"]
    arms = s["arms"]
    unit = c["costs"]["fit_update"] * recipe["updates"]
    if not refit:
        rows = s["data"]["train"]
        checkpoint = store.put(policy.fit(task, [x["object"] for x in rows], recipe, seed_for(c, "fit", 0)))
        initialize_fit(s, task, rows, checkpoint, unit, recipe)
    elif s["iterations"] == 0:
        # Until the first admitted search, every arm starts from the same fitted field.
        checkpoint = store.put(
            policy.fit(
                task,
                [x["object"] for x in s["data"]["train"]],
                recipe,
                seed_for(c, "refit", s["fits"]),
                previous=store.get(arms["nft"]["checkpoint"]),
            )
        )
        for arm in arms.values():
            arm["checkpoint"] = arm["reference"] = checkpoint
            arm["cost"] += unit
            arm["fit_lineage"].append({"checkpoint": checkpoint, "source": "train", "settings": recipe})
    else:
        for name in (name for name in arms if name in REFIT_ARMS):
            arm = arms[name]
            prior = arm["checkpoint"]
            rows = s["data"]["train"] + [arm["promoted"][k] for k in sorted(arm["promoted"])]
            checkpoint = policy.fit(
                task,
                [r["object"] for r in rows],
                recipe,
                seed_for(c, "refit", s["fits"]),
                previous=store.get(prior),
            )
            arm["checkpoint"] = arm["reference"] = store.put(checkpoint)
            arm["cost"] += unit
            arm["dataset_version"] += 1
            arm["trained_keys"] = sorted(arm["promoted"])
            arm["fit_lineage"].append(
                {
                    "checkpoint": arm["checkpoint"],
                    "previous": prior,
                    "source": "train+own_archive",
                    "added_keys": arm["trained_keys"],
                    **({"added_scores": [r["score"] for r in rows[len(s["data"]["train"]):]]}
                       if capture_statistics.enabled(c) else {}),
                    "settings": recipe,
                }
            )
    s["phase"] = "capture"
    s["fits"] += 1


def draw(task, policy, checkpoint, parent, radius, seeds, sampler, constraints, *, zero=False):
    method = sampler["sampler"]
    steps = sampler["steps"]
    if hasattr(policy, "sample_many"):
        actions = policy.sample_many(
            task, checkpoint, parent, radius, seeds, method, steps, constraints, zero=zero
        )
    else:
        actions = [
            policy.sample(task, checkpoint, parent, radius, seed, method, steps, constraints, zero=zero)
            for seed in seeds
        ]
    if len(actions) != len(seeds):
        raise ValueError("Wrong number of policy actions")
    return actions


def capture_decision(source_rate, learned_rate, control_rate, tolerance):
    """Distinguish source-level quality from evidence of incremental contribution."""
    if source_rate == 0:
        source_quality = "inconclusive"
    else:
        source_quality = "pass" if learned_rate + tolerance >= source_rate else "fail"
    if learned_rate == control_rate:
        contribution = "saturated" if control_rate == 1 else "inconclusive"
    else:
        contribution = "pass" if learned_rate > control_rate else "fail"

    if source_quality == "fail":
        disposition = "fail"
    elif source_quality == "inconclusive":
        disposition = "inconclusive"
    else:
        disposition = contribution
    return dict(source_quality=source_quality, incremental_contribution=contribution,
                disposition=disposition, passed=disposition == "pass")


def _capture_sample(s, task, policy, store, settings, plans):
    """Freeze model and reference, then settle equal prefixes on every sampling arm."""
    c = s["contract"]
    maximum = c["capture_trials"]
    sequential = c.get("discovery_protocol") == 3
    arms = s["arms"]
    checkpoints = dict.fromkeys(arms[name]["checkpoint"] for name in campaign_arms(c))
    models = {checkpoint: store.get(checkpoint) for checkpoint in checkpoints}
    generated = {key: [] for key in models}
    zero_model = next(iter(models.values()))
    zero_rows = []
    entropy = (s["pending"]["capture_entropy"],) if plans else ()
    constraints = settings.get("constraints", c["constraints"])
    unique = {}
    checked = {checkpoint: [] for checkpoint in models}
    for name, plan in plans.items():
        identity = arms[name]["checkpoint"], plan["reference_hash"]
        unique.setdefault(identity, (plan, capture_statistics.training_rows(s, arms[name])))
    governors = capture_statistics._required_arms(s, bool(s.get("capture_recovery"))) if sequential else []
    interim = next(iter(plans.values()))["interim_every"] if sequential else maximum
    reason = "maximum_draws"
    for start in range(0, maximum, interim):
        stop = min(start + interim, maximum)
        seeds = [seed_for(c, "capture", s["fits"], *entropy, i) for i in range(start, stop)]
        repair_seeds = [seed_for(c, "capture-repair", s["fits"], *entropy, i) for i in range(start, stop)]
        hit = False
        for checkpoint in (None, *models):
            zero = checkpoint is None
            model = zero_model if zero else models[checkpoint]
            rows = zero_rows if zero else generated[checkpoint]
            actions = draw(task, policy, model, None, 1.0, seeds, settings, constraints, zero=zero)
            for seed, rs, raw in zip(seeds, repair_seeds, actions):
                row = dict(raw=raw, seed=seed, repair_seed=rs, **repaired(task, c, raw, rs, retain_input=True))
                if success.enabled(c):
                    row["commit_revision"] = s["pending"]["revision"]
                rows.append(row)
                if plans:
                    admissible = satisfies_constraints(task, row, c, constraints)
                    if not zero:
                        checked[checkpoint].append(dict(row, valid=admissible))
                    if sequential and success.any_public_hit(c) and admissible and success.hit_score(c, row["score"]):
                        hit = True
        decisions = {}
        for (checkpoint, fingerprint), (plan, fitted) in unique.items():
            decisions[checkpoint, fingerprint] = capture_statistics.evaluate(plan, fitted, checked[checkpoint])
        if sequential:
            statuses = [decisions[arms[name]["checkpoint"], plans[name]["reference_hash"]]["disposition"]
                        for name in governors]
            if hit:
                reason = "public_target_candidate"
            elif any(d.get("record_check", {}).get("reason") == "observed_score_outside_registered_support"
                     for d in decisions.values()):
                reason = "observed_score_outside_registered_support"
            elif "fail" in statuses:
                reason = "futility"
            elif all(status == "pass" for status in statuses):
                reason = "capture_passed"
            if reason != "maximum_draws":
                break
    for (checkpoint, fingerprint), (plan, fitted) in unique.items():
        decisions[checkpoint, fingerprint]["diagnostics"] = distribution(
            fitted, checked[checkpoint], task, c["invalid_reward"], reward_only=True)
    return zero_rows, generated, decisions, reason


def capture(s, task, policy, store, settings):
    c = s["contract"]
    distributional = capture_statistics.enabled(c)
    sequential = c.get("discovery_protocol") == 3
    src = s["data"]["train" if distributional else "reference"]
    target = score_value(c["capture_score"])
    arms = s["arms"]
    previous = s["capture"]
    rows_by_policy = {}
    approvals = {}
    registrations = capture_statistics.campaign_plans(s, settings) if distributional else {}
    distribution_by_arm = {}
    def rate(rows):
        if success.enabled(c):
            constraints = settings.get("constraints", c["constraints"])
            return sum(satisfies_constraints(task, row, c, constraints) and score_value(row["score"]) >= target
                       for row in rows) / len(rows)
        return sum(row["valid"] and score_value(row["score"]) >= target for row in rows) / len(rows)
    if sequential:
        src = capture_statistics.training_rows(s, arms[success.designated_arm(c)])
        source_rate = sum(score_value(row["score"]) >= target for row in src) / len(src)
    else:
        source_rate = rate(src)
    baseline_rate = rate(s["baseline"]["rows"])
    zeros, generated, decisions, stopping_reason = _capture_sample(s, task, policy, store, settings, registrations)
    n = len(zeros)
    zero_rate = rate(zeros)
    for name in campaign_arms(c):
        arm = arms[name]
        checkpoint = arm["checkpoint"]
        if checkpoint not in rows_by_policy:
            draws = generated[checkpoint]
            learned_rate = rate(draws)
            rows_by_policy[checkpoint] = {
                "rows": draws,
                "rate": learned_rate,
                **({} if distributional else {"diagnostics": distribution(src, draws, task, c["invalid_reward"])}),
                **capture_decision(source_rate, learned_rate, max(zero_rate, baseline_rate), c["source_tolerance"]),
            }
        group = rows_by_policy[checkpoint]
        if registrations:
            registration = registrations[name]
            identity = (checkpoint, registration["reference_hash"])
            distribution_by_arm[name] = decisions[identity]
            approvals[name] = decisions[identity]["passed"]
            # Standalone checkpoint diagnostics describe the first owning arm.
            # Arm-specific registrations govern even for coincident weights.
            if "capture_reference_hash" not in group:
                group.update(capture_reference_hash=registration["reference_hash"],
                             diagnostics=decisions[identity]["diagnostics"],
                             source_quality=decisions[identity]["disposition"],
                             passed=approvals[name], disposition=decisions[identity]["disposition"])
        else:
            approvals[name] = group["passed"]
        # Each standalone policy pays for its capture and the required zero-field comparison.
        arm["cost"] += 2 * n * draw_cost(c, settings)
    result = {
        "fit_round": s["fits"],
        "settings": settings,
        "source_rate": source_rate,
        "baseline_rate": baseline_rate,
        "zero_rate": rate(zeros),
        "zero_rows": zeros,
        "source_trials": len(src),
        "baseline_trials": len(s["baseline"]["rows"]),
        "capture_trials": n,
        "by_policy": rows_by_policy,
        "arm_checkpoints": {k: v["checkpoint"] for k, v in arms.items()},
        "passes": approvals,
        "zero_diagnostics": distribution(src, zeros, task, c["invalid_reward"], reward_only=distributional),
        "baseline_diagnostics": distribution(src, s["baseline"]["rows"], task, c["invalid_reward"],
                                             reward_only=distributional),
    }
    if sequential:
        result.update(registered_capture_trials=c["capture_trials"], stopping_reason=stopping_reason)
    if distribution_by_arm:
        result["capture_entropy"] = s["pending"]["capture_entropy"]
        result["distribution_by_arm"] = distribution_by_arm
        result["standalone_capture_draw_units"] = 2 * n * draw_cost(c, settings)
    if success.enabled(c):
        from agenticdd import shared_buffer
        protected = shared_buffer.protected_keys(s) if sequential else set()
        known = success.source_keys(s)
        constraints = settings.get("constraints", c["constraints"])
        panel = len(previous)
        certificate_charge = 0
        for checkpoint, group in rows_by_policy.items():
            owners = [name for name, arm in arms.items() if arm["checkpoint"] == checkpoint]
            for i, row in enumerate(group["rows"]):
                origin = dict(stage="capture", panel=panel, offset=i, checkpoint=checkpoint)
                for name in owners:
                    extra = comparator.consider_arm(s, name, task, row, dict(origin, arm=name), known, constraints)
                    certificate_charge += extra
                    own_seed = not sequential or (name != "nft" and row["key"] not in protected)
                    if own_seed and satisfies_constraints(task, row, c, constraints) and (
                            extra or score_value(row['score']) >= score_value(c['quality_bar'])):
                        seed_parent(arms[name]['archive'], row, origin)
        # Every method gets the public zero-field result with independent attribution.
        for i, row in enumerate(zeros):
            origin = dict(stage='capture', arm='zero_field', panel=panel, offset=i)
            for name in arms:
                certificate_charge += comparator.consider_arm(s, name, task, row, origin, known, constraints)
        result["certificate_charge"] = certificate_charge
    previous.append(result)
    s["sampler"] = settings
    governor = success.designated_arm(c)
    if s.get("capture_recovery"):
        trained = recovery_training_arm(s)
        result["recovery_training_arm"] = trained
        # A designated frozen control still has to pass. When it does, also
        # check the model that actually received the supervised updates.
        if approvals[governor] or (sequential and distribution_by_arm[trained]["disposition"] == "fail"):
            governor = trained
    if stopping_reason == "observed_score_outside_registered_support":
        s["stop_reason"] = {"reason": stopping_reason, "stage": "capture"}
        s["phase"] = "stopped"
        return
    governing_result = distribution_by_arm.get(governor, rows_by_policy[arms[governor]["checkpoint"]])
    disposition = governing_result["disposition"]
    s["phase"] = {"pass": "search", "fail": "capture_failed", "saturated": "capture_saturated",
                  "inconclusive": "capture_inconclusive"}[disposition]


def draw_cost(contract, sampling, local_action="default"):
    return local_actions.option(contract, local_action)["cost"] + sampling["steps"] * contract["costs"]["sample_step"]


def compare(s):
    if success.enabled(s["contract"]):
        return comparator.compare_arms(s)
    if "frozen" not in s["arms"]:
        return None
    a, b = s["arms"]["nft"], s["arms"]["frozen"]
    horizon = min(a["cost"], b["cost"])

    def yield_at(arm):
        return sum(cost <= horizon for cost in arm["quality_cost"].values())

    learned, frozen = yield_at(a), yield_at(b)
    return {
        "matched_draws": a["draws"],
        "common_cost_horizon": horizon,
        "nft_quality_keys": learned,
        "frozen_quality_keys": frozen,
        "nft_beats_frozen": learned > frozen,
        "unit": "distinct qualifying keys at common cost",
    }


def search(s, task, policy, store, settings):
    from agenticdd.shared_buffer import protected_keys
    protected = protected_keys(s)
    c = s["contract"]
    sampling = s["sampler"]
    choice = settings.get("local_action", "default") if "local_actions" in c else None
    tariff = local_actions.option(c, choice or "default")["cost"]
    learn = settings.get("learn", True)
    known = {r["key"] for rows in s["data"].values() for r in rows}
    known_baseline = {r["key"] for r in s["baseline"]["rows"] if r["valid"]}
    discovery = reward_mode(c) == "qualifying_new_class"
    for it in range(s["iterations"], s["iterations"] + settings["iterations"]):
        for name in campaign_arms(c):
            arm = s["arms"][name]
            archive = arm["archive"]
            ident = arm["checkpoint"]
            model = store.get(ident)
            batch = []
            informative = []
            mixed = 0
            withheld_groups = 0
            if discovery:
                # Reserve all parents before observing this collection's children.
                snapshot = known.union(archive)
                if success.enabled(c):
                    # Public zero-field witnesses count even though they never become fitted parents.
                    endpoint = arm.get("endpoint", s)
                    snapshot.update(endpoint.get("certified_classes", {}))
                snapshot_hash = digest(sorted(snapshot))
                parents = []
                winners = {}
                positive_draws = 0
                for _ in range(settings["groups"]):
                    key = select_parent(archive)
                    archive[key]["visits"] += 1
                    parents.append(key)
            for group in range(settings["groups"]):
                parent_key = parents[group] if discovery else select_parent(archive)
                parent = archive[parent_key]
                if not discovery:
                    parent["visits"] += 1
                # A child can replace this archive entry before its siblings are scored.
                parent_object = deepcopy(parent["object"])
                parent_score = parent["score"]
                rows = []
                seeds = [seed_for(c, "action", it, group, i) for i in range(settings["group_size"])]
                actions = draw(
                    task,
                    policy,
                    model,
                    parent_object,
                    settings["radius"],
                    seeds,
                    sampling,
                    sampling.get("constraints", c["constraints"]),
                )
                # All proposals in the group have already been generated at first inspection.
                arm["cost"] += len(actions) * sampling["steps"] * c["costs"]["sample_step"]
                for i, (seed, raw) in enumerate(zip(seeds, actions)):
                    rs = seed_for(c, "repair", it, group, i)
                    result = repaired(task, c, raw, rs, retain_input=True, parent=parent_object, local_action=choice)
                    arm["cost"] += tariff
                    score, key = result["score"], result["key"]
                    is_new = result["valid"] and key not in known
                    row = {
                        "iteration": it,
                        "group": group,
                        "occurrence": i,
                        "seed": seed,
                        "repair_seed": rs,
                        "parent": parent_object,
                        "parent_key": parent_key,
                        "parent_score": parent_score,
                        "parent_at_draw": True,
                        "raw": raw,
                        "repaired": result["object"],
                        "repaired_input": result["repaired_input"],
                        "contract_version": result["contract_version"],
                        "contract_hash": result["contract_hash"],
                        "sampler_constraints": sampling.get("constraints", c["constraints"]),
                        "key": key,
                        "witness": result["witness"],
                        "valid": result["valid"],
                        "verified_score": score,
                        "reward": score,
                        "radius": settings["radius"],
                        "policy_hash": ident,
                        "cost": arm["cost"],
                        "novel_to_source": is_new,
                    }
                    if success.enabled(c):
                        row["commit_revision"] = s["pending"]["revision"]
                        row["admissible"] = satisfies_constraints(task, result, c, row["sampler_constraints"])
                        if not row["admissible"]:
                            row["reward"] = c["invalid_reward"]
                    if choice is not None:
                        row.update(local_action=choice, move_output=result["move_output"], local_action_cost=tariff)
                    if discovery:
                        admissible = satisfies_constraints(task, result, c, row["sampler_constraints"])
                        eligible = qualifying_class_reward(
                            admissible, score, key, parent_key, snapshot, c["quality_bar"]
                        )
                        row.update(reward=eligible, admissible=bool(admissible), snapshot_sha256=snapshot_hash,
                                   archive_admitted=False)
                    rows.append(row)
                    if success.enabled(c):
                        origin = dict(stage="search", arm=name, offset=arm["draws"] + len(batch) + i)
                        comparator.consider_arm(s, name, task, result, origin, known, row["sampler_constraints"])
                    if key in protected or not result["valid"] or not row.get("admissible", True):
                        continue
                    value = score_value(score)
                    if parent["best_child"] is None or value > score_value(parent["best_child"]):
                        parent["best_child"] = score
                    if discovery:
                        if not row["reward"]:
                            continue
                        positive_draws += 1
                        if key not in winners or value > score_value(winners[key][0]["score"]):
                            winners[key] = result, row
                    elif key not in archive and value >= score_value(c["capture_score"]):
                        archive[key] = entry(result, parent_key)
                    elif key in archive and value > score_value(archive[key]["score"]):
                        archive[key].update(object=result["object"], score=score, witness=result["witness"])
                    if is_new and value >= score_value(c["quality_bar"]):
                        arm["quality_cost"].setdefault(key, arm["cost"])
                    if not is_new or value < score_value(c.get("promotion_score", c["quality_bar"])):
                        continue
                    if not discovery and sampling["sampler"] == "pcfm" and not task.admissible(
                        result["object"], sampling.get("constraints", c["constraints"])
                    ):
                        row["promotion_excluded"] = "outside selected PCFM fitting constraints"
                        continue
                    # Promotion is arm-local. Controls must never learn from another arm's discoveries.
                    if not discovery and (
                        key not in arm["promoted"] or value > score_value(arm["promoted"][key]["score"])
                    ):
                        arm["promoted"][key] = deepcopy(result)
                    if value < score_value(c["quality_bar"]):
                        continue
                    if arm["first_hit_cost"] is None:
                        arm["first_hit_cost"] = arm["cost"]
                    if success.enabled(c) or key in arm["certificate_keys"]:
                        continue
                    # Re-evaluate the exact witness independently of the object returned from R.
                    if arm["cost"] + c["costs"]["verify"] >= s["baseline"]["cost_bound"]:
                        continue
                    checked = verified(task, deepcopy(result["object"]), c["invalid_reward"])
                    arm["cost"] += c["costs"]["verify"]
                    if any(checked[k] != result[k] for k in checked):
                        raise ValueError("Independent certificate replay disagreed")
                    arm["certificate_keys"].append(key)
                    s["certificates"].append(
                        dict(
                            arm=name,
                            iteration=it,
                            group=group,
                            occurrence=i,
                            contract=s["contract_hash"],
                            contract_version=c["version"],
                            cost=arm["cost"],
                            baseline_cost_bound=s["baseline"]["cost_bound"],
                            baseline_right_censored=s["baseline"]["right_censored"],
                            also_seen_by_baseline=key in known_baseline,
                            **checked,
                        )
                    )
                values = labels([r["reward"] for r in rows])
                if protected and any(r["key"] in protected for r in rows):
                    # Sibling labels depend on the whole group; reserve it exclusively for evaluation.
                    withheld_groups += 1
                elif any(label != values[0] for label in values):
                    mixed += 1
                    informative.extend(rows)
                applied = values.copy()
                if name == "shuffled" or settings.get("shuffle_labels", False):
                    random.Random(seed_for(c, "shuffle", it, group)).shuffle(applied)
                for r, true, value in zip(rows, values, applied):
                    r.update(earned_label=true, label=value)
                batch.extend(rows)
            if name in ("frozen", "refit_only"):
                update_status = name
            elif not learn:
                update_status = "probe_only"
            elif not mixed:
                update_status = "skipped_all_tied"
            else:
                update_status = "zero_gradient" if name == "zero_gradient" else "updated"
            collection = dict(iteration=it, groups=settings["groups"], draws=len(batch), mixed_groups=mixed,
                              all_tie_groups=settings["groups"] - mixed - withheld_groups, update_status=update_status,
                              **({"withheld_groups": withheld_groups} if protected else {}))
            if discovery:
                for key, (result, row) in winners.items():
                    archive[key] = entry(result, row["parent_key"])
                    row["archive_admitted"] = True
                    arm["promoted"][key] = deepcopy(result)
                duplicates = positive_draws - len(winners)
                collection.update(snapshot_sha256=snapshot_hash, positive_draws=positive_draws,
                    distinct_qualifying_classes=len(winners), duplicate_positive_draws=duplicates,
                    duplicate_fraction_of_positive_draws=duplicates / positive_draws if positive_draws else None)
            arm.setdefault("discovery_collections" if discovery else "score_collections", []).append(collection)
            if learn and mixed and name not in ("frozen", "refit_only"):
                params = {k: settings[k] for k in ("lr", "nft_beta", "nft_reference_coefficient")}
                updated = policy.update(
                    task,
                    model,
                    store.get(arm["reference"]),
                    deepcopy(informative if success.enabled(c) else batch),
                    params,
                    seed_for(c, "nft", it),
                    zero_grad=name == "zero_gradient",
                )
                new = store.put(updated)
                if name == "zero_gradient" and new != ident:
                    raise ValueError("Zero-gradient control changed policy")
                arm["checkpoint"] = new
                arm["cost"] += c["costs"]["nft_update"]
                arm["updates"] += name != "zero_gradient"
            store.append(name, batch)
            arm["draws"] += len(batch)
    s["iterations"] += settings["iterations"]
    s["comparison"] = compare(s)
    s["phase"] = (
        "refit"
        if c.get("discovery_protocol") != 3 and learn and any(
            set(s["arms"][name]["trained_keys"]) != set(s["arms"][name]["promoted"])
            for name in s["arms"] if name in REFIT_ARMS
        )
        else "search"
    )
