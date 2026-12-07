"""Supervised validation on an immutable, root-disjoint subset of the public source."""

import math

from agenticdd.contract import REFIT_ARMS, integer, keys, number, seed_for


VALIDATION_BATCH = 32
DEFAULTS = dict(
    fraction=0.2,
    block_updates=32,
    patience=3,
    relative_tolerance=0.002,
    validation_unit=1,
)


def enabled(contract):
    return contract.get("discovery_protocol") == 3


def validate_spec(config):
    keys(config, set(), set(DEFAULTS))
    cfg = {**DEFAULTS, **config}
    number(cfg["fraction"], "held-out root fraction", 0, 1)
    if not 0 < cfg["fraction"] < 1:
        raise ValueError(
            "Held-out root fraction must lie strictly between zero and one"
        )
    for field in ("block_updates", "patience", "validation_unit"):
        integer(cfg[field], field, 1)
    if cfg["block_updates"] < 2:
        raise ValueError("A substantive fit block requires multiple optimizer updates")
    if cfg["block_updates"] * cfg["patience"] > 10**7:
        raise ValueError("Minimum supervised fit exceeds the supported update cap")
    number(cfg["relative_tolerance"], "validation relative tolerance", 0, 1)
    if cfg["relative_tolerance"] >= 1:
        raise ValueError("Validation tolerance must be less than one")
    return cfg


def bind(state):
    """Split connected components of roots sharing canonical objects; keep source intact for replay."""
    contract = state["contract"]
    config = validate_spec(contract.get("fit_validation", {}))
    train = state["data"]["train"]
    parent = {row["root"]: row["root"] for row in train}

    def leader(root):
        while root != parent[root]:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    seen = {}
    for row in train:
        a = leader(row["root"])
        b = leader(seen.setdefault(row["key"], row["root"]))
        parent[a] = b
    groups = {}
    for root in sorted(parent):
        groups.setdefault(leader(root), []).append(root)
    if len(groups) < 2:
        raise ValueError(
            "Validation requires at least two independent training-root components"
        )
    ranked = sorted(
        groups.values(),
        key=lambda roots: (seed_for(contract, "validation-split", roots), roots),
    )
    target = max(1, round(config["fraction"] * len(parent)))
    held = set()
    for roots in ranked[:-1]:
        held.update(roots)
        if len(held) >= target:
            break
    selected = [r for r in train if r["root"] in held]
    state["training_validation"] = dict(
        heldout_roots=sorted(held),
        heldout_keys=sorted({r["key"] for r in selected}),
        heldout_rows=len(selected),
        component_count=len(groups),
        settings=config,
        noise_seed=seed_for(contract, "held-out-cfm-path"),
    )


def heldout_rows(state):
    roots = set(state["training_validation"]["heldout_roots"])
    return [r for r in state["data"]["train"] if r["root"] in roots]


def source_rows(state):
    roots = set(state["training_validation"]["heldout_roots"])
    return [r for r in state["data"]["train"] if r["root"] not in roots]


def fit_rows(state, arm_name):
    from agenticdd import shared_buffer

    base = source_rows(state)
    blocked = {r["key"] for r in state["data"]["reference"]}
    blocked.update(state["training_validation"]["heldout_keys"])
    blocked.update(r["key"] for r in base)
    excluded_roots = set(state["training_validation"]["heldout_roots"])
    excluded_roots.update(r["root"] for r in state["data"]["reference"])
    for row in shared_buffer.training_candidates(state, arm_name):
        if row["key"] not in blocked and row.get("root") not in excluded_roots:
            base.append(row)
            blocked.add(row["key"])
    return base


def minimum_updates(contract):
    if not enabled(contract):
        return 1
    config = validate_spec(contract.get("fit_validation", {}))
    return config["block_updates"] * config["patience"]


def check_recipe(state, settings):
    minimum = minimum_updates(state["contract"])
    if settings["updates"] < minimum:
        raise ValueError(
            f"Supervised validation requires a minimum of {minimum} updates per fit reservation"
        )
    extension = state.get("validation_extension")
    if extension and settings != extension["settings"]:
        raise ValueError("Continue with the registered validation extension settings")


def model_count(state, action):
    extension = state.get("validation_extension")
    if action == "fit" or (extension and extension["initial"]):
        return 1
    if extension:
        return sum(a in state["arms"] for a in extension["required_arms"])
    return sum(a in REFIT_ARMS for a in state["arms"])


def quote(state, updates):
    split = state["training_validation"]
    cfg = split["settings"]
    blocks = updates // cfg["block_updates"]
    train = blocks * cfg["block_updates"] * state["contract"]["costs"]["fit_update"]
    forward = (
        math.ceil(split["heldout_rows"] / VALIDATION_BATCH) * cfg["validation_unit"]
    )
    # Allow for evaluating the incoming checkpoint before a new warm trajectory.
    return train + (1 + blocks) * forward


def train_blocks(
    state, task, policy, store, settings, train, name, *, previous=None, progress=None
):
    """Resume the trajectory and its patience counter while retaining the best full optimizer state."""
    split = state["training_validation"]
    cfg = split["settings"]
    block = cfg["block_updates"]
    held = [row["object"] for row in heldout_rows(state)]
    objects = [row["object"] for row in train]
    initial = progress["initial_checkpoint"] if progress else previous
    last = (
        store.get(progress["last_checkpoint"] if progress else previous)
        if (progress or previous)
        else None
    )
    best = store.get(progress["checkpoint"]) if progress else last
    offset = progress["total_updates"] if progress else 0
    best_loss = progress["best_loss"] if progress else None
    anchor = progress["anchor_loss"] if progress else None
    stale = progress["stale_blocks"] if progress else 0
    best_step = progress["best_step"] if progress else 0
    trajectory_seed = (
        progress["trajectory_seed"]
        if progress
        else seed_for(state["contract"], "validation-fit", state["fits"], name)
    )
    trace = []
    evaluations = 0

    def evaluate(checkpoint, step):
        nonlocal evaluations
        loss = policy.validation_loss(task, checkpoint, held, split["noise_seed"])
        if not math.isfinite(loss) or loss < 0:
            raise FloatingPointError("Invalid held-out supervised loss")
        trace.append(dict(step=step, loss=loss))
        evaluations += 1
        return loss

    if previous and progress is None:
        best_loss = anchor = evaluate(last, 0)
    updates = 0
    for _ in range(settings["updates"] // block):
        seed = seed_for({"seed": trajectory_seed}, "training-block", offset + updates)
        last = policy.fit(
            task, objects, dict(settings, updates=block), seed, previous=last
        )
        updates += block
        loss = evaluate(last, offset + updates)
        if best_loss is None or loss < best_loss:
            best, best_loss, best_step = last, loss, offset + updates
        if anchor is None or loss < anchor * (1 - cfg["relative_tolerance"]):
            anchor, stale = loss, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    if updates == 0:
        raise ValueError("Validation fit requires a complete optimizer block")
    batches = evaluations * math.ceil(len(held) / VALIDATION_BATCH)
    return dict(
        checkpoint=store.put(best),
        last_checkpoint=store.put(last),
        initial_checkpoint=initial,
        best_step=best_step,
        best_loss=best_loss,
        anchor_loss=anchor,
        stale_blocks=stale,
        qualified=stale >= cfg["patience"],
        trace=trace,
        updates=updates,
        total_updates=offset + updates,
        validation_batches=batches,
        trajectory_seed=trajectory_seed,
        cost=updates * state["contract"]["costs"]["fit_update"]
        + batches * cfg["validation_unit"],
    )


def validated_fit(state, task, policy, store, recipe, refit):
    """Fit the initial common checkpoint or refit each eligible arm on its own frozen corpus."""
    from agenticdd import stages
    from agenticdd.contract import campaign_arms, recovery_training_arm

    check_recipe(state, recipe)
    extension = state.get("validation_extension", {})
    initial = not refit or extension.get("initial", False)
    active = (
        ["nft"]
        if initial
        else extension.get("required_arms")
        or [name for name in campaign_arms(state["contract"]) if name in REFIT_ARMS]
    )
    base = source_rows(state)
    pending = {}
    public = {}
    total_cost = 0
    for name in active:
        carry = extension.get("progress", {}).get(name)
        if carry:
            rows = base + carry["added_rows"]
        else:
            rows = base if initial else fit_rows(state, name)
        arm = state["arms"].get(name)
        previous = arm["checkpoint"] if arm and not carry else None
        fit = train_blocks(
            state,
            task,
            policy,
            store,
            recipe,
            rows,
            name,
            previous=previous,
            progress=carry,
        )
        total_cost += fit["cost"]
        additions = rows[len(base) :]
        if not fit["qualified"]:
            pending[name] = {**fit, "added_rows": additions}
        public[name] = {k: v for k, v in fit.items() if k != "trajectory_seed"}
        public[name].update(
            training_rows=len(rows),
            heldout_rows=state["training_validation"]["heldout_rows"],
        )
        checkpoint = fit["checkpoint"]
        if not refit:
            stages.initialize_fit(state, task, rows, checkpoint, fit["cost"], recipe)
        trained = list(state["arms"].values()) if initial else [arm]
        for target in trained:
            lineage = target["fit_lineage"]
            old = lineage[-1]
            record = dict(
                checkpoint=checkpoint,
                source="train+public" if additions else "train",
                added_keys=[r["key"] for r in additions],
                added_scores=[r["score"] for r in additions],
                added_objects=[r["object"] for r in additions],
                fitted_scores=[[r["key"], r["score"]] for r in rows],
                settings=recipe,
                validation=public[name],
                fit_round=state["fits"] + 1,
            )
            if refit:
                # A warm trajectory can select its incoming checkpoint. Its actual
                # fitted reference is then the preceding corpus, even if this round
                # tried public candidates from a recently closed panel.
                if checkpoint == fit["initial_checkpoint"] and "fitted_scores" in old:
                    for key in (
                        "source",
                        "added_keys",
                        "added_scores",
                        "added_objects",
                        "fitted_scores",
                    ):
                        record[key] = old[key]
                record["previous"] = target["checkpoint"]
                target["cost"] += fit["cost"]
                target["dataset_version"] += int(
                    old.get("fitted_scores") != record["fitted_scores"]
                )
                lineage.append(record)
            else:
                lineage[-1] = record
            target["reference"] = target["checkpoint"] = checkpoint
            target["trained_keys"] = record["added_keys"]
    # Preserve the global fit-round numbering for per-arm capture/adviser replay.
    for arm in state["arms"].values():
        if len(arm["fit_lineage"]) != state["fits"] + 1:
            arm["fit_lineage"].append(
                dict(arm["fit_lineage"][-1], reused=True, fit_round=state["fits"] + 1)
            )
    state["last_fit_validation"] = public
    state["fits"] += 1
    if pending:
        state["validation_extension"] = dict(
            initial=initial,
            required_arms=list(pending),
            progress=pending,
            settings=recipe,
        )
        state["phase"] = "refit"
    else:
        state.pop("validation_extension", None)
        state["phase"] = "capture"
        if state.get("capture_recovery") and state["capture"]:
            panel = state["capture"][-1]
            trained = recovery_training_arm(state)
            # If validation retained exactly the failed checkpoint and its
            # corpus, a fresh paid panel would only retest the same policy.
            if (
                panel["arm_checkpoints"][trained]
                == state["arms"][trained]["checkpoint"]
                and panel["settings"] == state["capture_recovery"]["capture_settings"]
            ):
                state["phase"] = "capture_failed"
                state.pop("capture_recovery")
    return total_cost
