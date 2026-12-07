"""One independently funded frozen block for a candidate move and the current search recipe."""

from copy import deepcopy
from fractions import Fraction
import json

import numpy as np

from agenticdd import admission, development, local_actions, move_program, stages, success
from agenticdd.contract import digest, encoded, integer, keys, score_value, seed_for


TARIFF_VERSION = "paired-move-tariff-v1"


def _exact(value):
    """Use the host's JSON-exact integer or canonical fraction representation."""
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else str(value)
    return value


def quote(*, contract, snapshot, recipe, task, allowance, program):
    """Reserve one allowance per arm, charging VM work at one tariff unit per executed instruction unit."""
    integer(allowance, "paired allowance", 1)
    if not success.enabled(contract) or "utility_before" not in snapshot or not snapshot["parents"]:
        raise ValueError("A paired move requires a frozen parent panel and an explicit utility target")
    if contract["terminal_utility"]["kind"] == "new_classes" and "known_class_hashes" not in snapshot:
        raise ValueError("A collection trial requires the frozen known-class catalogue")
    keys(recipe, {"radius"}, {"sampler", "steps", "constraint_index", "group_size", "local_action"})
    integer(recipe.get("group_size", 1), "paired parent group size", 1)
    sampler = development.FrozenParentStrategy().sampler(recipe, snapshot, contract, task)
    selection = recipe.get("local_action", "default")
    draw_tariff = stages.draw_cost(contract, sampler, selection)
    work = move_program.work_bound(program)
    if work and not all(callable(getattr(task, name, None)) for name in ("decode", "encode")):
        raise ValueError("Candidate moves require the package's public decode and encode operations")
    sampling_tariff = sampler["steps"] * contract["costs"]["sample_step"]
    integer(sampling_tariff, "attempted sampler tariff", 1)
    current = draw_tariff + contract["costs"]["verify"]
    if current + work > allowance:
        raise ValueError("The paired allowance must fund one complete draw on each arm")
    return dict(
        per_arm_allowance=allowance,
        total_reservation=2 * allowance,
        tariff_version=TARIFF_VERSION,
        draw_tariff=draw_tariff,
        sampling_tariff=sampling_tariff,
        move_repair_tariff=draw_tariff - sampling_tariff,
        verification_tariff=contract["costs"]["verify"],
        work_bound=work,
        draw_reservation={"control": current, "proposal": current + work},
        sampler=sampler,
    )


def _gain(contract, before, current):
    if current is None:
        return 0
    base = contract["invalid_reward"] if before is None else before
    return _exact(score_value(current) - score_value(base))


def _next_utility(contract, current, known, row):
    kind = contract["terminal_utility"]["kind"]
    score = row["verified_score"]
    if kind == "best_score":
        if current is None or score_value(score) > score_value(current):
            return score
    elif score_value(score) >= score_value(contract["quality_bar"]):
        if kind == "new_classes" and digest(row["key"]) not in known:
            return current + 1
        if kind == "first_witness" and not current:
            return 1
    return current


def _confirm(task, contract, row):
    """Replay the package's exact verdict; use its independently registered checker when admitted."""
    witness = stages.verified(task, deepcopy(row["object"]), contract["invalid_reward"])
    expected = dict(valid=True, key=row["key"], score=row["verified_score"])
    if (
        encoded({k: witness[k] for k in expected}) != encoded(expected)
        or encoded(witness["witness"]) != encoded(row["witness"])
        or encoded(witness["object"]) != encoded(row["object"])
    ):
        raise ValueError("Exact replay disagrees with the verified candidate")
    record = getattr(task, "admission", None)
    if record:
        objects = [row["object"]]
        if encoded(row["object"]) != encoded(row["repaired"]):
            objects.append(row["repaired"])
        checked = admission.independent_replay(contract["task"], record["installation"], objects)
        if encoded(checked) != encoded([expected] * len(objects)):
            raise ValueError("Independent checker disagrees with the verified candidate")
    return "registered_checker" if record else "package_verifier"


def _raw_input(row, field, value, task):
    """Retain the proposed coordinates even on shape failure; encode nonfinite numbers as diagnostics."""
    numeric = value.tolist() if hasattr(value, "tolist") else value
    try:
        row[field] = json.loads(json.dumps(numeric), parse_constant=lambda value: {"nonfinite": value})
    except (ValueError, TypeError):
        row[field] = {"unreadable_type": type(value).__name__}
        raise ValueError(f"{field} must contain numerical JSON coordinates") from None
    array = np.asarray(numeric)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{field} must contain finite numerical coordinates")
    if hasattr(task, "shape") and array.shape != tuple(task.shape):
        raise ValueError(f"{field} shape {array.shape} differs from the declared task shape {task.shape}")
    return deepcopy(row[field])


def _matched_inputs(control, proposal):
    """Every paired draw uses the same sampler and authorized pre-VM local move."""
    if any(encoded(control.get(k)) != encoded(proposal.get(k)) for k in ("raw", "move_output")):
        return False
    if "repair_input" not in control or "repair_input" not in proposal:
        return True
    if encoded(control["repair_input"]) != encoded(proposal["repair_input"]):
        return True
    return all(
        encoded(control.get(k)) == encoded(proposal.get(k))
        for k in ("repaired", "valid", "admissible", "key", "verified_score", "witness")
    )


def _attempt(
    *, task, policy, model, contract, recipe, program, stream, parent, index, price, name, arm, known
):
    sampler = price["sampler"]
    constraints = sampler.get("constraints", contract["constraints"])
    seed = seed_for(contract, "paired-move", stream, "draw", index)
    rs = seed_for(contract, "paired-move", stream, "repair", index)
    ps = seed_for(contract, "paired-move", stream, "proposal", index)
    choice = recipe.get("local_action", "default")
    charges = dict(sampling=price["sampling_tariff"], move_repair=0, program=0, certificate=0)
    row = dict(
        index=index,
        parent=deepcopy(parent["object"]),
        parent_key=parent["key"],
        seed=seed,
        repair_seed=rs,
        proposal_seed=ps,
        sampler_constraints=constraints,
        local_action=choice,
        valid=False,
        admissible=False,
        work=0,
        charges=charges,
    )
    # The signed package tariff combines move and repair. Debit it once, at whichever
    # package operation is invoked first. An identity move performs no package call.
    stage = "draw"
    improved = None
    try:
        raw = stages.draw(
            task, policy, model, deepcopy(row["parent"]), recipe["radius"], [seed], sampler, constraints
        )[0]
        raw = _raw_input(row, "raw", raw, task)
        stage = "local_action"
        if local_actions.option(contract, choice)["move"] != "flow":
            charges["move_repair"] = price["move_repair_tariff"]
        moved, repair = local_actions.prepare(task, contract, row["parent"], raw, rs, choice)
        moved = _raw_input(row, "move_output", moved, task)
        candidate = moved
        if name == "proposal" and price["work_bound"]:
            stage = "decode"
            decoded = task.decode(deepcopy(moved))
            stage = "proposal"
            edited, row["work"] = move_program.apply(program, row["parent"], decoded, ps)
            row["proposed_object"] = edited
            if encoded(edited) != encoded(decoded):
                stage = "encode"
                candidate = task.encode(deepcopy(edited))
        candidate = _raw_input(row, "repair_input", candidate, task)
        stage = "repair"
        charges["move_repair"] = price["move_repair_tariff"]
        row["repaired"] = task.repair(deepcopy(candidate), repair, rs)
        stage = "verify"
        result = stages.verified(task, deepcopy(row["repaired"]), contract["invalid_reward"])
        row.update(
            valid=result["valid"],
            object=result["object"],
            verified_score=result["score"],
            key=result["key"],
            witness=result["witness"],
        )
        row["admissible"] = stages.satisfies_constraints(task, result, contract, constraints)
        if row["admissible"]:
            improved = _next_utility(contract, arm["utility"], known, row)
            if improved != arm["utility"]:
                stage = "certificate"
                charges["certificate"] = price["verification_tariff"]
                row["checked_by"] = _confirm(task, contract, row)
        else:
            row["failure"] = dict(
                stage="admissibility", kind="invalid_candidate", error="Invalid or inadmissible candidate"
            )
    except Exception as error:
        if isinstance(error, move_program.MoveError):
            row["work"] = error.work
        reject = stage in ("proposal", "encode", "repair") and isinstance(
            error, (ValueError, TypeError, KeyError, IndexError, ArithmeticError)
        )
        row["failure"] = dict(
            stage=stage,
            kind="invalid_candidate" if reject else "execution_error",
            error=f"{type(error).__name__}: {str(error)[:512]}",
        )
        improved = None
    if type(row["work"]) is not int or not 0 <= row["work"] <= price["work_bound"]:
        raise RuntimeError("Program work exceeded its reserved bound")
    charges["program"] = row["work"]
    row["charged"] = sum(charges.values())
    arm["charged"] += row["charged"]
    arm["remaining"] -= row["charged"]
    arm["work"] += row["work"]
    if arm["remaining"] < 0:
        raise RuntimeError("Paired arm exceeded its allowance")
    arm["receipts"].append(row)
    if "failure" in row:
        arm["failures"] += 1
        return row["failure"]["kind"] == "execution_error"
    if improved is not None and improved != arm["utility"]:
        arm["utility"] = improved
        arm["gain"] = _gain(contract, arm["utility_before"], improved)
        arm["target_reached"] = score_value(improved) >= score_value(contract["terminal_utility"]["target"])
        if contract["terminal_utility"]["kind"] == "new_classes":
            known.add(digest(row["key"]))
        arm["certificates"].append(
            dict(
                arm=name,
                stream=stream,
                index=index,
                contract_hash=digest(contract),
                contract_version=contract["version"],
                receipt_hash=digest(row),
                object=deepcopy(row["object"]),
                witness=deepcopy(row["witness"]),
                key=row["key"],
                verified_score=row["verified_score"],
                checked_by=row["checked_by"],
                utility=improved,
                target_reached=arm["target_reached"],
                cost=arm["charged"],
            )
        )
    return False


def run_pair(*, contract, snapshot, recipe, task, policy, store, allowance, program, stream):
    """Evaluate matched draw indices until each arm uses its own equal tariff opportunity."""
    if not isinstance(stream, str) or len(stream) != 32 or any(ch not in "0123456789abcdef" for ch in stream):
        raise ValueError("Use a persisted fresh 128-bit hexadecimal stream per paired block")
    price = quote(
        contract=contract, snapshot=snapshot, recipe=recipe, task=task, allowance=allowance, program=program
    )
    before = snapshot["utility_before"]
    start_at_target = before is not None and score_value(before) >= score_value(
        contract["terminal_utility"]["target"]
    )
    arms = {
        name: dict(
            utility_before=before,
            utility=before,
            gain=0,
            target_reached=start_at_target,
            charged=0,
            remaining=allowance,
            work=0,
            failures=0,
            receipts=[],
            certificates=[],
        )
        for name in ("control", "proposal")
    }
    known = {name: set(snapshot.get("known_class_hashes", ())) for name in arms}
    parents = snapshot["parents"]
    model = store.get(snapshot["checkpoint"])
    index = 0
    complete = True
    pair_failure = None
    while True:
        active = [name for name, arm in arms.items() if arm["remaining"] >= price["draw_reservation"][name]]
        if not active:
            break
        parent_seed = seed_for(
            contract, "paired-move", stream, "parent", index // recipe.get("group_size", 1)
        )
        parent = parents[parent_seed % len(parents)]
        uncertain = False
        for name in active:
            failure = _attempt(
                task=task,
                policy=policy,
                model=model,
                contract=contract,
                recipe=recipe,
                program=program,
                stream=stream,
                parent=parent,
                index=index,
                price=price,
                name=name,
                arm=arms[name],
                known=known[name],
            )
            uncertain = uncertain or failure
        if not uncertain and len(active) == 2:
            if not _matched_inputs(arms["control"]["receipts"][-1], arms["proposal"]["receipts"][-1]):
                pair_failure = {"stage": "matched_inputs", "index": index}
                uncertain = True
        index += 1
        if uncertain or (
            success.any_public_hit(contract) and any(arm["target_reached"] for arm in arms.values())
        ):
            complete = not uncertain and all(
                arm["remaining"] < price["draw_reservation"][name] for name, arm in arms.items()
            )
            break
    return dict(
        **arms,
        complete=complete,
        pair_failure=pair_failure,
        charged=sum(arm["charged"] for arm in arms.values()),
        paired_gain_difference=_exact(
            score_value(arms["proposal"]["gain"]) - score_value(arms["control"]["gain"])
        ),
        stream=stream,
        tariff_version=TARIFF_VERSION,
        contract_hash=digest(contract),
        contract_version=contract["version"],
        snapshot_hash=digest(snapshot),
        checkpoint=snapshot["checkpoint"],
        recipe_hash=digest(recipe),
        program_hash=digest(program),
        per_arm_allowance=allowance,
    )
