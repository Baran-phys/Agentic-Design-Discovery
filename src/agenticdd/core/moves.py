"""Equal-resource comparison of Marvin's bounded move against the current sampler."""

from copy import deepcopy
from math import isfinite
from time import perf_counter

from agenticdd import move_program
from agenticdd.contract import digest, score_value, seed_for
from agenticdd.learning import select_parent
from agenticdd.core import field
from agenticdd.core.flow import _fit
from agenticdd.flow.discrete import corruption_details, corruption_options


def defaults(action, state, task):
    if action != "move_trial":
        raise ValueError(f"unknown move trial action {action}")
    return dict(
        hypothesis="",
        program=None,
        pairs=state["profile"]["groups"] * state["profile"]["children"],
        seconds_per_arm=None,
    )


def validate(action, state, task, settings):
    cfg = defaults(action, state, task)
    if set(settings) - cfg.keys():
        raise ValueError("unknown move trial settings")
    cfg.update(settings)
    passed = state["results"].get("capture", {}).get("passed") is True
    if "capture" in state.get("contract", {}):
        from agenticdd.marvin.lifecycle import admitted

        passed = admitted(state)
    if not passed or state.get("phase") not in ("group_probe", "live"):
        raise ValueError("a move trial requires a passing, current capture")
    if not isinstance(cfg["hypothesis"], str) or not cfg["hypothesis"].strip():
        raise ValueError("Marvin move requires an explicit hypothesis")
    move_program.work_bound(cfg["program"])
    if type(cfg["pairs"]) is not int or cfg["pairs"] < 1:
        raise ValueError("a move trial requires a positive integral number of pairs")
    cap = cfg["seconds_per_arm"]
    if cap is not None and (
        type(cap) not in (int, float) or not isfinite(cap) or cap <= 0
    ):
        raise ValueError("the equal per-arm time cap must be finite and positive")
    return cfg


def _edited(task, program, parent, raw, seed, origin):
    # Identity must preserve the raw sampler output, including continuous inputs
    # that decode lossily. Certifying the decoder's projection would change it.
    if not program["edits"]:
        return raw
    from agenticdd.core.runtime import _raw_object

    candidate = _raw_object(task, deepcopy(raw))
    try:
        proposed, work = move_program.apply(program, parent, candidate, seed)
        origin.update(move_work=work, proposed_object=proposed)
        if proposed != candidate:
            return task.encode(proposed)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as error:
        # The host records an invalid occurrence. It cannot credit the flow draw
        # as the proposal's repaired output when program application failed.
        origin["move_failure"] = dict(
            kind=type(error).__name__, reason=str(error), work=getattr(error, "work", 0)
        )
    return raw


def execute(action, state, task, settings, observe, remaining):
    cfg = validate(action, state, task, settings)
    fit = _fit(state)["checkpoint"]
    live = state["results"].get("live", {})
    checkpoint = live["checkpoint"] if live.get("fit_checkpoint") == fit else fit
    sampler = state["results"]["screen"]["sampler"]
    last = next(
        (
            event["settings"]
            for event in reversed(state.get("history", []))
            if event["action"] in ("live", "group_probe")
            and "radius" in event.get("settings", {})
        ),
        {},
    )
    radius = last.get("radius", 0.65)
    v6 = state["contract"].get("discovery_protocol") == 6
    if v6:
        recipe = state.get("launch_recipe")
        if not recipe or recipe != state.get("frozen_recipe"):
            raise ValueError("the optional move must use the frozen launch recipe")
        from agenticdd.sampling.sampling import assert_launch, launcher

        fit = state["results"]["screen"]["selected_checkpoint"]
        if {k: v for k, v in recipe.items() if k != "radius"} != sampler:
            raise ValueError("the optional move must use the measured frozen sampler")
        radius = recipe["radius"]
        assert_launch(
            state["results"]["capture"],
            launcher(state, sampler, {**state["profile"], "radius": radius}, fit),
        )
        checkpoint = live["checkpoint"] if live.get("fit_checkpoint") == fit else fit
    source = state["results"]["acquire"]
    protected = {
        row["key"]
        for row in source.get("holdout", []) + source.get("probe_holdout", [])
    }
    if v6:
        protected.update(
            r["key"]
            for k in ("elite_reference", "reference_pool", "validation_pool")
            for r in source.get(k, [])
        )
    parents = {
        row["key"]: dict(
            object=row["object"], score=row["score"], visits=0, best_child=None
        )
        for row in source["training"] + state.get("eligible_rows", [])
        if row["valid"] and row["key"] not in protected and not row.get("sealed")
    }
    if not parents:
        raise ValueError("a paired move needs an eligible verified public parent")
    policy = field.Policy(state["device"])
    blob = field.load(state["root"], checkpoint)
    # Shared model preparation is recorded as physical time once. Each arm's
    # standalone comparison is charged the full measured cost of its base draw.
    policy._read(task, blob)
    allotted = min(remaining() / 2, cfg["seconds_per_arm"] or float("inf"))
    allotted = max(0.0, allotted)
    names = ("current", "proposal")
    label = digest([checkpoint, sampler, radius, cfg["program"], cfg["hypothesis"]])[
        :16
    ]
    spent = {n: 0.0 for n in names}
    outcomes = {n: [] for n in names}
    raw_outcomes = {n: [] for n in names}
    shared = 0.0
    pairs = 0
    launch = corruption_details(task, sampler, radius)
    for index in range(cfg["pairs"]):
        if remaining() <= 0 or max(spent.values()) >= allotted:
            break
        parent_key = select_parent(parents)
        entry = parents[parent_key]
        entry["visits"] += 1
        parent = entry["object"]
        base = seed_for(state, "move-pair", state["revision"], index)
        proposal_seed = seed_for({"seed": base}, "program")
        repair_seed = seed_for({"seed": base}, "repair")
        start = perf_counter()
        raw = policy.sample_many(
            task,
            blob,
            parent,
            radius,
            [base],
            sampler["sampler"],
            sampler["steps"],
            sampler["constraints"],
            **corruption_options(sampler),
        )[0]
        duration = perf_counter() - start
        shared += duration
        for name in names:
            spent[name] += duration
        # Alternate order so that terminal hits or the common deadline cannot
        # systematically favor the identity arm at the final pair.
        for name in names[:: (-1 if index % 2 else 1)]:
            if remaining() <= 0 or spent[name] >= allotted:
                break
            start = perf_counter()
            origin = dict(
                **launch,
                arm=name,
                pair=index,
                checkpoint=checkpoint,
                parent_key=parent_key,
                parent=parent,
                draw_seed=base,
                program_seed=proposal_seed,
                program_digest=label,
                raw_flow_proposal=raw,
            )
            if name == "proposal":
                candidate = _edited(
                    task, cfg["program"], parent, deepcopy(raw), proposal_seed, origin
                )
            else:
                candidate = raw
            row = observe(
                candidate,
                repair_seed,
                stage="move_trial",
                recipe=f"{label}/{name}",
                origin=origin,
                sealed=False,
            )
            spent[name] += perf_counter() - start
            visible = not (v6 and row.get("sealed"))
            result = row["score"] if visible else state["invalid_reward"]
            outcomes[name].append((spent[name], result, bool(row["valid"] and visible)))
            if v6:
                raw_outcomes[name].append(
                    (
                        row.get("raw_score", result),
                        bool(row.get("raw_valid") and visible),
                    )
                )
        if min(map(len, outcomes.values())) <= index:
            break
        pairs += 1
    horizon = min(allotted, *spent.values())
    arms = {}
    for name in names:
        attempts = outcomes[name]
        eligible = [
            score
            for finished, score, valid in attempts
            if finished <= horizon and valid
        ]
        arms[name] = dict(
            cap_seconds=allotted,
            standalone_seconds=spent[name],
            draws=len(attempts),
            invalid=sum(not valid for _, _, valid in attempts),
            matched_draws=sum(t <= horizon for t, _, _ in attempts),
            best_at_common_time=max(eligible, key=score_value, default=None),
        )
    wins = ties = losses = raw_wins = repair_wins = 0
    for i, (a, b) in enumerate(zip(outcomes["current"], outcomes["proposal"])):
        if max(a[0], b[0]) > horizon:
            break
        diff = score_value(b[1]) - score_value(a[1])
        wins += diff > 0
        if v6 and diff > 0:
            control, proposal = raw_outcomes["current"][i], raw_outcomes["proposal"][i]
            raw_gain = proposal[1] and score_value(proposal[0]) > score_value(
                control[0] if control[1] else state["invalid_reward"]
            )
            raw_wins += int(raw_gain)
            repair_wins += int(not raw_gain)
        ties += diff == 0
        losses += diff < 0
    return dict(
        **launch,
        complete=pairs == cfg["pairs"],
        reason="paired_complete" if pairs == cfg["pairs"] else "move_time_cap",
        checkpoint=checkpoint,
        hypothesis=cfg["hypothesis"],
        program=cfg["program"],
        program_digest=label,
        arms=arms,
        shared_sampling_seconds=shared,
        comparison_seconds=horizon,
        completed_pairs=pairs,
        matched_pairs=wins + ties + losses,
        proposal_wins=raw_wins if v6 else wins,
        **(
            {"post_repair_wins": wins, "repair_attributed_wins": repair_wins}
            if v6
            else {}
        ),
        ties=ties,
        proposal_losses=losses,
    )
