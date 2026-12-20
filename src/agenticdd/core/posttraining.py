"""Parent-conditioned generation, signed sibling credit, and isolated development trials."""

import math
from collections import deque

import numpy as np
from scipy.stats import beta

from agenticdd.contract import digest, score_value, seed_for
from agenticdd.learning import labels, select_parent
from agenticdd.core import exact, field
from agenticdd.core.flow import _fit
from agenticdd.core.sampling import collect, indexed_seeds
from agenticdd.flow.discrete import corruption_details, corruption_options


def _distance(task, left, right):
    if getattr(task, "categorical_sizes", None):
        return float(
            np.mean(
                np.asarray(task.categorical_tokens(left))
                != np.asarray(task.categorical_tokens(right))
            )
        )
    return float(
        np.linalg.norm(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))
    )


def _relative(old, new):
    a = sum(float(x.detach().double().square().sum()) for x in old.parameters())
    v = sum(
        float((x.detach().double() - y.detach().double()).square().sum())
        for x, y in zip(old.parameters(), new.parameters())
    )
    return math.sqrt(v / max(1e-30, a))


def _archive(rows):
    return {
        r["key"]: dict(object=r["object"], score=r["score"], visits=0, best_child=None)
        for r in rows
        if r["valid"]
    }


def _scope(state, sampler, fit, settings):
    return digest(
        [
            fit["checkpoint"],
            sampler,
            settings["children"],
            settings["groups"],
            state.get("codec"),
        ]
    )


def _interval(count, n):
    return [
        float(beta.ppf(0.025, count, n - count + 1)) if count else 0.0,
        float(beta.isf(0.025, count + 1, n - count)) if count < n else 1.0,
    ]


def _buffer_refit(state, task, current, extra, remaining, seed, iteration):
    from agenticdd.core import flow

    # Include eligible verified children already drawn within this block. The
    # sealed validation and reference classes are filtered by the fit worker.
    candidates = {r["key"]: r for r in state.get("eligible_rows", [])}
    candidates.update(extra)
    eligible = sorted(
        candidates.values(), key=lambda r: (-score_value(r["score"]), r["key"])
    )
    if "_representatives" in state:
        eligible = [{k: v for k, v in row.items() if k != "_occurrence"} for row in eligible]
    working = dict(state, eligible_rows=eligible)
    settings = flow.defaults("refit", working, task)
    flow.validate("refit", working, task, settings)
    rows = flow._fit_rows(working, True)
    start = field.store(state["root"], current)
    receipt = field.train(
        working,
        task,
        settings,
        rows,
        state["results"]["acquire"]["holdout"],
        start,
        remaining,
        seed,
    )
    return {
        k: receipt[k]
        for k in (
            "complete",
            "checkpoint",
            "updates",
            "completed_passes",
            "seconds",
            "reason",
        )
    } | dict(
        iteration=iteration,
        start_checkpoint=start,
        training_rows=len(rows),
        settings=settings,
        corpus=flow._store_corpus(working, rows),
    )


def _eligible_groups(groups, removed, refuted):
    """Reconnect pending children just like children already in the archive."""
    for parent, rows in groups:
        while parent in removed:
            parent = removed[parent]
        yield parent, [r for r in rows if r["key"] not in refuted]


def run(action, state, task, settings, observe, remaining, seed):
    fit = _fit(state)
    ref = fit["checkpoint"]
    from agenticdd.marvin.lifecycle import admitted

    if not admitted(state):
        raise ValueError("FlowTTD requires a passing capture")
    screen = state["results"]["screen"]
    sampler = screen["sampler"]
    version = state.get("contract", {}).get("discovery_protocol")
    conditional = version in (5, 6)
    if conditional:
        from agenticdd.sampling import sampling as parent_sampling

        if screen.get("source_fit_checkpoint") != fit.get("loss_checkpoint", ref):
            raise ValueError("Supervised fit changed after launch capture")
        ref = screen["selected_checkpoint"]
        geometry = settings
        if version == 6:
            recipe = state.get("launch_recipe") or {}
            if (
                recipe != state.get("frozen_recipe")
                or {k: v for k, v in recipe.items() if k != "radius"} != sampler
            ):
                raise ValueError("FlowTTD requires the frozen capture recipe")
            if action == "live" and settings["radius"] != recipe["radius"]:
                raise ValueError("live radius differs from the frozen capture recipe")
            geometry = {**state["profile"], "radius": recipe["radius"]}
        launch = parent_sampling.launcher(state, sampler, geometry, ref)
        if version == 5:
            parent_sampling.assert_launch(screen, launch)
        parent_sampling.assert_launch(state["results"]["capture"], launch)
    policy = field.Policy(state["device"])
    launch_details = corruption_details(task, sampler, settings["radius"])
    previous_live = state["results"].get("live", {})
    inline_refit = action == "live" and "resamples" in state["profile"]
    continuing = previous_live.get("fit_checkpoint") == ref and (
        not inline_refit or previous_live.get("scope") == digest(launch)
    )
    start = (
        previous_live.get("checkpoint", ref) if action == "live" and continuing else ref
    )
    current = field.load(state["root"], start)
    reference_key = (
        previous_live.get("nft_reference_checkpoint", ref)
        if inline_refit and continuing
        else ref
    )
    reference = field.load(state["root"], reference_key)
    supervised_corpus = None
    if inline_refit:
        supervised_corpus = (
            previous_live.get("supervised_corpus") if continuing else None
        ) or fit.get("corpus")
    buffer_refits = []
    buffer = {}
    refit_incomplete = False
    training = state["results"]["acquire"]["training"]
    blocked = {r["key"] for r in state["results"]["acquire"]["holdout"]}
    if version == 6:
        data = state["results"]["acquire"]
        blocked.update(
            r["key"]
            for k in (
                "elite_reference",
                "reference_pool",
                "validation_pool",
                "probe_holdout",
            )
            for r in data.get(k, [])
        )
    population = (
        training[:] if action == "trial" else training + state.get("eligible_rows", [])
    )
    if conditional and not (action == "live" and continuing):
        population = parent_sampling.fitted_rows(state)
    # Designs that the exact check refuted (fast-reward problems) are not parents again.
    # They stay in the FlowTTD update like any other child.
    fast = exact.enabled(task, version)
    refuted = set(state.get("refuted_keys", ())) if fast else set()
    barred = blocked | refuted
    archive = _archive(r for r in population if r["key"] not in barred)
    rule = state.get("contract", {}).get("parent_selection") if conditional else None
    if rule:
        from agenticdd.sampling import parent_selection

        # The launch population is the seed set on every call; counts, parent
        # links and admitted children come from the previous live call.
        archive = parent_selection.seed_archive(
            r for r in parent_sampling.fitted_rows(state) if r["key"] not in barred
        )
        lineage = {"expansions": 0, "admitted": False}
        saved = previous_live.get("_parent_state") if action == "live" and continuing else None
        if saved:
            parent_selection.restore(
                archive,
                lineage,
                saved,
                {
                    r["key"]: r
                    for r in training + state.get("eligible_rows", [])
                    if r["key"] not in barred
                },
                representatives={k: r for k, r in state.get("_representatives", {}).items() if k not in barred},
            )
    if not archive:
        raise ValueError("FlowTTD has no eligible parent")
    scope = digest(launch) if conditional else _scope(state, sampler, fit, settings)
    metrics = []
    applied = 0
    is_probe = action == "group_probe"
    trial = action == "trial"
    count = 1 if is_probe else settings["iterations"]
    offset = state.get("live_iterations", 0) if action == "live" else 0
    controls = []
    if version == 6:
        window = state["profile"]["collapse_window_children"]
        previous_keys = (
            previous_live.get("_window_keys", []) if action == "live" else []
        )
        recent = deque(previous_keys, maxlen=window)
    try:
        for i in range(count):
            if not archive or remaining() <= 0:
                break
            iteration = offset + i
            batch = []
            maxima = []
            frozen_maxima = []
            parent_scores = []
            keys = set()
            frozen_keys = set()
            informative = 0
            withheld = 0
            newrows = []
            kept = []
            removed = {}
            diagnostics = None
            if rule:
                selector = parent_selection.LineageSelector(archive, lineage)
            else:
                selector = parent_sampling.LaunchSelector(archive) if conditional else None
            for g in range(settings["groups"]):
                if not archive or remaining() <= 0:
                    break
                if conditional:
                    key, entry, base, seeds, repairs, origin, draw = (
                        parent_sampling.draw_group(
                            policy,
                            task,
                            current,
                            sampler,
                            settings,
                            archive,
                            selector,
                            seed,
                            iteration,
                            g,
                            observe,
                            remaining,
                            stage=action,
                            revision=state["revision"],
                            attempt=state.get("capture_attempts", 0),
                            supervised_corpus=supervised_corpus,
                        )
                    )
                    parent, r = entry["object"], settings["radius"]
                else:
                    key = select_parent(archive)
                    entry = archive[key]
                    parent = entry["object"]
                    r = settings["radius"]
                    entry["visits"] += 1
                    base = seed_for({"seed": seed}, "iteration", iteration, "group", g)
                    seeds = indexed_seeds(base, "proposal", 0, settings["children"])
                    repairs = indexed_seeds(base, "repair", 0, len(seeds))
                    origin = dict(
                        iteration=iteration, group=g, parent_key=key, radius=r
                    )
                    draw = collect(
                        policy,
                        task,
                        current,
                        sampler,
                        seeds,
                        repairs,
                        observe,
                        remaining,
                        stage=action,
                        arm="learned",
                        parent=parent,
                        radius=r,
                        origin=origin,
                    )
                if diagnostics is None:
                    diagnostics = (parent, seeds, [raw for raw, _ in draw])
                scored = [
                    score_value(
                        row["score"]
                        if row["valid"] and (version != 6 or not row.get("sealed"))
                        else state["invalid_reward"]
                    )
                    for _, row in draw
                ]
                maxima.append(max(scored))
                parent_scores.append(score_value(entry["score"]))
                local = [
                    row
                    for _, row in draw
                    if row["valid"]
                    and not row.get("sealed")
                    and row["key"] not in blocked
                ]
                if rule:
                    kept.append((key, [r for r in local if r["key"] not in refuted]))
                if inline_refit:
                    buffer.update((row["key"], row) for row in local)
                keys.update(row["key"] for row in local)
                if version == 6:
                    recent.extend(
                        row["key"] if row["valid"] and not row.get("sealed") else None
                        for _, row in draw
                    )
                newrows.extend(
                    row
                    for row in local
                    if version != 6 or score_value(row["score"]) >= parent_scores[-1]
                )
                if local:
                    best = max(local, key=lambda row: score_value(row["score"]))[
                        "score"
                    ]
                    if entry["best_child"] is None or score_value(best) > score_value(
                        entry["best_child"]
                    ):
                        entry["best_child"] = best
                if fast:
                    # Only restrict future choices. All siblings still receive credit.
                    fresh = set(state.get("refuted_keys", ())) - refuted
                    refuted.update(fresh)
                    barred.update(fresh)
                    gone = fresh.intersection(archive)
                    if gone and rule:
                        blocked_keys = {k for k, j in selector.index.items() if selector.blocked[j]}
                        removed.update({k: archive[k]["parent"] for k in gone})
                        parent_selection._remove(archive, removed)
                        if archive:
                            selector = parent_selection.LineageSelector(archive, lineage)
                            for k in blocked_keys.intersection(archive):
                                selector.blocked[selector.index[k]] = True
                    elif gone:
                        for k in gone:
                            del archive[k]
                        if archive:
                            selector = parent_sampling.LaunchSelector(archive)
                # A group's credit depends on every sibling. Omit the full group if
                # any sibling belongs to an immutable supervised validation class.
                if any(row["key"] in blocked or row.get("sealed") for _, row in draw):
                    withheld += 1
                elif (
                    len(
                        set(scored)
                        if version == 6
                        else {score_value(row["score"]) for row in local}
                    )
                    > 1
                ):
                    informative += 1
                    for (raw, _), label, reward in zip(draw, labels(scored), scored):
                        item = dict(parent=parent, radius=r, raw=raw, label=label, **corruption_options(sampler))
                        if conditional:
                            item["reward"] = reward
                        batch.append(item)
                if not is_probe and version != 6:
                    frozen = collect(
                        policy,
                        task,
                        reference,
                        sampler,
                        seeds,
                        repairs,
                        parent_sampling.sibling_observer(observe, repairs)
                        if conditional
                        else observe,
                        remaining,
                        stage=action,
                        arm="frozen",
                        parent=parent,
                        radius=r,
                        origin=origin,
                    )
                    frozen_maxima.append(
                        max(
                            score_value(
                                row["score"]
                                if row["valid"]
                                and (version != 6 or not row.get("sealed"))
                                else state["invalid_reward"]
                            )
                            for _, row in frozen
                        )
                    )
                    frozen_keys.update(
                        row["key"]
                        for _, row in frozen
                        if row["valid"]
                        and not row.get("sealed")
                        and row["key"] not in blocked
                    )
            if len(maxima) != settings["groups"]:
                break
            fraction = informative / settings["groups"]
            if is_probe:
                return dict(
                    **launch_details,
                    complete=True,
                    passed=fraction >= state["profile"]["informative_fraction"],
                    informative_fraction=fraction,
                    informative_groups=informative,
                    groups=settings["groups"],
                    withheld_groups=withheld,
                    interval=_interval(informative, settings["groups"]),
                    fit_checkpoint=ref,
                )
            weight = 0.0
            displacement = 0.0
            if batch and remaining() > 0:
                next_blob = policy.update(
                    task,
                    current,
                    reference,
                    batch,
                    {
                        k: settings[k]
                        for k in ("lr", "nft_beta", "nft_reference_coefficient")
                    },
                    seed_for({"seed": seed}, "update", iteration),
                )
                before = policy._read(task, current)[0]
                after = policy._read(task, next_blob)[0]
                weight = _relative(before, after)
                parent, seeds, old_raw = diagnostics
                new_raw = policy.sample_many(
                    task,
                    next_blob,
                    parent,
                    settings["radius"],
                    seeds,
                    sampler["sampler"],
                    sampler["steps"],
                    sampler["constraints"],
                    **corruption_options(sampler),
                )
                exploration = sum(
                    _distance(task, task.encode(parent), x) for x in old_raw
                )
                dist = sum(_distance(task, x, y) for x, y in zip(old_raw, new_raw))
                displacement = dist / exploration if exploration else None
                current = next_blob
                applied += int(weight > 0)
            elif batch:
                break
            if rule:
                if refuted:
                    kept = _eligible_groups(kept, removed, refuted)
                parent_selection.insert(archive, kept)
                if i == 0 and not trial and not lineage["admitted"]:
                    # As below: other public designs enter after the first whole
                    # iteration of a launch, also when an earlier call stopped inside it.
                    lineage["admitted"] = True
                    parent_selection.admit(
                        archive,
                        (
                            r
                            for r in state.get("eligible_rows", [])
                            if r["valid"] and r["key"] not in barred
                        ),
                    )
                newrows = []
            elif conditional and i == 0 and not trial:
                # The launch population stays frozen for the whole first
                # iteration. Public observations become parents thereafter.
                newrows.extend(
                    r
                    for r in state.get("eligible_rows", [])
                    if r["valid"] and r["key"] not in blocked
                )
            if refuted:
                newrows = [r for r in newrows if r["key"] not in refuted]
            for row in newrows:
                archive.setdefault(
                    row["key"],
                    dict(
                        object=row["object"],
                        score=row["score"],
                        visits=0,
                        best_child=None,
                    ),
                )
            # Conditional sibling maximum averaged over the same parent groups.
            learned_max = float(sum(maxima) / len(maxima))
            baseline = parent_scores if version == 6 else frozen_maxima
            gain = float(sum(x - y for x, y in zip(maxima, baseline)) / len(maxima))
            frozen_max = (
                float(sum(frozen_maxima) / len(frozen_maxima))
                if frozen_maxima
                else None
            )
            metrics.append(
                dict(
                    iteration=iteration,
                    best=float(max(maxima)),
                    best_of_k=learned_max,
                    **(
                        {"mean_best_child_gain": gain}
                        if version == 6
                        else {
                            "frozen_best_of_k": frozen_max,
                            "frozen_classes": len(frozen_keys),
                        }
                    ),
                    k=settings["children"],
                    distinct_classes=len(keys),
                    collapse=len(keys) * 2 < len(frozen_keys),
                    informative_groups=informative,
                    groups=settings["groups"],
                    withheld_groups=withheld,
                    relative_weight_change=weight,
                    update_over_exploration=displacement,
                    applied=bool(weight),
                )
            )
            if version == 6:
                unique = len(set(recent) - {None})
                metrics[-1].update(
                    **launch_details,
                    collapse=len(recent) == window
                    and unique / window
                    < state["profile"]["collapse_distinct_class_fraction_min"],
                    recent_children=len(recent),
                    recent_distinct_class_fraction=unique / len(recent),
                )
            controls.append(gain)
            completed = iteration + 1
            at_end = (
                state.get("mode") in ("qualification", "rehearsal")
                and not state.get("open_ended")
                and completed >= state["profile"]["live_iterations"]
            )
            if (
                inline_refit
                and completed % state["profile"]["refit_interval"] == 0
                and not at_end
            ):
                refit_incomplete = True
                receipt = _buffer_refit(
                    state,
                    task,
                    current,
                    buffer,
                    remaining,
                    seed_for({"seed": seed}, "buffer_refit", iteration),
                    completed,
                )
                buffer_refits.append(receipt)
                metrics[-1]["buffer_refit"] = {
                    k: receipt[k]
                    for k in ("complete", "updates", "completed_passes", "corpus")
                }
                if not receipt["complete"]:
                    break
                refit_incomplete = False
                reference_key = receipt["checkpoint"]
                supervised_corpus = receipt["corpus"]
                current = reference = field.load(state["root"], reference_key)
    except TimeoutError:
        # The host retains all verified occurrences, including the partial
        # group. Only whole settled iterations can carry a policy update.
        pass
    if is_probe:
        return dict(
            complete=False,
            passed=False,
            reason="time_budget",
            groups=0,
            interrupted_iteration=offset,
        )
    done = len(metrics) == count and not refit_incomplete
    trials = sum(
        1
        for entry in state.get("history", [])
        if entry.get("action") == "trial"
        and entry.get("result", {}).get("scope") == scope
        and entry["result"].get("complete")
        and entry["result"].get("updates", 0) > 0
    )
    if trial and done and applied:
        trials += 1
    return dict(
        **launch_details,
        **({"_window_keys": list(recent)} if version == 6 and action == "live" else {}),
        **(
            {"_parent_state": parent_selection.dump(archive, lineage)}
            if rule and action == "live"
            else {}
        ),
        **(
            dict(
                buffer_refits=buffer_refits,
                buffer_refit_count=len(buffer_refits),
                nft_reference_checkpoint=reference_key,
                supervised_corpus=supervised_corpus,
            )
            if inline_refit
            else {}
        ),
        complete=done,
        reason="buffer_refit_budget"
        if refit_incomplete
        else "iterations_complete"
        if done
        else "time_budget",
        checkpoint=field.store(state["root"], current),
        fit_checkpoint=ref,
        start_checkpoint=start,
        comparison="mean best-child minus own parent reward"
        if version == 6
        else "paired equal-draw frozen checkpoint; no compute-matched efficacy claim",
        scope=scope,
        iterations=len(metrics),
        updates=applied,
        metrics=metrics,
        observed_trials=trials,
        interrupted_iteration=None if done else offset + len(metrics),
        trusted=trials >= state["profile"]["trusted_trials"],
        trial_value=float(np.mean(controls)) if controls else None,
    )
