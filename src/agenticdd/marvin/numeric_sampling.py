"""Paired radius sweeps, step resolution and formal elite-reference panels."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import math
import random

import numpy as np

from agenticdd.contract import digest, score_value, seed_for
from agenticdd.discrete_policy import alphabet_sizes
from agenticdd.core import field
from agenticdd.core.flow import _fit
from agenticdd.core.sampling import collect, indexed_seeds, _changed
from agenticdd.sampling.sampling import LaunchSelector, fitted_rows, launcher, matched_edit, sibling_observer, update_best
from agenticdd.core.posttraining import _archive
from agenticdd.flow.discrete import corruption_details
from agenticdd.marvin.lifecycle import corruption_setting, local_move_setting, screen_ready
from agenticdd.marvin.numeric_capture import _wire, decide


def arm_metrics(groups, known):
    successes = copies = valid = slots = 0
    for parent, siblings in groups:
        slots += len(siblings)
        usable = [r for r in siblings if r["valid"] and not r.get("sealed")]
        valid += sum(bool(r["valid"]) for r in siblings)
        copies += sum(r["key"] == parent["key"] for r in usable)
        if usable:
            best = max(score_value(r["score"]) for r in usable)
            successes += best >= score_value(parent["score"]) and any(
                score_value(r["score"]) == best
                and r["key"] not in known
                and r["key"] != parent["key"]
                for r in usable
            )
    return dict(
        parents=len(groups),
        draws=slots,
        validity=valid / slots,
        parent_copy_fraction=copies / slots,
        novel_best_child_at_least_parent=successes / len(groups),
    )


def _histogram_distance(left, right):
    a, b = Counter(left), Counter(right)
    return sum(abs(a[k] - b[k]) for k in a.keys() | b.keys()) / (2 * len(left))


def resolution_decision(left, right, p, *, reference=None, random_sampler=False):
    """Compare the rewards drawn with k and with 2k sampler steps from the same seeds.

    For the midpoint sampler the same seed gives nearly the same sample at both step counts, so
    the distance measures the integration error and must stay below the tolerance. A sampler that
    draws random jumps at every step (the discrete one) gives independent draws at k and 2k steps:
    the distance is then sampling noise. For such a sampler (``random_sampler``) the number of steps
    is fixed by rule, and the distance is reported beside its noise level without deciding.
    """
    if len(left) != len(right) or not left:
        raise ValueError("paired resolution draws require two equal, nonempty samples")
    binning = {}
    if reference is not None and "resamples" in p:
        values = set(left).union(right, reference)
        grouped = len(values) > 64 or any(v.denominator != 1 for v in values)
        cuts = []
        if grouped:
            order = sorted(reference)
            cuts = sorted({order[len(order) * j // 20] for j in range(1, 20)})
            left, right = (
                [bisect_right(cuts, v) for v in series] for series in (left, right)
            )
        binning = dict(
            binning="parent_quantiles" if grouped else "exact",
            cut_points=[str(x) for x in cuts],
        )
    distance = _histogram_distance(left, right)
    if random_sampler:
        import random

        pooled = sorted(list(left) + list(right))
        rng = random.Random(len(pooled))  # fixed, so that the report is reproducible
        splits = []
        for _ in range(200):
            rng.shuffle(pooled)
            splits.append(_histogram_distance(pooled[: len(left)], pooled[len(left):]))
        return dict(
            rule="fixed_steps_reported_only",
            decides=False,
            **binning,
            draws=len(left),
            histogram_distance=distance,
            noise_median=sorted(splits)[len(splits) // 2],
            noise_95th=sorted(splits)[int(0.95 * len(splits))],
            tolerance=p["histogram_distance_max"],
            passed=len(left) >= p["resolution_draws"],
        )
    return dict(
        rule="point_estimate",
        **binning,
        draws=len(left),
        histogram_distance=distance,
        tolerance=p["histogram_distance_max"],
        passed=len(left) >= p["resolution_draws"]
        and distance <= p["histogram_distance_max"],
    )


def _distance(task, parent, raw):
    if alphabet_sizes(task):
        a, b = (
            task.categorical_tokens(task.encode(parent)),
            task.categorical_tokens(raw),
        )
        return sum(x != y for x, y in zip(a, b))
    return float(np.linalg.norm(np.asarray(task.encode(parent)) - np.asarray(raw)))


def _draw(
    policy,
    task,
    blob,
    sampler,
    parent,
    radius,
    ids,
    repairs,
    observe,
    remaining,
    stage,
    arm,
    **origin,
):
    return collect(
        policy,
        task,
        blob,
        sampler,
        ids,
        repairs,
        sibling_observer(observe, repairs),
        remaining,
        stage=stage,
        arm=arm,
        parent=parent["object"],
        radius=radius,
        zero=arm == "zero_field",
        origin=dict(
            parent_key=parent["key"],
            parent_score=parent["score"],
            radius=radius,
            arm=arm,
            **origin,
        ),
    )


def _paired(
    policy, task, blob, sampler, parent, radius, n, seed, observe, remaining, **origin
):
    ids = indexed_seeds(seed, "proposal", 0, n)
    repairs = indexed_seeds(seed, "repair", 0, n)
    args = (
        policy,
        task,
        blob,
        sampler,
        parent,
        radius,
        ids,
        repairs,
        observe,
        remaining,
        "screen",
    )
    learned = _draw(*args, "learned", **origin)
    zero = _draw(*args, "zero_field", **origin)
    edits = []
    for i, (raw, _) in enumerate(learned):
        candidate, _ = matched_edit(
            task, parent["object"], raw, seed_for({"seed": ids[i]}, "matched-edit")
        )
        row = observe(
            candidate,
            repairs[i],
            stage="screen",
            recipe="random_edit",
            origin=dict(
                corruption_details(task, sampler, radius),
                parent_key=parent["key"],
                parent_score=parent["score"],
                radius=radius,
                arm="random_edit",
                seed=ids[i],
                sibling=i,
                **origin,
            ),
        )
        edits.append((candidate, row))
    return {"learned": learned, "zero_field": zero, "random_edit": edits}


def _cell(
    policy,
    task,
    blob,
    sampler,
    parents,
    radius,
    children,
    known,
    seed,
    observe,
    remaining,
    checkpoint,
):
    arms = ("learned", "zero_field", "random_edit")
    groups = {a: [] for a in arms}
    distances = Counter()
    for i, parent in enumerate(parents):
        draws = _paired(
            policy,
            task,
            blob,
            sampler,
            parent,
            radius,
            children,
            seed_for({"seed": seed}, "sweep", i),
            observe,
            remaining,
            phase="radius_sweep",
            group=i,
            checkpoint=checkpoint,
        )
        for arm, batch in draws.items():
            groups[arm].append((parent, [r for _, r in batch]))
            distances[arm] += sum(
                _distance(task, parent["object"], raw) for raw, _ in batch
            )
    metrics = {a: arm_metrics(g, known) for a, g in groups.items()}
    for arm, m in metrics.items():
        m["mean_edit_size"] = distances[arm] / m["draws"]
    return dict(corruption_details(task, sampler, radius), radius=radius, checkpoint=checkpoint, arms=metrics)


def _probe(
    policy,
    task,
    blob,
    sampler,
    parents,
    radius,
    size,
    seed,
    observe,
    remaining,
    checkpoint,
    invalid,
):
    differences = 0
    gain = 0.0
    copied = 0
    keys = {r["key"] for r in parents}
    for i in range(size):
        parent = parents[i % len(parents)]
        rows = _paired(
            policy,
            task,
            blob,
            sampler,
            parent,
            radius,
            1,
            seed_for({"seed": seed}, "probe", i),
            observe,
            remaining,
            phase="small_probe",
            group=i,
            checkpoint=checkpoint,
        )
        learned, zero, edited = (
            rows[a][0] for a in ("learned", "zero_field", "random_edit")
        )
        differences += int(_changed(task, learned, zero))
        scores = [
            score_value(r["score"] if r["valid"] and not r.get("sealed") else invalid)
            for _, r in (learned, zero, edited)
        ]
        gain += float(scores[0] - (scores[1] + scores[2]) / 2)
        copied += learned[1]["key"] in keys
    return dict(
        draws=size,
        activity_fraction=differences / size,
        paired_mean_gain=gain / size,
        parent_population_copy_fraction=copied / size,
    )


def _resolution(
    policy,
    task,
    blob,
    sampler,
    parents,
    radius,
    count,
    seed,
    observe,
    remaining,
    p,
    invalid,
):
    scores = sorted(score_value(row["score"]) for row in parents)
    exact_integers = all(q.denominator == 1 for q in scores)
    cuts = sorted({scores[len(scores) * j // 20] for j in range(1, 20)})
    levels = [[], []]
    for start in range(0, count, 8):
        n = min(8, count - start)
        parent = parents[(start // 8) % len(parents)]
        ids = indexed_seeds(seed, "resolution", start, n)
        repairs = indexed_seeds(seed, "resolution-repair", start, n)
        for i, k in enumerate((1, 2)):
            sample = _draw(
                policy,
                task,
                blob,
                {**sampler, "steps": k * sampler["steps"]},
                parent,
                radius,
                ids,
                repairs,
                observe,
                remaining,
                "screen",
                ("resolution", "doubled")[i],
                phase="step_check",
            )
            for _, row in sample:
                score = score_value(
                    row["score"] if row["valid"] and not row.get("sealed") else invalid
                )
                levels[i].append(
                    score
                    if "resamples" in p or exact_integers
                    else bisect_right(cuts, score)
                )
    return resolution_decision(*levels, p, reference=scores, random_sampler=sampler["sampler"] == "categorical")


def _mean_reward(parents, keys):
    if not keys:
        return None
    total = sum(score_value(parents[key]["score"]) for key in keys)
    return _wire(Fraction(total, len(keys)))


def _one_child_panel(
    state,
    task,
    settings,
    rows,
    policy,
    observe,
    remaining,
    seed,
    sampler,
    blob,
    reference,
    calibration_seed,
):
    from agenticdd.marvin.capture_classes import Classes

    p = state["profile"]
    count = settings["draws"]
    parents = _archive(rows)
    selection = {}
    if "parent_sampling" in p:
        selection = dict(
            parent_sampling=p["parent_sampling"],
            parent_selection_seed=seed_for({"seed": seed}, "uniform-fitted-parents"),
            training_mean_reward=_mean_reward(parents, parents),
            parent_mean_reward=None,
        )
    runs = len({r["root"] for r in reference})
    reason = None
    if runs < p["reference_runs_min"]:
        reason = f"reference has {runs} runs; {p['reference_runs_min']} are required"
    elif len(reference) < p["elite_reference_min"]:
        reason = "reference is below the registered size"
    elif len(parents) < count:
        reason = (
            f"panel needs {count} distinct fitted parents; {len(parents)} are available"
        )
    if reason:
        return dict(
            **selection,
            complete=False,
            decision="inconclusive",
            passed=False,
            reason=reason,
            draws=0,
        )
    try:
        classes = Classes(task, p.get("packing_rms"))
    except ValueError as exc:
        return dict(
            **selection,
            complete=False,
            decision="inconclusive",
            passed=False,
            reason=str(exc),
            draws=0,
        )
    if selection:
        # Sorting by identity makes replay independent of score and source ordering.
        parent_seed = selection["parent_selection_seed"]
        keys = random.Random(parent_seed).sample(sorted(parents), count)
        selection["parent_mean_reward"] = _mean_reward(parents, keys)
        parent_origin = {"parent_selection_seed": parent_seed}
    else:
        # Previously opened campaigns replay their registered priority panel.
        selector = LaunchSelector(parents)
        keys = (selector.choose(unvisited=True) for _ in range(count))
        parent_origin = {}
    draws = []
    for i, key in enumerate(keys):
        parent = parents[key]
        parent["visits"] += 1
        [(raw, child)] = _draw(
            policy,
            task,
            blob,
            sampler,
            {**parent, "key": key},
            state["launch_recipe"]["radius"],
            indexed_seeds(seed, "formal", i, 1),
            indexed_seeds(seed, "formal-repair", i, 1),
            observe,
            remaining,
            "capture",
            "learned",
            phase="formal_panel",
            group=i,
            checkpoint=state["results"]["screen"]["selected_checkpoint"],
            revision=state["revision"],
            attempt=state.get("capture_attempts", 0),
            **parent_origin,
        )
        draws.append(
            dict(
                child,
                group=i,
                score=child["score"] if child["valid"] else state["invalid_reward"],
            )
        )
    classes.annotate(rows, draws)
    result = decide(reference, draws, set(), p, seed=calibration_seed)
    if classes.packing_rms is not None:
        result["packing_rms"] = classes.packing_rms
    return dict(result, **selection, class_rule=classes.name, children_per_parent=1)


def _capture(state, task, settings, rows, policy, observe, remaining, seed):
    recipe = state.get("launch_recipe") or {}
    screen = state["results"].get("screen", {})
    fit = _fit(state)
    sampler = screen.get("sampler", {})
    local_move_setting(state, sampler)
    corruption_setting(state, sampler, task)
    if (
        not fit.get("complete")
        or not screen_ready(state, screen)
        or screen.get("source_fit_checkpoint") != fit["checkpoint"]
        or recipe != {**sampler, "radius": screen.get("probe_radius")}
    ):
        raise ValueError(
            "capture requires a floor-qualified fit, active paired probe and step check at the current recipe"
        )
    p = state["profile"]
    reference = state["results"]["acquire"].get("elite_reference", [])
    if "resamples" not in p and (
        len(reference) < p["elite_reference_min"]
        or len({r["root"] for r in reference}) < 2
    ):
        raise ValueError(
            "elite_reference_min requires eligible observations from separate optimizer runs"
        )
    training_keys = {row["key"] for row in rows}
    reference_digest = digest([(r["root"], r["key"], r["score"]) for r in reference])
    calibration_seed = seed_for(
        {"seed": state["seed"]}, "v6-reference-calibration", reference_digest
    )
    checkpoint = screen["selected_checkpoint"]
    blob = field.load(state["root"], checkpoint)
    if "capture" in state["contract"]:
        from agenticdd.marvin import capture_panel

        decision = capture_panel.evaluate(
            state, task, settings, rows, policy, observe, remaining, seed,
            sampler, blob, reference, calibration_seed,
        )
    elif "resamples" in p:
        decision = _one_child_panel(
            state,
            task,
            settings,
            rows,
            policy,
            observe,
            remaining,
            seed,
            sampler,
            blob,
            reference,
            calibration_seed,
        )
    else:
        draws = []
        target = settings["draws"]
        planned = math.ceil(target / p["children"])
        decision = None
        # Each replicate samples the same frozen launch distribution that starts live FlowTTD.
        # Reset visits and best-child feedback at each independent launch.
        for i in range(planned):
            if i % p["groups"] == 0:
                archive = _archive(rows)
                selector = LaunchSelector(archive)
            key = selector.choose()
            entry = archive[key]
            entry["visits"] += 1
            parent = {**entry, "key": key}
            n = min(p["children"], target - len(draws))
            ids = indexed_seeds(seed, "formal", len(draws), n)
            repairs = indexed_seeds(seed, "formal-repair", len(draws), n)
            batch = _draw(
                policy,
                task,
                blob,
                sampler,
                parent,
                recipe["radius"],
                ids,
                repairs,
                observe,
                remaining,
                "capture",
                "learned",
                phase="formal_panel",
                group=i,
                checkpoint=checkpoint,
                revision=state["revision"],
                attempt=state.get("capture_attempts", 0),
            )
            update_best(entry, [r for _, r in batch])
            draws.extend(
                dict(
                    r,
                    launch_reset=i // p["groups"],
                    score=r["score"] if r["valid"] else state["invalid_reward"],
                )
                for _, r in batch
            )
            # Once the full panel cannot satisfy a hard guard, further draws add no route to a pass.
            invalid = sum(not r["valid"] for r in draws)
            copies = sum(r["valid"] and r["key"] in training_keys for r in draws)
            possible_classes = (
                len({r["key"] for r in draws if r["valid"]}) + target - len(draws)
            )
            if (
                invalid > target * (1 - p["validity_min"]) + 1e-10
                or copies > target * p["copy_fraction_max"]
                or possible_classes < target * p["distinct_class_fraction_min"]
            ):
                decision = dict(
                    complete=True,
                    decision="fail",
                    passed=False,
                    reason="guard_futility",
                    draws=len(draws),
                    validity=1 - invalid / len(draws),
                    copy_fraction=copies / len(draws),
                    distinct_class_fraction=(possible_classes - target + len(draws))
                    / len(draws),
                    guards_passed=False,
                    sample_score_counts=dict(Counter(str(r["score"]) for r in draws)),
                )
                break
            if len(draws) >= p["panel_draws"] and (
                len(draws) == target or len(draws) == p["panel_draws"]
            ):
                decision = decide(
                    reference, draws, training_keys, p, seed=calibration_seed
                )
                if decision["passed"]:
                    break
        if decision is None:
            decision = decide(reference, draws, training_keys, p, seed=calibration_seed)
    launch = launcher(state, sampler, {**p, "radius": recipe["radius"]}, checkpoint)
    if "evidence" in decision:
        decision["evidence"].update(
            launch_digest=digest(launch), reference_digest=reference_digest,
            source_fit_checkpoint=fit["checkpoint"],
        )
        decision["panel_id"] = digest(decision["evidence"])
    return dict(
        **decision,
        **corruption_details(task, sampler, recipe["radius"]),
        fit_checkpoint=fit["checkpoint"],
        selected_checkpoint=checkpoint,
        source_fit_checkpoint=fit["checkpoint"],
        launch_digest=digest(launch),
        reference_digest=reference_digest,
        calibration_seed=calibration_seed,
        recipe=recipe,
    )


def evaluate(action, state, task, settings, observe, remaining, seed):
    fit = _fit(state)
    if not fit.get("complete") or not fit.get("checkpoint"):
        raise ValueError("fit passes must finish before sampling")
    rows = fitted_rows(state)
    policy = field.Policy(state["device"])
    if action == "capture":
        return _capture(state, task, settings, rows, policy, observe, remaining, seed)
    sampler = {k: settings[k] for k in ("sampler", "steps", "constraints")}
    sampler.update(local_move_setting(state, settings))
    sampler.update(corruption_setting(state, settings, task))
    p = state["profile"]
    if len(rows) < settings["parents"]:
        raise ValueError("radius sweep needs distinct fitted parents")
    ordered = random.Random(seed).sample(rows, len(rows))
    parents = ordered[: settings["parents"]]
    known = {r["key"] for r in [*rows, *state.get("eligible_rows", [])]}
    cells = []
    probes = []
    for candidate in fit["selection_candidates"]:
        key = candidate["checkpoint"]
        blob = field.load(state["root"], key)
        subset = [
            _cell(
                policy,
                task,
                blob,
                sampler,
                parents,
                r,
                settings["children"],
                known,
                seed,
                observe,
                remaining,
                key,
            )
            for r in settings["radius_grid"]
        ]
        cells.extend(subset)
    rate = "novel_best_child_at_least_parent"
    for candidate in fit["selection_candidates"]:
        key = candidate["checkpoint"]
        blob = field.load(state["root"], key)
        subset = [cell for cell in cells if cell["checkpoint"] == key]
        best = min(subset, key=lambda c: (-c["arms"]["learned"][rate], c["radius"]))
        probe_radius = (
            settings["radius"] if settings["radius"] is not None else best["radius"]
        )
        probe = _probe(
            policy,
            task,
            blob,
            sampler,
            ordered,
            probe_radius,
            settings["draws"],
            seed,
            observe,
            remaining,
            key,
            state["invalid_reward"],
        )
        probes.append(
            dict(
                checkpoint=key,
                radius=probe_radius,
                selected_radius=best["radius"],
                **probe,
            )
        )
    selected = max(probes, key=lambda row: row["paired_mean_gain"])
    key = selected["checkpoint"]
    radius = selected["radius"]
    blob = field.load(state["root"], key)
    resolution = _resolution(
        policy,
        task,
        blob,
        sampler,
        ordered,
        radius,
        settings["resolution_draws"],
        seed,
        observe,
        remaining,
        p,
        state["invalid_reward"],
    )
    cell = next(c for c in cells if c["checkpoint"] == key and c["radius"] == radius)
    rate = "novel_best_child_at_least_parent"
    learned = cell["arms"]["learned"][rate]
    plausible = (
        selected["activity_fraction"] >= p["activity_fraction"]
        and learned > 0
        and learned
        >= max(cell["arms"][arm][rate] for arm in ("zero_field", "random_edit"))
    )
    return dict(
        complete=True,
        fit_checkpoint=fit["checkpoint"],
        source_fit_checkpoint=fit["checkpoint"],
        selected_checkpoint=key,
        draws=settings["draws"],
        probe_radius=radius,
        sampler=sampler,
        **corruption_details(task, sampler, radius),
        resolution_pass=resolution["passed"],
        resolution=resolution,
        plausible=plausible,
        activity_fraction=selected["activity_fraction"],
        small_probes=probes,
        radius_sweep=dict(
            cells=cells,
            grid=settings["radius_grid"],
            selected_radius=selected["selected_radius"],
            criterion=rate,
        ),
        launch_settings={
            "radius": radius,
            "groups": p["groups"],
            "children": p["children"],
        },
    )
