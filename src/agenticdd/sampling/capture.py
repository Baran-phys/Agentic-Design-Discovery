"""Simultaneous inference on independent resets of an adaptive sibling search.

Each input observation is a complete first live iteration. No bound treats its
parents or siblings as independent. The finite-look and across-attempt budgets
are fixed before seeing the first confirmation outcome.
"""

from bisect import bisect_right
from collections import Counter
import math

import numpy as np
from scipy.special import xlogy
from scipy.optimize import brentq

from agenticdd.contract import score_value


def make_plan(state, fitted, known):
    scores = sorted(score_value(row["score"]) for row in fitted)
    if not scores:
        raise ValueError("A frozen fitted population is required")
    thresholds = {
        scores[(len(scores) * n - 1) // d] for n, d in ((1, 2), (3, 4), (9, 10))
    }
    kind = state["contract"]["score"].get("kind", "best_score")
    target = score_value(state["contract"]["target"])
    tails = sorted(thresholds) if kind != "best_score" else []
    if kind == "new_classes":
        tails = sorted({max(t, target) for t in tails} | {target})
    invalid = score_value(state["invalid_reward"])
    limits = state.get("reward_bounds")
    edges = sorted({scores[(len(scores) - 1) * j // 10] for j in range(11)})
    # Open end bins distinguish below the training minimum and above its maximum.
    return dict(
        edges=edges,
        bins=len(edges) + 2,
        kind=kind,
        quality_bar=target,
        range=(min(invalid, score_value(limits[0])), score_value(limits[1]))
        if limits
        else None,
        known=frozenset(known),
        fitted=frozenset(r["key"] for r in fitted),
        invalid=invalid,
        tails=tails,
        margin=state["profile"].get("capture_margin", 0.12),
    )


def bin_number(plan, score):
    edges = plan["edges"]
    return len(edges) + 1 if score > edges[-1] else bisect_right(edges, score)


def public(row):
    return bool(row["valid"] and not row.get("sealed"))


def usable_score(plan, row, parent_key):
    return (
        score_value(row["score"])
        if public(row) and row["key"] != parent_key
        else plan["invalid"]
    )


def _success(plan, parent, rows):
    valid = [r for r in rows if public(r)]
    if not valid:
        return False
    top = max(score_value(r["score"]) for r in valid)
    return top >= score_value(parent["score"]) and any(
        score_value(r["score"]) == top
        and r["key"] != parent["key"]
        and r["key"] not in plan["known"]
        for r in valid
    )


def summarize_iteration(plan, groups):
    if not groups:
        raise ValueError("Empty replicate")
    count = len(groups[0]["learned"])
    if count == 0:
        raise ValueError("Empty sibling group")
    metrics = Counter()
    histogram = np.zeros(plan["bins"])
    tails = np.zeros(len(plan["tails"]))
    distinct = set()
    for group in groups:
        parent = group["parent"]
        key, score = parent["key"], score_value(parent["score"])
        learned = group["learned"]
        if any(
            len(group[name]) != count for name in ("learned", "zero", "random_edit")
        ):
            raise ValueError("Incomplete matched sibling group")
        rewards = [usable_score(plan, r, key) for r in learned]
        if plan["range"]:
            lo, hi = plan["range"]
            if min(score, min(rewards)) < lo or max(score, max(rewards)) > hi:
                raise ValueError("Verified reward outside the registered support")
        for r, reward in zip(learned, rewards):
            histogram[bin_number(plan, reward)] += 1 / count
            metrics["valid"] += public(r) / count
            metrics["copy"] += bool(public(r) and r["key"] in plan["fitted"]) / count
            metrics["own_copy"] += bool(public(r) and r["key"] == key) / count
            metrics["raw_own_copy"] += (
                bool(r.get("raw_valid") and r.get("raw_key") == key) / count
            )
            metrics["raw_valid"] += bool(r.get("raw_valid")) / count
            if (
                public(r)
                and reward >= plan["quality_bar"]
                and r["key"] not in plan["known"]
            ):
                distinct.add(r["key"])
        histogram[bin_number(plan, score)] -= 1
        for i, t in enumerate(plan["tails"]):
            tails[i] += sum(r >= t for r in rewards) / count - int(score >= t)
        metrics["gain"] += float(max(rewards) - score)
        metrics["learned_success"] += _success(plan, parent, learned)
        metrics["random_success"] += _success(plan, parent, group["random_edit"])
        metrics["parent_best_of_k"] += float(score)
        metrics["learned_best_of_k"] += float(max(rewards))
        metrics["zero_best_of_k"] += float(
            max(usable_score(plan, r, key) for r in group["zero"])
        )
    n = len(groups)
    return {
        **{k: v / n for k, v in metrics.items()},
        "paired_difference": (metrics["learned_success"] - metrics["random_success"])
        / n,
        "histogram": (histogram / n).tolist(),
        "tails": (tails / n).tolist(),
        "at_bar_new": sorted(distinct),
    }


def looks_at(n):
    if n < 1:
        raise ValueError("Schedule requires at least one complete replicate")
    return sorted({min(n, 4 * (2**j)) for j in range(n.bit_length() + 1)} | {n})


def allowance(plan, attempt, looks):
    if attempt < 1 or looks < 1:
        raise ValueError("Invalid error-spending index")
    # 1/[a(a+1)] sums to one over every possible adaptive attempt.
    components = plan["bins"] + len(plan["tails"]) + 6
    return 0.04 / (attempt * (attempt + 1) * looks * components)


def _interval(mean, variance, n, low, high, alpha):
    """Intersection of KL-Chernoff and empirical Bernstein bounds for bounded means."""
    span = high - low
    if n < 1 or not 0 < alpha < 1 or span <= 0:
        raise ValueError("Invalid confidence interval parameters")
    value = min(1.0, max(0.0, (mean - low) / span))
    threshold = math.log(4 / alpha) / n

    def objective(q):
        return (
            xlogy(value, value / q)
            + xlogy(1 - value, (1 - value) / (1 - q))
            - threshold
        )

    if value == 0:
        a, b = 0.0, -math.expm1(-threshold)
    elif value == 1:
        a, b = math.exp(-threshold), 1.0
    else:
        tiny, large = np.finfo(float).tiny, np.nextafter(1.0, 0.0)
        a = (
            brentq(objective, tiny, value)
            if value > tiny and objective(tiny) > 0
            else 0.0
        )
        b = (
            brentq(objective, value, large)
            if value < large and objective(large) > 0
            else 1.0
        )
    # Maurer–Pontil empirical Bernstein at each fixed look. Reserve alpha/2
    # for the KL interval above and split each method over two tails.
    if n > 1:
        log = math.log(8 / alpha)
        width = math.sqrt(max(0, 2 * variance * log / n)) / span + 7 * log / (
            3 * (n - 1)
        )
        a, b = max(a, value - width), min(b, value + width)
    return {
        "estimate": float(mean),
        "lower": max(low, low + a * span),
        "upper": min(high, low + b * span),
    }


def _ci(data, lower, upper, alpha):
    values = np.asarray(data, dtype=float)
    return _interval(
        float(values.mean()),
        float(values.var(ddof=1)) if len(values) > 1 else 0.0,
        len(values),
        lower,
        upper,
        alpha,
    )


def decide(plan, observations, *, attempt, looks):
    alpha = allowance(plan, attempt, looks)

    def series(name, low, high):
        return _ci([v[name] for v in observations], low, high, alpha)

    valid, copy = series("valid", 0.0, 1.0), series("copy", 0.0, 1.0)
    guards = dict(
        valid={**valid, "passed": valid["lower"] >= 0.90},
        copy={**copy, "passed": copy["upper"] <= 0.20},
    )
    tails = [_ci(v, -1.0, 1.0, alpha) for v in zip(*(o["tails"] for o in observations))]
    for threshold, interval in zip(plan["tails"], tails):
        guards["tail_" + str(threshold)] = {
            **interval,
            "passed": interval["lower"] >= -plan["margin"],
        }
    if plan["kind"] == "new_classes":
        novel = set().union(*(o["at_bar_new"] for o in observations))
        guards["distinct_classes"] = {
            "observed": len(novel),
            "required": 2,
            "passed": len(novel) >= 2,
        }
    bins = [
        _ci(v, -1.0, 1.0, alpha) for v in zip(*(o["histogram"] for o in observations))
    ]
    tv = sum(abs(x["estimate"]) for x in bins) / 2
    tv_up = min(1.0, sum(max(abs(x["lower"]), abs(x["upper"])) for x in bins) / 2)
    tv_low = min(1.0, sum(max(0.0, x["lower"], -x["upper"]) for x in bins) / 2)
    learn, random, diff = (
        series("learned_success", 0.0, 1.0),
        series("random_success", 0.0, 1.0),
        series("paired_difference", -1.0, 1.0),
    )
    routes = {
        "histogram": dict(
            estimate=tv,
            lower=tv_low,
            upper=tv_up,
            bins=bins,
            passed=tv_up <= plan["margin"],
        )
    }
    if plan["range"] and plan["kind"] == "best_score":
        span = float(plan["range"][1] - plan["range"][0])
        gain = series("gain", -span, span)
        routes["sibling_gain"] = {**gain, "passed": gain["lower"] > 0}
    routes["matched_random_edit"] = dict(
        learned_success=learn,
        random_success=random,
        paired_difference=diff,
        passed=learn["lower"] > 0 and diff["lower"] > 0,
    )
    admitted = [
        name
        for name, r in routes.items()
        if r["passed"] and all(g["passed"] for g in guards.values())
    ]
    futile = (
        valid["upper"] < 0.90
        or copy["lower"] > 0.20
        or any(t["upper"] < -plan["margin"] for t in tails)
        or (
            tv_low > plan["margin"]
            and routes.get("sibling_gain", {}).get("upper", 0) <= 0
            and diff["upper"] <= 0
        )
    )
    return dict(
        routes=routes,
        guards=guards,
        deciding_routes=admitted,
        passed=bool(admitted),
        disposition="pass" if admitted else "fail" if futile else "inconclusive",
        replicates=len(observations),
        component_alpha=alpha,
    )


def _prospective_power(plan, n, alpha, development):
    """Sufficient fixed-final-look power, with all earlier scheduled looks costed.

    Pinsker's inequality gives a conservative half-width for our KL intervals.
    For each prespecified true mean, bound the chance that its empirical mean
    misses the sufficient passing cutoff. Union bounding those failures costs
    no independence assumption between the route and the two guards. Early
    futility costs at most the simultaneous interval miscoverage probability.
    """
    factor = math.sqrt(math.log(4 / alpha) / (2 * n))
    scope = ["valid", "copy"]
    if plan["kind"] != "best_score":
        return {
            "development_replicates": len(development),
            "empirical_status": "unpriced",
            "reason": "The class and first-witness guards require contract-specific effect sizes",
            "scenarios": {},
        }
    # gap is the distance from the planning mean to the nearest rejecting
    # value of the *sample* mean after allowing for the confidence radius.
    inputs = {
        "valid": (0.98 - 0.90 - factor, 1.0, 1),
        "copy": (0.20 - 0.05 - factor, 1.0, 1),
        "learned_success": (0.30 - factor, 1.0, 1),
        "paired_difference": (0.15 - 2 * factor, 2.0, 1),
    }
    by_route = {
        "histogram": list(scope),
        "matched_random_edit": scope + ["learned_success", "paired_difference"],
    }
    for i in range(plan["bins"]):
        name = f"bin_{i}"
        inputs[name] = (2 * (plan["margin"] - 0.06) / plan["bins"] - 2 * factor, 2.0, 2)
        by_route["histogram"].append(name)
    if plan["range"]:
        span = float(plan["range"][1] - plan["range"][0])
        if span >= 2.0:
            inputs["gain"] = (2.0 - 2 * span * factor, 2 * span, 1)
            by_route["sibling_gain"] = scope + ["gain"]
    variances = {}
    if len(development) >= 20:
        for name in inputs:
            values = (
                [v["histogram"][int(name[4:])] for v in development]
                if name.startswith("bin_")
                else [v[name] for v in development]
            )
            variances[name] = float(np.var(values, ddof=1))
    out = {}
    for route, names in by_route.items():
        worst = []
        sensitivity = {1.0: [], 2.0: []}
        for name in names:
            gap, span, sides = inputs[name]
            bound = (
                1.0
                if gap <= 0
                else min(1.0, sides * math.exp(-2 * n * (gap / span) ** 2))
            )
            worst.append(bound)
            if variances:
                for multiple in sensitivity:
                    v = variances[name] * multiple
                    via_variance = 1.0 if gap <= 0 else sides * v / (v + n * gap**2)
                    sensitivity[multiple].append(min(bound, via_variance))
        # Familywise allowance of 0.04 also covers a declaration of futility
        # at an earlier look despite all plan means supporting this route.
        lower = max(0.0, 1.0 - sum(worst) - 0.04)
        out[route] = {
            "worst_case_power_lower": lower,
            "guaranteed_at_80_percent": lower >= 0.80,
            "variance_sensitivity_lower": {
                str(k): max(0.0, 1.0 - sum(v) - 0.04)
                for k, v in sensitivity.items()
                if v
            },
        }
    return {
        "development_replicates": len(development),
        "empirical_status": "variance_sensitivity_only" if variances else "unpriced",
        "method": "bounded-mean tail bounds and union over route plus guards; "
        "empirical sensitivity uses 1x and 2x measured whole-iteration variance when n>=20",
        "scenarios": out,
    }


def precision_quote(plan, *, draws, groups, children, attempt, development=()):
    each = groups * children
    if min(draws, groups, children) <= 0 or draws % each:
        raise ValueError(
            "Panel requires a positive whole number of independent launch replicates"
        )
    n = draws // each
    schedule = looks_at(n)
    alpha = allowance(plan, attempt, len(schedule))

    def interval(mean, low, high):
        # Worst-case bounded variance given the specified mean, including
        # finite-sample Bessel correction for the empirical Bernstein bound.
        var = (mean - low) * (high - mean) * n / max(1, n - 1)
        return _interval(mean, var, n, low, high, alpha)

    vals = {
        k: interval(value, 0.0, 1.0)
        for k, value in (
            ("valid", 0.98),
            ("copy", 0.05),
            ("learned_success", 0.30),
            ("random_success", 0.15),
        )
    }
    vals["paired_difference"] = interval(0.15, -1.0, 1.0)
    if plan["range"]:
        span = float(plan["range"][1] - plan["range"][0])
        if span >= 2:
            vals["gain_at_two_points"] = interval(2.0, -span, span)
    valid = interval(1.0, 0.0, 1.0)["lower"]
    copy = interval(0.0, 0.0, 1.0)["upper"]
    return dict(
        replicates=n,
        draws_per_arm=draws,
        groups=groups,
        children=children,
        total_verified_draws=3 * draws,
        attempt=attempt,
        looks=schedule,
        component_alpha=alpha,
        power=_prospective_power(plan, n, alpha, development),
        intervals_at_planning_values=vals,
        perfect_validity_lower=valid,
        zero_copies_upper=copy,
        can_pass=bool(valid >= 0.90 and copy <= 0.20),
        guard_precision_basis="bounded complete-iteration means; 0.30 vs 0.15 is a planning alternative",
    )
