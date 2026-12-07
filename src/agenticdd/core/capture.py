"""Finite-support batch improvement and distributional capture with open end bins."""

from bisect import bisect_right
from fractions import Fraction
import math

from agenticdd import capture_statistics, record_capture
from agenticdd.contract import score_value


def wire(value):
    return int(value) if value.denominator == 1 else str(value)


def empirical_best(scores, k):
    lo, hi = min(scores), max(scores)
    if lo == hi:
        return wire(lo)
    gap = record_capture._log_gap(scores, (lo, hi), k)
    return record_capture._report_score(record_capture._unit_expected(gap), (lo, hi))


def bin_index(plan, value):
    edges = list(map(score_value, plan["histogram_edges"]))
    if "training_range" in plan:
        lo, hi = map(score_value, plan["training_range"])
        if value < lo:
            return 0
        if value > hi:
            return len(edges) + 2
        return 1 + bisect_right(edges, value)
    return bisect_right(edges, value)


def capture_plan(state, training, n):
    values = sorted(score_value(r["score"]) for r in training)
    if not values:
        raise ValueError("A capture reference must contain fitted rows")
    p = state["profile"]
    k = p["children"]
    config = dict(
        margin=p.get("capture_margin", 0.12),
        alpha=0.05,
        min_valid_rate=0.90,
        max_copy_rate=0.20,
        interim_every=min(128, n),
    )
    kind = state["contract"].get("score", {}).get("kind", "best_score")
    if kind not in ("best_score", "first_witness", "new_classes"):
        raise ValueError("Unknown discovery capture objective")
    support = state.get("reward_bounds")
    record = kind == "best_score" and support is not None
    if record:
        lo = min(score_value(support[0]), score_value(state["invalid_reward"]))
        hi = score_value(support[1])
    else:
        lo, hi = values[0], values[-1]
    edges = sorted(
        {values[min(len(values) - 1, len(values) * i // 10)] for i in range(1, 10)} - {lo, hi}
    )
    if record:
        if not edges:
            edges = [Fraction(lo + hi, 2)]
        config.update(
            best_of_k=k, score_bounds=[wire(lo), wire(hi)], histogram_edges=list(map(wire, edges))
        )
    # The existing first-witness and class pathways register validity, copying
    # and class diversity. For unbounded record scores reuse their binomial
    # guards; the histogram test below replaces the historical tail checks.
    guard_kind = kind if record or kind != "best_score" else "first_witness"
    contract = dict(
        capture_policy=config,
        invalid_reward=state["invalid_reward"],
        terminal_utility={"kind": guard_kind},
        discovery_protocol=3,
        capture_trials=n,
        source_tolerance=config["margin"],
        quality_bar=state["contract"]["target"],
    )
    attempt = state.get("capture_attempts", 0)
    if (state.get("pending") or {}).get("action") != "capture":
        attempt += 1
    plan = capture_statistics.plan(contract, training, max(1, attempt), 1)
    if record:
        return plan
    if kind == "best_score":
        plan["thresholds"] = []
    plan.update(
        histogram_only=True,
        best_of_k=k,
        invalid_reward=state["invalid_reward"],
        training_range=[wire(lo), wire(hi)],
        histogram_edges=list(map(wire, edges)),
        training_expected_best=empirical_best(values, k),
    )
    counts = [0] * (len(edges) + 3)
    for value in values:
        counts[bin_index(plan, value)] += 1
    plan["training_bin_counts"] = counts
    # Guard tests and TV each receive a share of the same campaign allowance.
    plan["alpha_at_interim"] *= 0.5
    allowance = plan["alpha_at_interim"]
    needed = math.ceil(
        record_capture._tv_log_factor(len(counts), allowance) / (2 * plan["margin"] ** 2)
    )
    if kind == "best_score":
        guards = [
            capture_statistics._minimum_perfect_draws(threshold, allowance)
            for threshold in (plan["min_valid_rate"], 1 - plan["max_copy_rate"])
        ]
        floor = max(guards) if None not in guards else None
    else:
        floor = plan["minimum_possible_trials"]
    plan["minimum_possible_trials"] = max(needed, floor) if floor is not None else None
    plan["can_pass_at_declared_trials"] = floor is not None and n >= max(needed, floor)
    return plan


def evaluate_plan(plan, training, draws):
    decision = capture_statistics.evaluate(plan, training, draws)
    if not plan.get("histogram_only"):
        return decision
    source = plan["training_bin_counts"]
    counts = [0] * len(source)
    for row in draws:
        value = score_value(row["score"] if row["valid"] else plan["invalid_reward"])
        counts[bin_index(plan, value)] += 1
    n = len(draws)
    tv = float(
        sum(abs(Fraction(x, n) - Fraction(y, sum(source))) for x, y in zip(counts, source)) / 2
    )
    radius = math.sqrt(
        record_capture._tv_log_factor(len(counts), plan["alpha_at_interim"]) / (2 * n)
    )
    lower, upper = max(0.0, tv - radius), min(1.0, tv + radius)
    result = (
        "pass" if upper <= plan["margin"] else "fail" if lower > plan["margin"] else "inconclusive"
    )
    hist = dict(
        passed=result == "pass",
        disposition=result,
        empirical_tv=tv,
        lower=lower,
        upper=upper,
        observed_bin_counts=counts,
    )
    statuses = {decision["disposition"], result}
    disposition = (
        "fail" if "fail" in statuses else "pass" if statuses == {"pass"} else "inconclusive"
    )
    return {
        **decision,
        "passed": disposition == "pass",
        "disposition": disposition,
        "record_check": {"histogram": hist, "best_of_k": None, "disposition": result},
    }
