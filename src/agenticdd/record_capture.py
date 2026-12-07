"""Simultaneous bounds for reward-histogram equivalence or a better batch maximum.

Conditional on the frozen checkpoint, draws are IID unconditional proposals
followed by the registered repair. The training histogram is a fixed finite
reference. For m fixed bins, TV is the largest probability discrepancy over
bin subsets. One-sided Hoeffding plus a union over the nontrivial subsets
bounds its estimation error. DKW bounds the whole reward CDF, which brackets
the expected maximum of k independent draws by integrating 1-F(x)**k over
the registered support. Neither estimator uses a held-out verification set.
"""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import math

from agenticdd.contract import integer, score_value


def validate(config, invalid_reward):
    integer(config["best_of_k"], "record batch size", 2)
    bounds = config["score_bounds"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Record capture requires two ordered score bounds")
    low, high = map(score_value, bounds)
    if low >= high or not low <= score_value(invalid_reward) <= high:
        raise ValueError("Invalid reward or score support for record capture")
    raw_edges = config["histogram_edges"]
    if not isinstance(raw_edges, list) or not raw_edges:
        raise ValueError("Record capture requires at least one frozen interior histogram edge")
    edges = [low, *map(score_value, raw_edges), high]
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Histogram edges must be strictly increasing inside the score support")


def _counts(scores, boundaries):
    counts = [0] * (len(boundaries) + 1)
    for score in scores:
        counts[bisect_right(boundaries, score)] += 1
    return counts


def _tv_log_factor(bins, alpha):
    # log((2**bins-2)/alpha), without constructing the bin-subset family.
    return bins * math.log(2) + math.log1p(-2.0 ** (1 - bins)) - math.log(alpha)


def _log_gap(scores, bounds, k, shift=0.0):
    """Log of E[upper - max] / span; None denotes an exactly zero gap.

    The normalized gap is the integral of F**k over normalized support.
    Working in log space distinguishes rare tails even when expected scores
    agree up to binary64 rounding near the upper endpoint.
    """
    low, high = bounds
    counts = Counter(scores)
    if min(counts) < low or max(counts) > high:
        raise ValueError("A verified score is outside the registered capture support")
    cumulative = 0
    left = low
    log_areas = []
    for right in sorted(set(counts) | {high}):
        cdf = min(1.0, cumulative / len(scores) + shift)
        if cdf > 0 and right > left:
            width = Fraction(right - left, high - low)
            log_width = math.log(width.numerator) - math.log(width.denominator)
            log_areas.append(log_width + k * math.log(cdf))
        cumulative += counts[right]
        left = right
    if not log_areas:
        return None
    peak = max(log_areas)
    return min(0.0, peak + math.log(math.fsum(math.exp(v - peak) for v in log_areas)))


def _smaller_gap(a, b):
    if b is None:
        return False
    if a is None:
        return True
    allowance = 16 * max(math.ulp(a), math.ulp(b), math.ulp(1.0))
    return a < b - allowance


def _unit_expected(log_gap):
    return 1.0 if log_gap is None else -math.expm1(log_gap)


def _report_score(normalized, bounds):
    low, high = bounds
    value = Fraction(low) + Fraction(normalized) * (high - low)
    if value.denominator == 1:
        return value.numerator
    # Return an exact score string when binary64 would collapse an offset
    # or overflow. All statistical decisions use normalized differences.
    if max(abs(low), abs(high)) > 2**53:
        return str(value)
    return float(value)


def registration(config, scores, invalid_reward):
    bounds = tuple(map(score_value, config["score_bounds"]))
    edges = tuple(map(score_value, config["histogram_edges"]))
    gap = _log_gap(scores, bounds, config["best_of_k"])
    reference = _unit_expected(gap)
    return dict(best_of_k=config["best_of_k"], score_bounds=config["score_bounds"],
                histogram_edges=config["histogram_edges"], invalid_reward=invalid_reward,
                sampling_law="iid_unconditional", training_bin_counts=_counts(scores, edges),
                training_best_of_k_unit=reference, training_log_gap=gap,
                training_expected_best=_report_score(reference, bounds))


def minimum_trials(record, tolerance, alpha):
    """Necessary sample count allowing an exact histogram match or perfect maxima."""
    bins = len(record["training_bin_counts"])
    histogram_min = None
    if tolerance == 1:
        histogram_min = 1
    elif tolerance > 0:
        factor = Fraction(_tv_log_factor(bins, alpha))
        histogram_min = math.ceil(factor / (2 * Fraction(tolerance) ** 2))
    utility_min = None
    gap = record["training_log_gap"]
    if gap is not None:
        max_radius = math.exp(gap / record["best_of_k"])
        # The improvement inequality is strict. This loose necessary bound
        # deliberately admits a borderline panel for ordinary evaluation.
        if max_radius:
            utility_min = max(1, math.floor(Fraction(math.log(2) - math.log(alpha))
                                            / (2 * Fraction(max_radius) ** 2)))
        else:
            utility_min = 1  # Underflow cannot justify excluding the registered panel.
    return min((x for x in (histogram_min, utility_min) if x is not None), default=None)


def evaluate(plan, draws, alpha):
    n = len(draws)
    bounds = tuple(map(score_value, plan["score_bounds"]))
    edges = tuple(map(score_value, plan["histogram_edges"]))
    scores = [score_value(r["score"] if r["valid"] else plan["invalid_reward"]) for r in draws]
    if min(scores) < bounds[0] or max(scores) > bounds[1]:
        # Preserve unexpected, independently verifiable mathematical witnesses.
        # The registered support assumption no longer supports either gate.
        return dict(disposition="inconclusive", reason="observed_score_outside_registered_support",
                    histogram=None, best_of_k=None, shortfall=n)
    counts = _counts(scores, edges)
    reference = plan["training_bin_counts"]
    tv = float(sum(abs(Fraction(a, n) - Fraction(b, sum(reference))) for a, b in zip(counts, reference)) / 2)
    radius = math.sqrt(_tv_log_factor(len(counts), alpha) / (2 * n))
    lo, hi = max(0.0, tv-radius), min(1.0, tv+radius)
    tv_status = "pass" if hi <= plan["margin"] else "fail" if lo > plan["margin"] else "inconclusive"
    histogram = dict(metric="total_variation", observed_bin_counts=counts, empirical_tv=tv,
                     lower=lo, upper=hi, disposition=tv_status, passed=tv_status == "pass",
                     tolerance=plan["margin"], error_allowance=alpha)
    k = plan["best_of_k"]
    eps = math.sqrt((math.log(2) - math.log(alpha)) / (2 * n))
    worst_gap = _log_gap(scores, bounds, k, eps)
    best_gap = _log_gap(scores, bounds, k, -eps)
    estimate = _unit_expected(_log_gap(scores, bounds, k))
    lower, upper = _unit_expected(worst_gap), _unit_expected(best_gap)
    target = plan["training_best_of_k_unit"]
    reference_gap = plan["training_log_gap"]
    if _smaller_gap(worst_gap, reference_gap):
        best_status = "pass"
    elif reference_gap is None or _smaller_gap(reference_gap, best_gap):
        best_status = "fail"
    else:
        best_status = "inconclusive"
    utility = dict(k=k, training_expected=plan["training_expected_best"],
                   estimated=_report_score(estimate, bounds), lower=_report_score(lower, bounds),
                   upper=_report_score(upper, bounds), disposition=best_status, passed=best_status == "pass",
                   error_allowance=alpha, unit_interval=[lower,upper])
    statuses = (tv_status, best_status)
    status = "pass" if "pass" in statuses else "fail" if statuses == ("fail","fail") else "inconclusive"
    # Comparable deficits in fractions of a probability or of the registered
    # score span. The OR takes the smaller deficit before combining with guards.
    deficit = min(hi-plan["margin"], target-lower)
    return dict(disposition=status, histogram=histogram, best_of_k=utility,
                shortfall=math.ceil(n*deficit))
