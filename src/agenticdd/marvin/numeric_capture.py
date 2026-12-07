"""Reward-only capture against independent elite optimizer runs."""

from collections import Counter, defaultdict
import math

import numpy as np
from scipy.linalg import helmert
from scipy.stats import chi2

from agenticdd.contract import score_value


def _wire(value):
    return int(value) if value.denominator == 1 else str(value)


def _binned_panel(reference_rows, sample_rows, minimum, seed):
    """Merge shared reward bins by expected counts, with a run bootstrap for the reference."""
    reference = [score_value(r["score"]) for r in reference_rows]
    sample = [score_value(r["score"]) for r in sample_rows]
    ref_counts, sample_counts = Counter(reference), Counter(sample)
    levels = sorted(ref_counts.keys() | sample_counts.keys())
    if not all(v.denominator == 1 for v in levels):
        # Quantile boundaries set on reference data, with tails on shared support.
        order = sorted(reference)
        bins = min(40, max(1, int(math.sqrt(len(order)))))
        boundaries = sorted(
            {order[min(len(order) - 1, i * len(order) // bins)] for i in range(1, bins)}
            | {levels[-1]}
        )
    else:
        boundaries = levels
    upper = []
    count = i = 0
    for boundary in boundaries:
        while i < len(levels) and levels[i] <= boundary:
            count += ref_counts[levels[i]]
            i += 1
        if count * min(1, len(sample) / len(reference)) >= minimum:
            upper.append(boundary)
            count = 0
    if not upper:
        upper = [levels[-1]]
    else:
        upper[-1] = (
            levels[-1]
            if count * min(1, len(sample) / len(reference)) < minimum
            else upper[-1]
        )
    from bisect import bisect_left

    groups = defaultdict(lambda: np.zeros(len(upper), dtype=np.int64))
    for row, value in zip(reference_rows, reference):
        groups[row["root"]][bisect_left(upper, value)] += 1
    counts = np.stack(list(groups.values()))
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(
        len(counts), np.full(len(counts), 1 / len(counts)), size=256
    )
    resampled = multiplicities @ counts
    boot_fractions = resampled / resampled.sum(axis=1, keepdims=True)
    ref_sigma = boot_fractions.std(axis=0, ddof=1)
    sample_bins = [bisect_left(upper, value) for value in sample]
    observed = np.bincount(sample_bins, minlength=len(upper))
    table = []
    for i, (ref, obs) in enumerate(zip(counts.sum(axis=0), observed)):
        pr, ps = ref / len(reference), obs / len(sample)
        sample_sigma = math.sqrt(obs) / len(sample)
        sigma = math.hypot(ref_sigma[i], sample_sigma)
        # A nonzero difference with zero estimated variance is a failed pull.
        pull = (ps - pr) / sigma if sigma else (None if pr != ps else 0.0)
        lower = levels[0] if not i else levels[bisect_left(levels, upper[i - 1]) + 1]
        table.append(
            dict(
                lower=_wire(lower),
                upper=_wire(upper[i]),
                reference_count=int(ref),
                sample_count=int(obs),
                reference_fraction=float(pr),
                sample_fraction=float(ps),
                reference_sigma=float(ref_sigma[i]),
                sample_sigma=sample_sigma,
                pull=pull,
            )
        )
    return table, boot_fractions, sample_bins


def bin_table(reference_rows, sample_rows, minimum=5, seed=0):
    if not reference_rows or not sample_rows:
        return []
    return _binned_panel(reference_rows, sample_rows, minimum, seed)[0]


def _joint_histogram(table, reference_bootstrap, bins, samples, policy):
    """Sum squared whitened shape contrasts; report the asymptotic threshold per look."""
    ref = np.array([r["reference_fraction"] for r in table])
    generated = np.array([r["sample_fraction"] for r in table])
    n, k = len(samples), len(table)
    alpha = policy["alpha"]
    clustered = "launch_reset" in samples[0]
    if any(("launch_reset" in row) != clustered for row in samples):
        raise ValueError("capture sample has inconsistent launch-reset identifiers")
    clusters = None
    if clustered:
        # The selector adapts within a launch. Treat the full independently
        # reset archive as one cluster, including its dependent sibling groups.
        clusters = defaultdict(lambda: np.zeros(k, dtype=int))
        for row, index in zip(samples, bins):
            clusters[row["launch_reset"]][index] += 1
    result = dict(
        rule=policy["rule"],
        alpha=alpha,
        calibration="asymptotic_per_panel",
        bins=k,
        degrees_of_freedom=0,
        statistic=None,
        critical_value=None,
        p_value=None,
        passed=False,
        sample_covariance="launch_reset" if clustered else "multinomial_under_null",
        sample_clusters=len(clusters) if clustered else None,
        reference_covariance="whole_optimizer_run_bootstrap",
    )
    if k == 1:
        return dict(
            result, status="one_bin_no_shape_contrast", statistic=0.0, passed=True
        )
    if clustered:
        if len(clusters) < 2:
            return dict(result, status="insufficient_independent_launches")
        counts = np.stack(list(clusters.values()))
        residuals = counts - counts.sum(axis=1, keepdims=True) * generated
        g = len(counts)
        covariance = residuals.T @ residuals * (g / (g - 1) / n**2)
    else:
        covariance = (np.diag(ref) - np.outer(ref, ref)) / n
    # Subtract one replicate first to keep exactly constant bootstrap columns zero.
    centered = reference_bootstrap - reference_bootstrap[0]
    centered -= centered.mean(axis=0)
    covariance += centered.T @ centered / (len(centered) - 1)
    contrasts = helmert(k)  # orthonormal rows spanning the sum-zero shape subspace
    values, axes = np.linalg.eigh(contrasts @ covariance @ contrasts.T)
    supported = values > np.finfo(float).eps * k * max(0.0, values[-1])
    residual = axes.T @ (contrasts @ (generated - ref))
    rank = int(supported.sum())
    result["degrees_of_freedom"] = rank
    if not rank or np.linalg.norm(residual[~supported]) > 64 * np.finfo(float).eps * k:
        return dict(result, status="unestimable_contrast")
    statistic = float(np.sum(residual[supported] ** 2 / values[supported]))
    cutoff = float(chi2.isf(alpha, rank))
    return dict(
        result,
        status="tested",
        statistic=statistic,
        critical_value=cutoff,
        p_value=float(chi2.sf(statistic, rank)),
        passed=statistic <= cutoff,
    )


def _mmd(reference, samples, seed):
    """Use one reference-fixed RBF bandwidth for the panel and all run-level split resamples."""
    roots = defaultdict(Counter)
    for row in reference:
        roots[row["root"]][score_value(row["score"])] += 1
    sample = Counter(score_value(row["score"]) for row in samples)
    support = sorted(set(sample).union(*(counts.keys() for counts in roots.values())))
    index = {x: i for i, x in enumerate(support)}
    counts = np.zeros((len(roots) + 1, len(support)))
    for i, hist in enumerate([*roots.values(), sample]):
        for key, n in hist.items():
            counts[i, index[key]] = n
    rng = np.random.default_rng(seed)
    origin = support[0]
    scale = support[-1] - origin or 1
    x = np.array([float((q - origin) / scale) for q in support])
    probabilities = counts[:-1].sum(axis=0) / counts[:-1].sum()
    ref_draw = x[rng.choice(len(x), size=384, p=probabilities)]
    distances = np.abs(ref_draw[:, None] - ref_draw)
    positive = distances[distances > 0]
    bandwidth = (
        float(np.median(positive))
        if len(positive)
        else 1.0 / float(scale)
        if scale > 1 and scale < 10**300
        else 1.0
    )
    bandwidth = max(bandwidth, np.finfo(float).tiny)
    # A run contributes its whole empirical measure. One Gram matrix of
    # run sums serves all bootstrap replicates, including unequal run lengths.
    gram = np.zeros((len(counts), len(counts)))
    for start in range(0, len(x), 256):
        with np.errstate(over="ignore"):
            k = np.exp(-0.5 * ((x[start : start + 256, None] - x) / bandwidth) ** 2)
        gram += (counts[:, start : start + 256] @ k) @ counts.T
    sizes = counts.sum(axis=1)

    def distance(a, b):
        weights = a / (a @ sizes) - b / (b @ sizes)
        return math.sqrt(max(0.0, float(weights @ gram @ weights)))

    n = len(roots)
    ref = np.ones(n + 1)
    ref[-1] = 0
    generated = np.zeros(n + 1)
    generated[-1] = 1
    observed = distance(ref, generated)
    baseline = []
    for _ in range(128):
        order = rng.permutation(n)
        halves = np.array_split(order, 2)
        draws = [
            np.bincount(rng.choice(h, len(h), replace=True), minlength=n + 1)
            for h in halves
        ]
        baseline.append(distance(*draws))
    return observed, float(np.median(baseline))


def upper_tail_dominates(reference, samples):
    ref = Counter(score_value(row["score"]) for row in reference)
    sample = Counter(score_value(row["score"]) for row in samples)
    nr = ns = 0
    for q in sorted(ref.keys() | sample.keys(), reverse=True):
        ns += sample[q]
        nr += ref[q]
        if ns * len(reference) < nr * len(samples):
            return False
    return True


def _resampled(reference, samples, training_keys, p, seed):
    from agenticdd.marvin import capture_decide

    n = len(samples)
    if n < p["panel_draws"] or len(reference) < p["elite_reference_min"]:
        return dict(
            complete=False,
            decision="inconclusive",
            passed=False,
            draws=n,
            reason="panel or held-out reference is below its registered size",
        )
    result = capture_decide.decide(reference, samples, p, seed=seed)
    if result["decision"] == "inconclusive":
        return dict(result, draws=n)
    valid = [s for s in samples if s.get("valid")]
    validity = len(valid) / n
    keys = [s.get("capture_class", s["key"]) for s in valid]
    copied = (
        sum(r.get("training_copy", key in training_keys) for r, key in zip(valid, keys))
        / n
    )
    distinct = len(set(keys)) / n
    guards = (
        validity >= p["validity_min"]
        and copied <= p["copy_fraction_max"]
        and distinct >= p["distinct_class_fraction_min"]
    )
    result.update(
        score_decision=result["decision"],
        alpha=p["alpha"],
        resamples=p["resamples"],
        minimum_expected_count=min(result["reference_fraction"]) * n,
        validity=validity,
        copy_fraction=copied,
        distinct_class_fraction=distinct,
        guards_passed=guards,
    )
    if not guards:
        result.update(decision="fail", passed=False, reason="class_or_validity_guard")

    # Keep inclusive, exact reward limits in the report. Assign bins with the
    # same projection and semi-open boundaries used by the registered decision.
    cuts = result["bin_edges"]
    limits = [[] for _ in range(len(cuts) + 1)]
    for population in (reference, samples):
        values = [score_value(r["score"]) for r in population]
        indices = np.searchsorted(cuts, np.asarray(values, dtype=float), side="right")
        for idx, value in zip(indices, values):
            limits[idx].append(value)
    result["bin_pulls"] = [
        dict(
            lower=_wire(min(values)),
            upper=_wire(max(values)),
            reference_count=round(result["reference_fraction"][i] * len(reference)),
            sample_count=round(result["sample_fraction"][i] * n),
            reference_fraction=result["reference_fraction"][i],
            sample_fraction=result["sample_fraction"][i],
            reference_sigma=result["reference_sigma"][i],
            sample_sigma=result["sample_sigma"][i],
            pull=result["pulls"][i],
        )
        for i, values in enumerate(limits)
    ]
    result["sample_score_counts"] = dict(Counter(str(row["score"]) for row in samples))
    return result


def decide(reference, samples, training_keys, p, *, seed):
    if "resamples" in p:
        return _resampled(reference, samples, training_keys, p, seed)
    n = len(samples)
    if (
        n < p["panel_draws"]
        or len(reference) < p["elite_reference_min"]
        or len({r["root"] for r in reference}) < 2
    ):
        return dict(complete=False, decision="inconclusive", passed=False, draws=n)
    valid = [s for s in samples if s.get("valid")]
    validity = len(valid) / n
    distinct = len({r["key"] for r in valid}) / n
    copied = sum(r["key"] in training_keys for r in valid) / n
    guards = (
        validity >= p["validity_min"]
        and copied <= p["copy_fraction_max"]
        and distinct >= p["distinct_class_fraction_min"]
    )
    table, bootstrap, bins = _binned_panel(
        reference, samples, p["bin_expected_count_min"], seed
    )
    if "histogram_test" in p:
        joint = _joint_histogram(table, bootstrap, bins, samples, p["histogram_test"])
        histogram_ok = joint["passed"]
        evidence = {"histogram_test": joint}
    else:
        histogram_ok = all(
            row["pull"] is not None and abs(row["pull"]) <= p["pull_bound"]
            for row in table
        )
        evidence = {"pulls_within": histogram_ok}
    mmd, baseline = _mmd(reference, samples, seed)
    margin = p["mmd_multiplier"] * baseline
    within = histogram_ok and mmd <= margin + 1e-12
    better = upper_tail_dominates(reference, samples)
    decision = "fail"
    if guards:
        if within:
            decision = "pass"
        elif better:
            decision = "pass_shift_reported"
        elif mmd <= margin + 1e-12 and evidence.get("histogram_test", {}).get(
            "status"
        ) in ("unestimable_contrast", "insufficient_independent_launches"):
            decision = "inconclusive"
    return dict(
        complete=True,
        decision=decision,
        passed=decision in ("pass", "pass_shift_reported"),
        draws=n,
        mmd=mmd,
        reference_split_mmd=baseline,
        mmd_margin=margin,
        reference_split_summary="median of 128 run-split and within-half run-bootstrap MMD values",
        bin_pulls=table,
        **evidence,
        upper_tail_dominance=better,
        validity=validity,
        copy_fraction=copied,
        distinct_class_fraction=distinct,
        guards_passed=guards,
        sample_score_counts=dict(Counter(str(row["score"]) for row in samples)),
    )
