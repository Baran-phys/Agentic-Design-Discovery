"""Prototype capture decision for AgenticDD protocol 6 (review, 2026-12-06).

The flow is validated as a surrogate of the elite reward distribution, in the
way a fast simulation is validated in particle physics: a binned comparison
(pulls) and a kernel two-sample distance (MMD) on the reward, plus a one-sided
"not worse" check for the "or better" rule.

No asymptotic distribution is used. Every threshold comes from one null
resampling of the held-out reference:

    split the reference RUNS into two halves;
    one half plays the reference;
    from the other half draw a pseudo-panel with the panel's own structure
    (as many clusters as parent groups, as many draws per cluster as children,
    each cluster taken from one run).

A cluster of siblings is therefore matched by a cluster of run-mates.

Inputs
    reference: rows with "score" (int or rational string) and "root" (run id)
    samples:   rows with "score", "group" (parent-group id) and "valid"
    policy:    see DEFAULT_POLICY
"""

from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

DEFAULT_POLICY = dict(
    alpha=0.05,  # overall false-fail rate for a perfect model
    resamples=400,  # null resamples
    bins_max=12,  # bins of the pull table and of the binned statistic
    bin_expected_count_min=5,
    grid=256,  # reward grid for MMD and tail curves
    reference_runs_min=20,  # below this the decision is "inconclusive"
)


def _value(score):
    return float(Fraction(score)) if isinstance(score, str) else float(score)


def _edges(reference, n_panel, policy):
    """Shared bin edges: reference quantiles, merged to an expected panel count."""
    levels = np.unique(reference)
    k = int(
        min(
            policy["bins_max"],
            max(1, n_panel // (8 * policy["bin_expected_count_min"])),
        )
    )
    if len(levels) <= k:
        cuts = (levels[:-1] + levels[1:]) / 2
    else:
        cuts = np.unique(np.quantile(reference, np.arange(1, k) / k))
    # merge bins whose expected panel count is too small
    while len(cuts):
        frac = np.bincount(
            np.searchsorted(cuts, reference, side="right"), minlength=len(cuts) + 1
        ) / len(reference)
        low = int(np.argmin(frac))
        if frac[low] * n_panel >= policy["bin_expected_count_min"]:
            break
        cuts = np.delete(cuts, min(low, len(cuts) - 1))
    return cuts


def _fractions(values, cuts):
    return np.bincount(
        np.searchsorted(cuts, values, side="right"), minlength=len(cuts) + 1
    ) / len(values)


class _Kernel:
    """RBF kernel on a fixed reward grid; bandwidth = median reference distance."""

    def __init__(self, reference, grid):
        lo, hi = float(reference.min()), float(reference.max())
        span = (hi - lo) or 1.0
        self.lo, self.hi = lo - 0.25 * span, hi + 0.25 * span
        self.centres = np.linspace(self.lo, self.hi, grid)
        rng = np.random.default_rng(0)
        draw = rng.choice(reference, size=min(512, len(reference)), replace=False)
        d = np.abs(draw[:, None] - draw[None])
        positive = d[d > 0]
        h = float(np.median(positive)) if len(positive) else span
        self.gram = np.exp(
            -0.5 * ((self.centres[:, None] - self.centres[None]) / h) ** 2
        )
        self.n = grid

    def hist(self, values):
        idx = np.clip(
            np.rint((values - self.lo) / (self.hi - self.lo) * (self.n - 1)),
            0,
            self.n - 1,
        ).astype(int)
        return np.bincount(idx, minlength=self.n) / len(values)

    def mmd(self, a, b):
        w = a - b
        return math.sqrt(max(0.0, float(w @ self.gram @ w)))


def _tails(a, b):
    """Largest deficit and largest excess of panel b over reference a in upper-tail fraction."""
    sa, sb = np.cumsum(a[::-1])[::-1], np.cumsum(b[::-1])[::-1]
    return float(np.max(sa - sb)), float(np.max(sb - sa))


def _statistics(ref_values, panel_values, cuts, base, kernel):
    pr, ps = _fractions(ref_values, cuts), _fractions(panel_values, cuts)
    binned = float(np.sum((ps - pr) ** 2 / base))
    ha, hb = kernel.hist(ref_values), kernel.hist(panel_values)
    deficit, excess = _tails(ha, hb)
    return binned, kernel.mmd(ha, hb), deficit, excess


def decide(reference, samples, policy=None, seed=0):
    policy = {**DEFAULT_POLICY, **(policy or {})}
    runs = defaultdict(list)
    for row in reference:
        runs[row["root"]].append(_value(row["score"]))
    runs = [np.array(v) for v in runs.values()]
    if len(runs) < policy["reference_runs_min"]:
        return dict(
            complete=False,
            decision="inconclusive",
            passed=False,
            reason=f"reference has {len(runs)} runs; {policy['reference_runs_min']} are required",
        )
    groups = defaultdict(list)
    for row in samples:
        groups[row["group"]].append(_value(row["score"]))
    groups = [np.array(v) for v in groups.values()]
    panel = np.concatenate(groups)
    ref = np.concatenate(runs)
    n, n_groups = len(panel), len(groups)
    children = max(1, round(n / n_groups))

    cuts = _edges(ref, n, policy)
    base = np.maximum(_fractions(ref, cuts), 1.0 / len(ref))
    kernel = _Kernel(ref, policy["grid"])
    observed = _statistics(ref, panel, cuts, base, kernel)

    rng = np.random.default_rng(seed)
    null = np.empty((policy["resamples"], 4))
    half = len(runs) // 2
    lengths = np.array([len(r) for r in runs])
    padded = np.zeros((len(runs), lengths.max()))
    for i, r in enumerate(runs):
        padded[i, : len(r)] = r
    for b in range(policy["resamples"]):
        order = rng.permutation(len(runs))
        pseudo_ref = np.concatenate([runs[i] for i in order[:half]])
        picks = rng.choice(order[half:], size=n_groups, replace=True)
        within = (rng.random((n_groups, children)) * lengths[picks][:, None]).astype(
            int
        )
        pseudo_panel = padded[picks[:, None], within].ravel()
        null[b] = _statistics(pseudo_ref, pseudo_panel, cuts, base, kernel)

    def p_value(j):
        return float((1 + np.sum(null[:, j] >= observed[j] - 1e-15)) / (len(null) + 1))

    p_binned, p_mmd, p_deficit = p_value(0), p_value(1), p_value(2)
    alpha = policy["alpha"]
    within = min(p_binned, p_mmd) >= alpha / 2
    not_worse = p_deficit >= alpha
    higher = observed[3] > observed[2]
    decision = (
        "pass"
        if within
        else ("pass_shift_reported" if not_worse and higher else "fail")
    )

    # pull table for the figure and the report (not used for the decision)
    pr, ps = _fractions(ref, cuts), _fractions(panel, cuts)
    k = len(cuts) + 1
    run_counts = np.stack(
        [np.bincount(np.searchsorted(cuts, r, side="right"), minlength=k) for r in runs]
    )
    boot = (
        rng.multinomial(len(runs), np.full(len(runs), 1 / len(runs)), size=256)
        @ run_counts
    )
    ref_sigma = (boot / boot.sum(axis=1, keepdims=True)).std(axis=0, ddof=1)
    group_counts = np.stack(
        [
            np.bincount(np.searchsorted(cuts, g, side="right"), minlength=k)
            for g in groups
        ]
    )
    resid = group_counts - group_counts.sum(axis=1, keepdims=True) * ps
    sample_sigma = np.sqrt((resid**2).sum(axis=0) * n_groups / max(1, n_groups - 1)) / n
    sigma = np.hypot(ref_sigma, sample_sigma)
    pulls = [None if s == 0 else float((a - b) / s) for a, b, s in zip(ps, pr, sigma)]

    return dict(
        complete=True,
        decision=decision,
        passed=decision != "fail",
        draws=n,
        parent_groups=n_groups,
        reference_runs=len(runs),
        bins=k,
        binned_statistic=observed[0],
        binned_p=p_binned,
        mmd=observed[1],
        mmd_p=p_mmd,
        upper_tail_deficit=observed[2],
        upper_tail_deficit_p=p_deficit,
        upper_tail_excess=observed[3],
        thresholds=dict(
            binned=float(np.quantile(null[:, 0], 1 - alpha / 2)),
            mmd=float(np.quantile(null[:, 1], 1 - alpha / 2)),
            upper_tail_deficit=float(np.quantile(null[:, 2], 1 - alpha)),
        ),
        bin_edges=[float(c) for c in cuts],
        reference_fraction=[float(x) for x in pr],
        sample_fraction=[float(x) for x in ps],
        reference_sigma=[float(x) for x in ref_sigma],
        sample_sigma=[float(x) for x in sample_sigma],
        pulls=pulls,
    )
