"""Fresh paired draws for resolution, activity and reward confirmation."""

import math

import numpy as np
from scipy.stats import beta
import torch

from agenticdd import record_capture
from agenticdd.contract import score_value, seed_for
from agenticdd.core import field
from agenticdd.core.capture import bin_index, empirical_best, evaluate_plan
from agenticdd.core.flow import _corpus, _fit, capture_plan
from agenticdd.flow.discrete import corruption_details, corruption_options


def indexed_seeds(seed, domain, start, n):
    return [seed_for({"seed": seed}, domain, j) for j in range(start, start + n)]


def collect(
    policy,
    task,
    blob,
    settings,
    seeds,
    repairs,
    observe,
    remaining,
    *,
    stage,
    arm,
    parent=None,
    radius=1.0,
    zero=False,
    origin=None,
    sealed=False,
):
    if remaining() <= 0:
        raise TimeoutError("Sampling reached its physical time budget")
    raw = policy.sample_many(
        task,
        blob,
        parent,
        radius,
        seeds,
        settings["sampler"],
        settings["steps"],
        settings["constraints"],
        zero=zero,
        **corruption_options(settings),
    )
    launch = corruption_details(task, settings, radius)
    rows = []
    for action, s, r in zip(raw, seeds, repairs):
        if remaining() <= 0:
            raise TimeoutError("Verification reached its physical time budget")
        detail = {
            **(origin or {}),
            **launch,
            "seed": s,
            "sampler": settings["sampler"],
            "steps": settings["steps"],
            **({"local_move": settings["local_move"]} if "local_move" in settings else {}),
        }
        if settings["sampler"] == "pcfm":
            with torch.no_grad():
                value = task.constraints(
                    torch.as_tensor(action, dtype=torch.float64, device=policy.device),
                    settings["constraints"],
                )
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite PCFM constraint residual before repair")
            detail["pre_repair_constraint_residual"] = value.detach().flatten().cpu().tolist()
        row = observe(action, r, stage=stage, recipe=arm, origin=detail, sealed=sealed)
        rows.append((action, row))
    return rows


def _best(plan, rows):
    values = [score_value(r["score"] if r["valid"] else plan["invalid_reward"]) for r in rows]
    if plan.get("score_bounds") is not None:
        low, high = map(score_value, plan["score_bounds"])
        if min(values) < low or max(values) > high:
            return None
    return empirical_best(values, plan["best_of_k"])


def _changed(task, a, b):
    raw_a, row_a = a
    raw_b, row_b = b
    if row_a.get("raw_key") is not None and row_b.get("raw_key") is not None:
        return row_a["raw_key"] != row_b["raw_key"]
    if getattr(task, "categorical_sizes", None):
        return list(task.categorical_tokens(raw_a)) != list(task.categorical_tokens(raw_b))
    resolution = getattr(task, "activity_resolution", 1e-8)
    return not np.allclose(raw_a, raw_b, rtol=0.0, atol=resolution)


def _resolution_stats(left, right, bins, allowance, tolerance):
    # For coupled endpoints, TV of their binned marginals is at most the
    # probability of unequal bins. An exact binomial upper limit is sharp
    # when integration differs rarely. A marginal bound covers weak couplings.
    n = len(left)
    mismatch = sum(a != b for a, b in zip(left, right))
    cp = 1.0 if mismatch == n else float(beta.isf(allowance / 2, mismatch + 1, n - mismatch))
    observed = np.abs(
        np.bincount(left, minlength=bins) - np.bincount(right, minlength=bins)
    ).sum() / (2 * n)
    radius = 2 * math.sqrt(record_capture._tv_log_factor(bins, allowance / 4) / (2 * n))
    upper = min(1.0, cp, float(observed) + radius)
    return dict(
        draws=n,
        histogram_distance=float(observed),
        upper=upper,
        lower=max(0.0, float(observed) - radius),
        tolerance=tolerance,
        mismatch=mismatch,
        passed=upper <= tolerance,
    )


def _resolution(state, task, settings, policy, blob, plan, observe, remaining, seed):
    cfg = {k: settings[k] for k in ("sampler", "steps", "constraints")}
    low = []
    high = []
    maximum = settings["resolution_draws"]
    schedule = sorted(
        {min(maximum, 32 * 2**i) for i in range(math.ceil(math.log2(maximum / 32)) + 2)} | {maximum}
    )
    # Screen settings may be revised adaptively. Share coverage over revisions
    # and over the predeclared resolution looks in this action.
    index = 1 + state["revision"]
    alpha = 0.025 / (index * (index + 1) * len(schedule))
    for look in schedule:
        for start in range(len(low), look, 32):
            n = min(32, look - start)
            seeds = indexed_seeds(seed, "resolution", start, n)
            repairs = indexed_seeds(seed, "resolution-repair", start, n)
            for name, output, steps in (
                ("resolution", low, cfg["steps"]),
                ("doubled", high, 2 * cfg["steps"]),
            ):
                rows = collect(
                    policy,
                    task,
                    blob,
                    {**cfg, "steps": steps},
                    seeds,
                    repairs,
                    observe,
                    remaining,
                    stage="screen",
                    arm=name,
                )
                output.extend(
                    bin_index(
                        plan, score_value(row["score"] if row["valid"] else state["invalid_reward"])
                    )
                    for _, row in rows
                )
        report = _resolution_stats(
            low, high, len(plan["training_bin_counts"]), alpha, plan["margin"] / 2
        )
        if report["passed"]:
            break
    return report


def evaluate(action, state, task, settings, observe, remaining, seed):
    fit = _fit(state)
    if not fit.get("plateau"):
        raise ValueError("T.plateau is required before sampling")
    blob = field.load(state["root"], fit["checkpoint"])
    policy = field.Policy(state["device"])
    rows = _corpus(state)
    n = settings["draws"]
    plan = capture_plan(state, rows, n)
    learned = []
    zero = []
    differences = 0
    is_screen = action == "screen"
    sampler = (
        {k: settings[k] for k in ("steps", "sampler", "constraints")}
        if is_screen
        else state["results"]["screen"]["sampler"]
    )
    if not is_screen and not plan["can_pass_at_declared_trials"]:
        raise ValueError(f"C.panel power requires at least {plan['minimum_possible_trials']} draws")
    for start in range(0, n, plan["interim_every"]):
        size = min(n - start, plan["interim_every"])
        seeds = indexed_seeds(seed, "draw", start, size)
        repairs = indexed_seeds(seed, "repair", start, size)
        for offset in range(0, size, 32):
            subset = slice(offset, offset + 32)
            args = (policy, task, blob, sampler, seeds[subset], repairs[subset], observe, remaining)
            sample = collect(*args, stage=action, arm="learned")
            control = collect(*args, stage=action, arm="zero", zero=True)
            learned.extend(r for _, r in sample)
            zero.extend(r for _, r in control)
            differences += sum(_changed(task, a, b) for a, b in zip(sample, control))
        decision = evaluate_plan(plan, rows, learned)
        if not is_screen and decision["disposition"] in ("pass", "fail"):
            break
    empirical = decision["record_check"]["histogram"]
    report = dict(
        complete=True,
        draws=len(learned),
        sampler=sampler,
        margin=plan["margin"],
        decision=decision,
        distance=empirical["empirical_tv"] if empirical else None,
        learned_best_of_k=_best(plan, learned),
        zero_best_of_k=_best(plan, zero),
        training_best_of_k=plan["training_expected_best"],
        fit_checkpoint=fit["checkpoint"],
    )
    if not is_screen:
        return {**report, "passed": decision["passed"]}
    plausible = decision["disposition"] != "fail" and empirical is not None
    if plausible:
        resolution = _resolution(
            state, task, settings, policy, blob, plan, observe, remaining, seed
        )
    else:
        resolution = dict(passed=False, reason="screen_futility", draws=0)
    return {
        **report,
        "plausible": plausible,
        "inactive": differences / len(learned) < state["profile"]["activity_fraction"],
        "different": differences,
        "activity_fraction": differences / len(learned),
        "resolution_pass": resolution["passed"],
        "resolution": resolution,
    }
