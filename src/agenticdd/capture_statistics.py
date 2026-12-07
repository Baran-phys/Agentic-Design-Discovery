"""Fixed-look capture of verified rewards against the actual, finite fitted corpus.

A checkpoint passes only if *all* its registered tests pass. Under the null
that any requirement is violated, false passage implies false passage of one
fixed violated requirement (intersection-union). Each test can therefore use
the entire policy allowance for its passing bound. Individual bounds are not
a simultaneous confidence region. The reverse, failure bounds use Bonferroni
because any one violation can stop the panel. Fresh seeded draws are required
after adaptive refits. This tests the sampler conditional on its checkpoint;
it makes no inference about the population from which training rows came.
"""

from bisect import bisect_left
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import math
import sys

from agenticdd import record_capture
from agenticdd.contract import REFIT_ARMS, digest, integer, keys, number, recovery_training_arm, score_value


def enabled(contract):
    return "capture_policy" in contract or contract.get("discovery_protocol") in (2, 3)


def validate_spec(config, *, protocol=None, kind=None, invalid_reward=None):
    required = set()
    allowed = {"mode", "alpha", "margin", "min_valid_rate", "max_copy_rate", "min_distinct_classes"}
    modes = ("contract_tail", "whole_distribution")
    record = protocol == 3 and kind == "best_score"
    if protocol == 3:
        allowed.add("interim_every")
    if record:
        required = {"best_of_k", "score_bounds", "histogram_edges"}
        modes = ("histogram_or_best_of_k",)
    keys(config, required, allowed)
    if config.get("mode", modes[0]) not in modes:
        raise ValueError(f"Capture mode must be one of {modes}")
    if protocol == 3:
        integer(config.get("interim_every", 128), "capture interim spacing", 1)
    if record:
        record_capture.validate(config, invalid_reward)
    for field in ("alpha", "margin", "min_valid_rate", "max_copy_rate"):
        if field in config:
            number(config[field], field, 0, 1)
    if not 0 < config.get("alpha", 0.05) < 1:
        raise ValueError("Capture alpha must be strictly between zero and one")
    integer(config.get("min_distinct_classes", 2), "minimum distinct qualifying classes", 1)


def _score(value):
    return int(value) if value.denominator == 1 else str(value)


def _minimum_perfect_draws(required_probability, alpha):
    """Minimum n with a passing exact lower bound on n successes in n draws."""
    if required_probability <= 0:
        return 1
    if required_probability >= 1:
        return None
    numerator, denominator = required_probability.as_integer_ratio()
    alpha_num, alpha_den = alpha.as_integer_ratio()
    with localcontext() as context:
        context.prec = 64
        probability = Decimal.from_float(required_probability)
        boundary = Decimal.from_float(alpha)
        estimate = max(1, math.ceil(boundary.ln() / probability.ln()))

        def passes(n):
            # A binary64 boundary has reduced denominator at most 2**1074.
            # When equality is possible, compare the rational powers exactly.
            exponent = n * (denominator.bit_length() - 1)
            if exponent <= 1074:
                return numerator**n * alpha_den <= alpha_num << exponent
            # At larger denominators, equality is impossible. Round upward
            # so numerical uncertainty cannot turn a nonpassing look into a pass.
            context.rounding = ROUND_CEILING
            return probability**n <= boundary

        while estimate > 1 and passes(estimate - 1):
            estimate -= 1
        while not passes(estimate):
            estimate += 1
        return estimate


def _required_successes(n, target, alpha):
    """Invert the one-sided exact binomial test at the preregistered boundary."""
    from scipy.stats import binom

    if target <= 0:
        return 0
    minimum = _minimum_perfect_draws(target, alpha)
    if minimum is None or n < minimum:
        return n + 1
    # n successes passes by exactly the same boundary used in the quote.
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if binom.sf(mid - 1, n, target) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _chance(n, minimum_count, probability):
    from scipy.stats import binom

    return float(binom.sf(minimum_count - 1, n, probability))


def training_rows(state, arm):
    """Return one observation per actual training occurrence, in the fit's order."""
    if state["contract"].get("discovery_protocol") == 3:
        return [dict(key=key, score=score) for key, score in arm["fit_lineage"][-1]["fitted_scores"]]
    original = state["data"]["train"]
    fitted_keys = arm.get("trained_keys", ())
    if not fitted_keys:
        return original
    fit = arm["fit_lineage"][-1]
    if fit.get("added_keys") != fitted_keys:
        raise ValueError("Inconsistent fitted promotion keys in the last supervised fit")
    if "added_scores" in fit:
        scores = fit["added_scores"]
        if len(scores) != len(fitted_keys):
            raise ValueError("Missing fitted promotion scores")
        return original + [dict(key=k, score=v) for k, v in zip(fitted_keys, scores)]

    # Earlier v2 development checkpoints recorded class keys alone. Their
    # mutable promotion map is sufficient only until the first live search,
    # or if its current contents reproduce a pre-search reference digest.
    retained = original + [arm["promoted"][k] for k in fitted_keys if k in arm["promoted"]]
    history = [
        event
        for event in state.get("history", ())
        if event.get("mode", "live") == "live"
        and event.get("dispatched", True)
        and event.get("outcome") not in ("failed", "interrupted")
    ]
    fits = [i for i, event in enumerate(history) if event["action"] in ("fit", "refit")]
    if fits and len(retained) == len(original) + len(fitted_keys):
        after_fit = history[fits[-1] + 1 :]
        first_search = next(
            (i for i, event in enumerate(after_fit) if event["action"] == "search"), None
        )
        if first_search is None:
            return retained
        first_panel = sum(e["action"] == "capture" for e in history[: fits[-1] + 1])
        safe_panels = sum(e["action"] == "capture" for e in after_fit[:first_search])
        arm_name = next((name for name, a in state["arms"].items() if a is arm), None)
        fingerprint = reference_hash(retained)
        for panel in state.get("capture", ())[first_panel : first_panel + safe_panels]:
            prior = panel.get("distribution_by_arm", {}).get(arm_name, {}).get("registration", {})
            if (
                panel.get("arm_checkpoints", {}).get(arm_name) == fit["checkpoint"]
                and panel["fit_round"] == state["fits"]
                and prior.get("reference_hash") == fingerprint
            ):
                return retained
    raise ValueError("Cannot authenticate the fitted promotion scores from the retained checkpoint")


def reference_hash(rows):
    return digest([[row["key"], row["score"]] for row in rows])


def next_look(state):
    return 1 + sum(
        e["action"] == "capture" and e.get("dispatched", True) for e in state.get("history", ())
    )


def campaign_plans(state, settings=None):
    arms = state["arms"]
    # Failed/rejected numerical workers that already held a capture reservation
    # consume a look, too. Replaying a pending reservation reuses its look.
    look = next_look(state)
    identities = {
        name: (arm["checkpoint"], reference_hash(training_rows(state, arm)))
        for name, arm in arms.items()
    }
    distinct = len(set(identities.values()))
    plans = {}
    for name, arm in arms.items():
        identity = identities[name]
        if identity not in plans:
            registration = plan(
                state["contract"], training_rows(state, arm), state["fits"], distinct, look=look
            )
            registration["plan_id"] = digest(
                [digest(state["contract"]), arm["checkpoint"], settings, registration]
            )
            plans[identity] = registration
    return {name: plans[identity] for name, identity in identities.items()}


def _required_arms(state, recovery):
    from agenticdd.success import designated_arm

    arms = [designated_arm(state["contract"])]
    if recovery:
        trained = recovery_training_arm(state)
        if trained not in arms:
            arms.append(trained)
    return arms


def _infeasible(plans, required, basis):
    blocked = {
        name: plans[name] for name in required if not plans[name]["can_pass_at_declared_trials"]
    }
    if blocked:
        return dict(
            reason="capture_panel_infeasible",
            basis=basis,
            required_arms=required,
            infeasible_plans=blocked,
        )


def capture_infeasibility(state, plans):
    return _infeasible(
        plans, _required_arms(state, bool(state.get("capture_recovery"))), "fitted_checkpoint"
    )


def refit_infeasibility(state, *, recovery=True):
    """Stop only when even the largest possible error allocation cannot pass."""
    required = _required_arms(state, recovery)
    plans = {}
    for name in required:
        arm = state["arms"][name]
        if state["contract"].get("discovery_protocol") == 3 and (not state["iterations"] or name in REFIT_ARMS):
            from agenticdd.training_validation import fit_rows
            source = fit_rows(state, name)
        elif state["iterations"] and name in REFIT_ARMS:
            # These are precisely the training rows the next supervised fit takes.
            source = state["data"]["train"] + [arm["promoted"][k] for k in sorted(arm["promoted"])]
        else:
            source = training_rows(state, arm)
        plans[name] = plan(state["contract"], source, state["fits"] + 1, 1, look=next_look(state))
    return _infeasible(plans, required, "optimistic_post_refit")


def _dkw_radius(n, alpha):
    return math.sqrt((math.log(2) - math.log(alpha)) / (2 * n))


def _dkw_minimum(margin, alpha):
    if margin == 0:
        return None
    if margin == 1:
        return 1
    log_factor = Fraction(math.log(2) - math.log(alpha))
    estimate = math.ceil(log_factor / (2 * Fraction(margin) ** 2))
    if estimate > sys.maxsize:
        return estimate  # No realizable Python panel could reach this size.
    # Invert the same binary64 comparison used on observed panels, including
    # a margin that lands exactly on a rounded confidence radius.
    lo, hi = 1, max(2, 2 * estimate)
    while lo < hi:
        mid = (lo + hi) // 2
        if _dkw_radius(mid, alpha) <= margin:
            hi = mid
        else:
            lo = mid + 1
    return lo


def plan(contract, training, fit_round, num_policies, *, look=None):
    """Register cutoffs from training only and price their statistical feasibility."""
    config = contract.get("capture_policy", {})
    integer(fit_round, "capture fit number", 1)
    integer(num_policies, "number of fitted policies compared", 1)
    kind = contract.get("terminal_utility", {}).get("kind", "best_score")
    if kind not in ("best_score", "first_witness", "new_classes"):
        raise ValueError("Distributional capture requires a known contract kind")
    protocol = contract.get("discovery_protocol")
    sequential = protocol == 3
    record = sequential and kind == "best_score"
    validate_spec(config, protocol=protocol, kind=kind, invalid_reward=contract.get("invalid_reward"))
    n = contract["capture_trials"]
    integer(n, "capture draws per policy", 1)
    scores = sorted(score_value(row["score"]) for row in training)
    if not scores:
        raise ValueError("Capture requires a nonempty fitted corpus")
    alpha = config.get("alpha", 0.05)
    look = fit_round if look is None else look
    integer(look, "capture look", 1)
    policy_alpha = alpha / (look * (look + 1) * num_policies)
    extra = {}
    allowance = policy_alpha
    if sequential:
        every = min(n, config.get("interim_every", 128))
        checks = (n + every - 1) // every
        allowance /= checks
        extra.update(interim_every=every, interim_count=checks, alpha_at_interim=allowance)
    guard_alpha = allowance / 8 if record else allowance
    if not guard_alpha:
        raise ValueError("Capture allowance is below numerical resolution")
    margin = config.get("margin", contract["source_tolerance"])
    valid_floor = config.get("min_valid_rate", 0.90)
    copy_cap = config.get("max_copy_rate", 0.20)
    quality = score_value(contract["quality_bar"])
    count = len(scores)
    mode = config.get("mode", "histogram_or_best_of_k" if record else "contract_tail")
    distinct_floor = config.get("min_distinct_classes", 2) if kind == "new_classes" else 0
    min_samples = [
        _minimum_perfect_draws(valid_floor, guard_alpha),
        _minimum_perfect_draws(1 - copy_cap, guard_alpha),
        distinct_floor,
    ]
    thresholds = []
    if record:
        extra.update(record_capture.registration(config, scores, contract["invalid_reward"]))
        min_samples.append(record_capture.minimum_trials(extra, margin, allowance / 4))
    elif mode == "contract_tail":
        # Nearest-rank empirical quantiles, preserving ties and exact rationals.
        values = {
            scores[(count * numerator - 1) // denominator]
            for numerator, denominator in ((1, 2), (3, 4), (9, 10))
        }
        if kind == "new_classes":
            values = {max(x, quality) for x in values} | {quality}
        for threshold in sorted(values):
            hits = count - bisect_left(scores, threshold)
            required = max(0.0, float(Fraction(hits, count) - Fraction(str(margin))))
            minimum = _required_successes(n, required, allowance)
            thresholds.append(
                dict(
                    score=_score(threshold),
                    training_hits=hits,
                    required_rate=required,
                    minimum_hits_to_pass=minimum,
                    pass_probability_at_training_rate=_chance(n, minimum, hits / count),
                )
            )
            min_samples.append(_minimum_perfect_draws(required, allowance))
    else:
        # A two-sided DKW band bounds the one-sided maximum loss simultaneously
        # at every threshold. Even the best possible maximum loss is zero.
        min_samples.append(_dkw_minimum(margin, allowance))
    minimum_n = max(min_samples) if None not in min_samples else None
    return dict(
        version="sequential-reward-v1" if sequential else "reward-distribution-v1",
        **extra,
        mode=mode,
        kind=kind,
        trials=n,
        training_rows=count,
        reference_hash=reference_hash(training),
        quantile_method="nearest_rank",
        thresholds=thresholds,
        quality_bar=_score(quality),
        alpha=alpha,
        alpha_per_policy=policy_alpha,
        fit_round=fit_round,
        look=look,
        num_policies=num_policies,
        margin=margin,
        min_valid_rate=valid_floor,
        max_copy_rate=copy_cap,
        min_distinct_classes=distinct_floor,
        minimum_possible_trials=minimum_n,
        can_pass_at_declared_trials=minimum_n is not None and minimum_n <= n,
    )


def _binomial_check(count, n, threshold, upper, pass_alpha, fail_alpha):
    """One-sided Clopper-Pearson bounds with separately identified error levels."""
    from scipy.stats import beta

    lower_alpha, upper_alpha = (fail_alpha, pass_alpha) if upper else (pass_alpha, fail_alpha)
    lower = float(beta.ppf(lower_alpha, count, n - count + 1)) if count else 0.0
    high = float(beta.isf(upper_alpha, count + 1, n - count)) if count < n else 1.0
    # Convert an upper limit into a lower limit on the complementary event.
    acceptable_count = n - count if upper else count
    required = _required_successes(n, 1 - threshold if upper else threshold, pass_alpha)
    if acceptable_count >= required:
        status = "pass"
    elif lower > threshold if upper else high < threshold:
        status = "fail"
    else:
        status = "inconclusive"
    return dict(
        count=count,
        trials=n,
        direction="at_most" if upper else "at_least",
        required_rate=threshold,
        lower=lower,
        upper=high,
        disposition=status,
        shortfall=required - acceptable_count,
    )


def _whole_check(train, learned, n, margin, alpha, fail_alpha):
    # Invalids lie below every valid score. The maximum difference of two
    # empirical survival functions occurs at an observed support point.
    cutoffs = sorted(set(train) | set(learned))
    loss = max(
        [Fraction(0)]
        + [
            Fraction(len(train) - bisect_left(train, t), len(train))
            - Fraction(len(learned) - bisect_left(learned, t), n)
            for t in cutoffs
        ]
    )
    radius = _dkw_radius(n, alpha)
    upper = min(1.0, float(loss) + radius)
    lower = max(0.0, float(loss) - math.sqrt((math.log(2) - math.log(fail_alpha)) / (2 * n)))
    disposition = "pass" if upper <= margin else "fail" if lower > margin else "inconclusive"
    return dict(
        empirical_loss=float(loss),
        lower=lower,
        upper=upper,
        radius=radius,
        disposition=disposition,
        shortfall=math.ceil(n * (upper - margin)),
    )


def evaluate(registration, training, draws, *, known_keys=()):
    """Evaluate one fixed panel of hard-admissible outcomes; include every draw."""
    n = len(draws)
    maximum = registration["trials"]
    interim = registration.get("interim_every", maximum)
    if n < 1 or n > maximum or (n < maximum and n % interim):
        raise ValueError("Capture panel size differs from a registered look")
    if registration["reference_hash"] != reference_hash(training):
        raise ValueError("Capture reference differs from the frozen training corpus")
    train_scores = sorted(score_value(r["score"]) for r in training)
    scores = sorted(score_value(r["score"]) for r in draws if r["valid"])
    keys_seen = {r["key"] for r in training}
    known_keys = keys_seen | set(known_keys)
    copies = sum(r["key"] in keys_seen for r in draws)
    thresholds = registration["thresholds"]
    policy_alpha = registration.get("alpha_at_interim", registration["alpha_per_policy"])
    record = registration["mode"] == "histogram_or_best_of_k"
    guard_alpha = policy_alpha / 8 if record else policy_alpha
    fail_alpha = guard_alpha if record else policy_alpha / (2 + (len(thresholds) or 1))
    if not fail_alpha:
        raise ValueError("Capture failure allowance is below numerical resolution")
    validity = _binomial_check(
        len(scores), n, registration["min_valid_rate"], False, guard_alpha, fail_alpha
    )
    copying = _binomial_check(
        copies, n, registration["max_copy_rate"], True, guard_alpha, fail_alpha
    )
    tests = [validity, copying]
    tails = []
    for threshold in thresholds:
        hits = len(scores) - bisect_left(scores, score_value(threshold["score"]))
        check = _binomial_check(
            hits, n, threshold["required_rate"], False, policy_alpha, fail_alpha
        )
        tails.append({**threshold, **check})
    tests.extend(tails)
    whole = None
    if registration["mode"] == "whole_distribution":
        whole = _whole_check(
            train_scores, scores, n, registration["margin"], policy_alpha, fail_alpha
        )
        tests.append(whole)
    reward_decision = None
    if record:
        reward_decision = record_capture.evaluate(registration, draws, policy_alpha / 4)
        tests.append(reward_decision)
    distinct = len(
        {
            r["key"]
            for r in draws
            if r["valid"]
            and r["key"] not in known_keys
            and score_value(r["score"]) >= score_value(registration["quality_bar"])
        }
    )
    class_deficit = registration["min_distinct_classes"] - distinct
    if class_deficit > maximum-n or any(t["disposition"] == "fail" for t in tests):
        disposition = "fail"
    elif class_deficit <= 0 and all(t["disposition"] == "pass" for t in tests):
        disposition = "pass"
    else:
        disposition = "inconclusive"
    shortfalls = [t["shortfall"] for t in tests]
    if registration["min_distinct_classes"]:
        shortfalls.append(class_deficit)
    return dict(
        registration=registration,
        **({"record_check": reward_decision} if record else {}),
        disposition=disposition,
        passed=disposition == "pass",
        shortfall=max(shortfalls),
        component_failure_alpha=fail_alpha,
        validity_check=validity,
        copy_check=copying,
        distinct_classes=distinct,
        tail_checks=tails,
        distribution_check=whole,
        new_sample_best=bool(scores and scores[-1] > train_scores[-1]),
        training_best=_score(train_scores[-1]),
        sample_best=_score(scores[-1]) if scores else None,
    )
