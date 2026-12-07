"""Contract-defined archive utility and validated campaign stopping receipts."""
import math

from agenticdd.contract import campaign_arms, capture_recovery_pending, keys, numerical_budget, score_value


def _nonnegative(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def validate(contract):
    if "terminal_utility" not in contract:
        return
    spec = contract["terminal_utility"]
    keys(spec, {"kind", "arm", "marginal_gain_threshold"}, {"target", "stop_scope"})
    if "stop_scope" in spec and (spec["stop_scope"] != "any_public_hit" or "target" not in spec
                                 or spec["kind"] not in ("best_score", "first_witness")):
        raise ValueError("any_public_hit requires a best-score or first-witness target")
    if spec["kind"] not in ("new_classes", "best_score", "first_witness") or spec["arm"] not in campaign_arms(contract):
        raise ValueError("unknown campaign utility or designated archive")
    if "target" in spec:
        target = spec["target"]
        if spec["kind"] == "best_score":
            score_value(target)
        elif type(target) is not int or target < 1 or (spec["kind"] == "first_witness" and target != 1):
            raise ValueError("A collection target is a positive class count and a first-witness target is one")
    _nonnegative(spec["marginal_gain_threshold"], "marginal gain per tariff threshold")


def value(s):
    """JSON-exact utility. The initial best is null if no verified public score exists."""
    spec = s["contract"].get("terminal_utility")
    if spec is None:
        return None
    if "target" in spec:
        from agenticdd import success
        return success.value(s)
    archive = s["arms"].get(spec["arm"], {}).get("archive", {})
    bar = score_value(s["contract"]["quality_bar"])
    if spec["kind"] == "new_classes":
        known = {row["key"] for split in s["data"].values() for row in split}
        return sum(key not in known and score_value(row["score"]) >= bar for key, row in archive.items())
    # Publicly verified seed and cheap-baseline witnesses are legitimate incumbents.
    # Held-out scores and other arms never enter this endpoint.
    scores = [row["score"] for row in s["data"]["train"] if row["valid"]]
    if s["baseline"]:
        scores.extend(row["score"] for row in s["baseline"]["rows"] if row["valid"])
    scores.extend(row["score"] for row in archive.values())
    if spec["kind"] == "first_witness":
        return int(any(score_value(x) >= bar for x in scores))
    return max(scores, key=score_value) if scores else None


def stop_reason(s, settings, *, quote=None):
    if capture_recovery_pending(s):
        raise ValueError("Capture recovery requires a passed recheck or a mathematician's budget decision")
    spec = s["contract"].get("terminal_utility")
    if spec is None:
        keys(settings, set())
        return None
    if not isinstance(settings, dict):
        raise ValueError("a stopping reason is required")
    reason = settings.get("reason")
    if reason == "budget":
        remaining = numerical_budget(s) - s["spent"]
        if remaining == 0 and set(settings) == {"reason"}:
            return {"reason": reason, "remaining": 0}
        if set(settings) != {"reason", "next_stage", "next_recipe"} or quote is None:
            raise ValueError("residual budget requires a quote for the next legal block")
        required = quote(settings["next_stage"], settings["next_recipe"])
        if type(required) is not int or required < 1:
            raise ValueError("a budget reason requires a positive tariff for the proposed block")
        if required <= remaining:
            raise ValueError("the proposed next block remains affordable")
        return dict(settings, remaining=remaining, required=required)
    if reason == "marginal_gain":
        keys(settings, {"reason", "forecast_gain_per_cost", "rationale"})
        forecast = settings["forecast_gain_per_cost"]
        _nonnegative(forecast, "forecast marginal gain per cost")
        if not isinstance(settings["rationale"], str) or not settings["rationale"].strip():
            raise ValueError("explain the forecast supporting this stop")
        if forecast >= spec["marginal_gain_threshold"]:
            raise ValueError("forecast has not fallen below the declared marginal gain threshold")
        return dict(settings, threshold=spec["marginal_gain_threshold"])
    if reason == "baseline_sufficient":
        keys(settings, {"reason"})
        if s["phase"] != reason:
            raise ValueError("the corresponding gate or baseline has not terminated")
        return dict(settings)
    raise ValueError("record the budget, marginal_gain, or host gate stopping reason")


def record(s, event):
    """Record a resolved commitment in the same transaction as its charge and outcome."""
    if "terminal_utility" not in s["contract"]:
        return
    current = value(s)
    s["utility"] = current
    event["utility"] = current
    trajectory = s.setdefault("utility_trajectory", [])
    if event["action"] == "create" and "target" not in s["contract"]["terminal_utility"]:
        return
    if s["phase"] == "baseline_sufficient":
        event["stop_reason"] = {"reason": "baseline_sufficient"}
    if event.get("stop_reason"):
        s["stop_reason"] = dict(event["stop_reason"])
    trajectory.append({"revision": event["revision"], "action": event["action"], "mode": event.get("mode", "live"),
                       "outcome": event["outcome"], "spent": s["spent"], "utility": current})
