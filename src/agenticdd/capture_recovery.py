"""Meter a SMAC3 warm-start refit and its compulsory, matched capture panel."""

from contextlib import closing
from uuid import uuid4

from agenticdd import capture_statistics, cycle, training_validation
from agenticdd.contract import CLOSED_CAPTURE_PHASES, REFIT_ARMS, digest, integer, numerical_budget, recovery_training_arm, validate_action


def infeasibility(state, action, settings, *, plans=None, requesting_advice=False):
    if not capture_statistics.enabled(state["contract"]):
        return None
    if action == "capture":
        if plans is None:
            plans = capture_statistics.campaign_plans(state, settings)
        return capture_statistics.capture_infeasibility(state, plans)
    if action == "refit":
        recovery = requesting_advice or bool(state.get("capture_recovery"))
        return capture_statistics.refit_infeasibility(state, recovery=recovery)


def settle_infeasible(db, state, reason, action, settings, *, forecast=None, advice_id=None):
    """Record a host decision without starting a worker or consuming a look."""
    from agenticdd.llm.host import current_tool_call

    old_revision = state["revision"]
    event = dict(action=action, settings=settings, revision=old_revision, mode="live",
                 contract_hash=state["contract_hash"], contract_version=state["contract"]["version"],
                 reserved=0, charged=0, dispatched=False, stage_outcome="capture_panel_infeasible")
    event["id"] = digest([state["contract_hash"], state["data_hash"], old_revision, "live", action, settings])
    if forecast is not None:
        event["forecast"] = forecast
    if current_tool_call() is not None:
        event["marvin_call"] = current_tool_call()
    if advice_id is not None:
        event["submitted_advice_id"] = advice_id
        event["refit_advice"] = state["capture_recovery"]
    if state["phase"] == "search":
        # An alternative sampler cannot invalidate one already admitted.
        event["skipped"] = reason
    else:
        state["phase"] = "stopped"
        state["stop_reason"] = event["stop_reason"] = reason
        state.pop("capture_recovery", None)
    event["outcome"] = state["phase"]
    state["revision"] += 1
    cycle._finish(state, event)
    cycle._save(db, state)
    return dict(cycle._summary(state), capture_panel_infeasible=reason)


def _round_quote(state, updates):
    """Upper bound across both settlements, allowing for newly distinct refitted arms."""
    sampling = state["sampler"]
    fit = {"updates": updates}
    fit_charge = cycle._reserve(state, "refit", fit)
    fit_charge = cycle._paired_reservation(state, "refit", fit, fit_charge)

    after_fit = dict(state)
    if state["iterations"] or training_validation.enabled(state["contract"]):
        # A refitted arm may split from a previously shared checkpoint. Unchanged
        # controls still share their actual checkpoint and are sampled only once.
        after_fit["arms"] = {
            name: dict(arm, checkpoint=("refitted", name)) if name in REFIT_ARMS else arm
            for name, arm in state["arms"].items()
        }
    if "nevergrad" in state:
        # The first quote already includes the outstanding comparator balance.
        # Any balance carried into capture comes out of that same reservation.
        comp = state["nevergrad"]
        after_fit["nevergrad"] = dict(comp, nevergrad_total_cost=comp["flow_total_cost"])
    capture_charge = cycle._reserve(after_fit, "capture", sampling)
    capture_charge = cycle._paired_reservation(after_fit, "capture", sampling, capture_charge)
    return fit_charge + capture_charge


def hold_for_review(db, state, required):
    """Persist the amount and capture evidence the mathematician needs to decide."""
    remaining = numerical_budget(state) - state["spent"]
    request = {
        "request_id": uuid4().hex,
        "revision": state["revision"],
        "contract_hash": state["contract_hash"],
        "data_hash": state["data_hash"],
        "resume_phase": state["phase"],
        "required": required,
        "remaining": remaining,
        "minimum_additional_units": required - remaining,
        "last_capture": None,
    }
    if state.get("last_fit_validation"):
        request["last_fit_validation"] = state["last_fit_validation"]
    panel = state["capture"][-1] if state["capture"] else None
    if panel is not None:
        arm = recovery_training_arm(state)
        sample_rate = panel["by_policy"][panel["arm_checkpoints"][arm]]["rate"]
        request["last_capture"] = dict(
            arm=arm, fit_round=panel["fit_round"], capture_trials=panel["capture_trials"],
            qualifying_draws=round(sample_rate * panel["capture_trials"]),
            source_rate=panel["source_rate"], baseline_rate=panel["baseline_rate"], zero_rate=panel["zero_rate"],
        )
    if panel and "registered_capture_trials" in panel:
        request["last_capture"].update(registered_capture_trials=panel["registered_capture_trials"],
                                       stopping_reason=panel["stopping_reason"])
    if panel is not None and "distribution_by_arm" in panel:
        decision = panel["distribution_by_arm"][arm]
        request["last_capture"]["distributional_capture"] = {
            k: decision[k] for k in ("registration", "disposition", "shortfall", "copy_check",
                                     "validity_check", "distinct_classes", "tail_checks", "distribution_check",
                                     "record_check") if k in decision
        }
    state["budget_review"] = request
    state["phase"] = "awaiting_budget_review"
    cycle._save(db, state)
    return {"budget_review": request, "revision": state["revision"]}


def suggest_refit(root, expected_revision):
    """Persist one revision-bound recommendation or a request for operator review."""
    integer(expected_revision, "expected_revision", 0)
    with cycle._writer(root), closing(cycle._db(root)) as db:
        s = cycle._load(db)
        if expected_revision != s["revision"] or s["pending"]:
            raise ValueError("Stale revision or unfinished numerical reservation")
        if s.get("budget_review"):
            return {"budget_review": s["budget_review"], "revision": s["revision"]}
        remaining = numerical_budget(s) - s["spent"]
        if s.get("validation_extension") and s["phase"] == "refit":
            settings = s["validation_extension"]["settings"]
            required = cycle._paired_reservation(s, "refit", settings, cycle._reserve(s, "refit", settings))
            if required > remaining:
                return hold_for_review(db, s, required)
            return dict(revision=s["revision"], next_action="refit", settings=settings,
                        required=required, remaining=remaining, method="validation_continuation")
        if s["phase"] == "capture" and s.get("capture_recovery"):
            # A failed worker may have consumed the original capture reservation.
            settings = s["capture_recovery"]["capture_settings"]
            reason = infeasibility(s, "capture", settings)
            if reason:
                return settle_infeasible(db, s, reason, "refit", {})
            required = cycle._paired_reservation(s, "capture", settings, cycle._reserve(s, "capture", settings))
            if required > remaining:
                return hold_for_review(db, s, required)
            return dict(s["capture_recovery"], revision=s["revision"], next_action="capture")
        if s["phase"] not in CLOSED_CAPTURE_PHASES:
            raise ValueError("A nonpassing capture is required before requesting a recovery refit")
        reason = infeasibility(s, "refit", {}, requesting_advice=True)
        if reason:
            return settle_infeasible(db, s, reason, "refit", {})
        if s.get("capture_recovery"):
            return s["capture_recovery"]
        minimum_updates = training_validation.minimum_updates(s["contract"])
        minimum = _round_quote(s, minimum_updates)
        if minimum > remaining:
            return hold_for_review(db, s, minimum)
        block = s.get("training_validation", {}).get("settings", {}).get("block_updates", 1)
        per_block = _round_quote(s, minimum_updates + block) - minimum
        max_updates = min(10**7, minimum_updates + block * ((remaining - minimum) // per_block))
        from agenticdd import fit_adviser
        recipe = fit_adviser.suggest(s, max_updates)
        validate_action("refit", recipe)
        required = _round_quote(s, recipe["updates"])
        if required > remaining:
            raise ValueError("SMAC3 proposed an unaffordable recovery round")
        proposal = dict(revision=s["revision"], method="SMAC3", settings=recipe,
                        capture_settings=s["sampler"], required=required, remaining=remaining,
                        fit_round=s["fits"], next_action="refit")
        proposal["advice_id"] = digest([s["contract_hash"], s["data_hash"], proposal])
        s["capture_recovery"] = proposal
        cycle._save(db, s)
        return proposal


def review_budget(root, request_id, *, additional_units=None):
    """Operator-only decision. Identical retries never grant or charge additional funds."""
    if additional_units is not None:
        integer(additional_units, "additional_units", 1)
    amount = additional_units or 0
    with cycle._writer(root), closing(cycle._db(root)) as db:
        s = cycle._load(db)
        for decision in s.get("budget_decisions", ()):
            if decision["request_id"] == request_id:
                if decision["additional_units"] != amount:
                    raise ValueError("This budget request already has a different decision")
                return cycle._summary(s)
        request = s.get("budget_review")
        if s["phase"] != "awaiting_budget_review" or s["pending"] or not request or request_id != request["request_id"]:
            raise ValueError("No matching outstanding budget review")
        if amount and amount < request["minimum_additional_units"]:
            raise ValueError("The grant would still leave the required recovery round unaffordable")
        s["revision"] += 1
        s.setdefault("budget_decisions", []).append(dict(request, decision_revision=s["revision"],
            additional_units=amount, decision="extend" if amount else "decline"))
        del s["budget_review"]
        if amount:
            s["phase"] = request["resume_phase"]
        else:
            s["phase"] = "stopped"
            s["stop_reason"] = dict(reason="budget", request_id=request_id,
                                    remaining=request["remaining"], required=request["required"])
            s.pop("capture_recovery", None)
            s.pop("validation_extension", None)
        cycle._save(db, s)
        return cycle._summary(s)
