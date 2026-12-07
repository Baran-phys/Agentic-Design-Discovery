"""The durable host for an immutable repaired-generator discovery campaign."""

import fcntl
import hashlib
import json
import math
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path

from agenticdd import stages, campaign_objective, capture_statistics, comparator, local_actions, success
from agenticdd.admission import approval_status
from agenticdd.contract import reward_mode, REFIT_ARMS, campaign_arms, CLOSED_CAPTURE_PHASES, digest, encoded, integer, numerical_budget, score_value, validate, validate_action
from agenticdd.policy_tasks import bind_runtime
from agenticdd.simulators import validate_source

SCHEMA = "agenticdd.v1"
ACTIONS = {
    "baseline": ["baseline", "stop"],
    "fit": ["fit", "stop"],
    "capture": ["capture", "stop"],
    **{phase: ["refit"] for phase in CLOSED_CAPTURE_PHASES},
    "awaiting_budget_review": [],
    "search": ["search", "stop"],
    "refit": ["refit", "stop"],
    "baseline_sufficient": [],
    "target_reached": [],
    "stopped": [],
}


def _db(root, create=False):
    p = Path(root) / "discovery.sqlite3"
    if not create and not p.is_file():
        raise FileNotFoundError(p)
    conn = sqlite3.connect(p, timeout=30)
    return conn


def _load(db):
    row = db.execute("SELECT body FROM campaign WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Campaign not initialized")
    state = json.loads(row[0])
    if state["schema"] != SCHEMA or digest(state["contract"]) != state["contract_hash"]:
        raise ValueError("Unknown campaign schema or changed contract")
    return state


def _save(db, state):
    db.execute("UPDATE campaign SET body=? WHERE id=1", (encoded(state),))
    db.commit()


class _Checkpoints:
    def __init__(self, db):
        self.db = db

    def append(self, arm, rows):
        self.db.executemany(
            "INSERT INTO actions(arm,body) VALUES (?,?)", ((arm, encoded(row)) for row in rows)
        )

    def put(self, checkpoint):
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("Invalid policy checkpoint")
        raw = checkpoint.encode()
        key = hashlib.sha256(raw).hexdigest()
        self.db.execute("INSERT OR IGNORE INTO checkpoints VALUES (?,?)", (key, raw))
        return key

    def get(self, key):
        row = self.db.execute("SELECT data FROM checkpoints WHERE sha=?", (key,)).fetchone()
        if row is None or hashlib.sha256(row[0]).hexdigest() != key:
            raise ValueError("Checkpoint digest mismatch")
        return row[0].decode()


@contextmanager
def _writer(root):
    with (Path(root) / "discovery.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _actions(s):
    if s["pending"]:
        return ["recover"]
    if s.get("validation_extension") and s["phase"] == "refit":
        return ["refit"]
    if s["phase"] == "capture" and s.get("capture_recovery"):
        return ["capture"]
    if s["phase"] in CLOSED_CAPTURE_PHASES and not s.get("capture_recovery"):
        return []
    phase = s["phase"]
    shared = s["contract"].get("discovery_protocol") == 3
    # Earlier protocol-3 ledgers entered refit immediately after live search.
    # An unqualified validation continuation is handled above.
    prior_search = shared and phase == "refit" and s["iterations"] and not s.get("capture_recovery")
    if phase == "search" or prior_search:
        actions = ["search"]
        if shared:
            from agenticdd.training_validation import fit_rows

            for name, arm in s["arms"].items():
                if name in REFIT_ARMS:
                    current = [[r["key"], r["score"]] for r in fit_rows(s, name)]
                    if current != arm["fit_lineage"][-1]["fitted_scores"]:
                        actions.append("refit")
                        break
        if phase == "search" and _sampler_tunable(s):
            actions.append("capture")
        return [*actions, "stop"]
    return ACTIONS[phase]


def _sampler_tunable(s):
    space = s["contract"].get("research", {}).get("space", {})
    return any(p["name"] in ("sampler", "steps", "constraint_index") for p in space.get("hyperparameters", ()))


def _training_source(data, contract):
    rows = data["train"]
    scores = [row["score"] for row in rows]
    capture = score_value(contract["capture_score"])
    quality = score_value(contract["quality_bar"])
    values = [score_value(score) for score in scores]
    return {
        "rows": len(rows),
        "distinct_roots": len({row["root"] for row in rows}),
        "distinct_classes": len({row["key"] for row in rows}),
        "minimum_score": min(scores, key=score_value),
        "maximum_score": max(scores, key=score_value),
        "capture_score_hits": sum(value >= capture for value in values),
        "quality_bar_hits": sum(value >= quality for value in values),
        "reference_rows": len(data["reference"]),
    }


def _capture_arm_summary(panel, name, checkpoint):
    group = panel["by_policy"][checkpoint]
    summary = {"rate": group["rate"]}
    for field in ("source_quality", "incremental_contribution", "disposition"):
        if field in group:
            summary[field] = group[field]
    diagnostics = group["diagnostics"]
    if "distribution_by_arm" in panel:
        comparison = panel["distribution_by_arm"][name]
        summary.update(distribution=comparison, source_quality=comparison["disposition"],
                       disposition=comparison["disposition"])
        diagnostics = comparison.get("diagnostics", diagnostics)
    for metric in ("mmd_squared", "histogram_tv"):
        summary[metric] = diagnostics[metric]
    return summary


def _summary(s):
    last = s["capture"][-1] if s["capture"] else None
    capture = (
        None
        if last is None
        else {
            "source_rate": last["source_rate"],
            "baseline_rate": last["baseline_rate"],
            "zero_rate": last["zero_rate"],
            "passes": last["passes"],
            **({"recovery_training_arm": last["recovery_training_arm"]} if "recovery_training_arm" in last else {}),
            "sampler": last["settings"],
            "arms": {name: _capture_arm_summary(last, name, checkpoint)
                     for name, checkpoint in last["arm_checkpoints"].items()},
        }
    )
    base = s["baseline"]
    last_forecast = next((event for event in reversed(s["history"]) if "forecast" in event), None)
    c = s["contract"]
    budget = numerical_budget(s)
    recovery = s.get("capture_recovery")
    if recovery and s["phase"] in (*CLOSED_CAPTURE_PHASES, "capture"):
        action = "capture" if s["phase"] == "capture" else "refit"
        if s["pending"]:
            recovery = dict(recovery, next_action=action)
        else:
            recovery = _advice_view(recovery, action, s["revision"])
    return {
        **({k: s.get(k) for k in ("utility", "utility_trajectory", "stop_reason")}
           if "terminal_utility" in c else {}),
        **({"development_context": s.get("development_context"),
            "snapshot_actions": ["search"] if s.get("development_context") and not s["pending"]
            and s["phase"] in ("search", "refit") and not s.get("validation_extension") else []}
           if "research" in c else {}),
        **({"terminal_utility": c["terminal_utility"], "certification_cost_basis": "total host charge at block settlement"}
           if success.enabled(c) else {}),
        "phase": s["phase"],
        "policy_version": s["policy_version"],
        **({"public_buffer": {"occurrences": s["public_buffer"]["occurrences"],
                             "distinct_eligible": len(s["public_buffer"]["representatives"])},
            "source_sizing": s.get("source_sizing"),
            "fit_validation": s["training_validation"]["settings"],
            "minimum_fit_updates": (s["training_validation"]["settings"]["block_updates"]
                                    * s["training_validation"]["settings"]["patience"]),
            "last_fit_validation": s.get("last_fit_validation"),
            "validation_extension": ({k: s["validation_extension"][k] for k in ("settings", "required_arms", "initial")}
                                     if s.get("validation_extension") else None)}
           if "public_buffer" in s else {}),
        **({"capture_rule": c.get("capture_policy", {}).get("mode", "histogram_or_best_of_k"
            if c.get("discovery_protocol") == 3 and c["terminal_utility"]["kind"] == "best_score" else "contract_tail")}
           if capture_statistics.enabled(c) else {}),
        "revision": s["revision"],
        "contract_hash": s["contract_hash"],
        **({"approval_status": approval_status(s.get("admission"))}
           if "terminal_utility" in c or s.get("admission") else {}),
        "data_hash": s["data_hash"],
        "training_source": s.get("training_source") or _training_source(s["data"], c),
        "available_actions": _actions(s),
        "spent": s["spent"],
        "budget": budget,
        "remaining": budget - s["spent"],
        "contract_budget": c["budget"],
        "budget_review": s.get("budget_review"),
        "budget_decisions": s.get("budget_decisions", []),
        "last_budget_decision": (s.get("budget_decisions") or [None])[-1],
        "capture_recovery": recovery,
        **({"stop_reason": s["stop_reason"]} if "terminal_utility" not in c and "stop_reason" in s else {}),
        **({"required_tool": "suggest_capture_refit"} if s["phase"] in CLOSED_CAPTURE_PHASES
           and not s.get("capture_recovery") and not s["pending"] else {}),
        "pending": s["pending"],
        "fit_rounds": s["fits"],
        "iterations": s["iterations"],
        **({"local_actions": {"default": local_actions.option(c, "default"), **c["local_actions"]}}
           if "local_actions" in c else {}),
        "discovery_reward": reward_mode(c),
        "capture": capture,
        "baseline": None if base is None else {k: v for k, v in base.items() if k != "rows"},
        "arms": {
            k: {
                "checkpoint": v["checkpoint"],
                "archived": len(v["archive"]),
                "added": len(v["promoted"]),
                "dataset_version": v["dataset_version"],
                "cost": v["cost"],
                "draws": v["draws"],
                "updates": v["updates"],
                "last_collection": (v.get("discovery_collections") or v.get("score_collections") or [None])[-1],
                "last_discovery_collection": (v.get("discovery_collections") or [None])[-1],
            }
            for k, v in s["arms"].items()
        },
        "certificates": len(s["certificates"]),
        "comparison": s["comparison"],
        **({"nevergrad_comparison": comparator.report(s)} if "nevergrad" in s else {}),
        **({"nevergrad_comparison": {"available": False, "reason": s['nevergrad_unavailable']}}
           if 'nevergrad_unavailable' in s else {}),
        "latest_search_forecast": None if last_forecast is None else {
            k: last_forecast[k] for k in ("revision", "forecast", "outcome", "forecast_outcome") if k in last_forecast
        },
    }


def inspect(root, *, include_report_certificate=False):
    with closing(_db(root)) as db:
        state = _load(db)
        summary = _summary(state)
        if include_report_certificate:
            summary["report_certificate"] = success.report_certificate(state)
        return summary


def state(root):
    with closing(_db(root)) as db:
        return _load(db)


def suggest_refit(root, expected_revision):
    from agenticdd.capture_recovery import suggest_refit
    reply = suggest_refit(root, expected_revision)
    if "advice_id" in reply:
        return _advice_view(reply, reply["next_action"], expected_revision)
    return reply


def _advice_view(advice, action, revision):
    """Keep invocation metadata outside the hashed, persisted SMAC3 proposal."""
    invocation = dict(action=action, settings={"advice_id": advice["advice_id"]}, expected_revision=revision)
    return dict(advice, next_action=action, apply=invocation)


def review_budget(root, request_id, *, additional_units=None):
    from agenticdd.capture_recovery import review_budget
    return review_budget(root, request_id, additional_units=additional_units)


def action_page(root, arm, offset, limit):
    with closing(_db(root)) as db:
        total = db.execute("SELECT count(*) FROM actions WHERE arm=?", (arm,)).fetchone()[0]
        rows = db.execute(
            "SELECT body FROM actions WHERE arm=? ORDER BY id LIMIT ? OFFSET ?", (arm, limit, offset)
        )
        return {
            "kind": "actions",
            "arm": arm,
            "total": total,
            "offset": offset,
            "rows": [json.loads(r[0]) for r in rows],
        }


def evidence(root):
    with closing(_db(root)) as db:
        db.execute("BEGIN")
        s = _load(db)
        for name, arm in s["arms"].items():
            rows = db.execute("SELECT body FROM actions WHERE arm=? ORDER BY id", (name,))
            arm["rows"] = [json.loads(row[0]) for row in rows]
        return s


def create(root, contract, data, *, task, policy, previous_campaign=None, source_receipt=None, development=False):
    admission = getattr(task, "admission", None)
    if admission:
        from agenticdd.admission import resolve
        task = resolve(contract, admission)
    elif success.any_public_hit(contract):
        raise ValueError("Public-hit settlement requires bundled or signed admission with an independent checker")
    elif ("research" in contract or "terminal_utility" in contract) and development is not True:
        raise ValueError("A new research or utility contract requires bundled or signed admission or explicit development mode")
    predecessor = None
    if previous_campaign is not None:
        previous = state(previous_campaign)
        if contract["version"] == previous["contract"]["version"]:
            raise ValueError("A revised contract requires a new version")
        predecessor = dict(
            contract_hash=previous["contract_hash"],
            data_hash=previous["data_hash"],
            revision=previous["revision"],
        )
    task, policy = bind_runtime(contract, task, policy)
    validate(contract, task)
    generated = data is None
    if generated:
        if 'source_plan' not in contract or 'source_receipt_hash' in contract:
            raise ValueError('Provide a verified dataset or declare a bounded source_plan for Nevergrad')
        data, source_receipt = comparator.acquire(root, contract, task)
    elif 'source_receipt_hash' not in contract and ('source_plan' in contract or source_receipt is not None):
        raise ValueError('Supplied optimizer data require its published receipt hash')
    data_hash = digest(data)
    if contract.get("source_data_hash", data_hash) != data_hash:
        raise ValueError("Supplied data differs from the registered simulator source")
    if "source_receipt_hash" in contract:
        same_source = predecessor is not None and (
            previous["contract"].get("source_receipt_hash") == contract["source_receipt_hash"]
        )
        validate_source(contract, data_hash, task, source_receipt, reusing_previous_source=same_source)
    if (
        not isinstance(data, dict)
        or set(data) != {"train", "reference"}
        or not all(isinstance(v, list) for v in data.values())
    ):
        raise ValueError("Expected training and reference data")
    cost = (
        contract.get("source_cost", 0) + (source_receipt["source_cost"] if generated else 0)
        + sum(len(rows) for rows in data.values()) * contract["costs"]["verify"]
    )
    if cost > contract["budget"]:
        raise ValueError("Budget cannot cover source verification")
    root = Path(root)
    if (root / "campaign.json").exists():
        raise ValueError("This directory contains a legacy campaign")
    root.mkdir(parents=True, exist_ok=True)
    with _writer(root), closing(_db(root, True)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS campaign(id INTEGER PRIMARY KEY CHECK(id=1), body BLOB NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS checkpoints(sha TEXT PRIMARY KEY,data BLOB NOT NULL)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS actions(id INTEGER PRIMARY KEY, arm TEXT NOT NULL,body BLOB NOT NULL)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS actions_arm ON actions(arm,id)")
        if db.execute("SELECT 1 FROM campaign").fetchone():
            raise ValueError("Campaign already exists; use a new directory for a new contract")
        bound = stages.bind_data(data, task, contract)
        initial = {
            "schema": SCHEMA,
            "previous_campaign": predecessor,
            "phase": "baseline",
            "revision": 0,
            "contract": contract,
            "contract_hash": digest(contract),
            "data_hash": data_hash,
            "data": bound,
            "training_source": _training_source(bound, contract),
            "task_version": task.version,
            "policy_version": policy.version,
            "device": str(getattr(policy, "device", "adapter")),
            "spent": cost,
            "setup_cost": cost,
            "pending": None,
            "history": [],
            "capture": [],
            "arms": {},
            "certificates": [],
            "baseline": None,
            "fits": 0,
            "iterations": 0,
            "comparison": None,
            "sampler": None,
        }
        if getattr(task, "admission", None):
            initial["admission"] = deepcopy(task.admission)
        event = {"revision": 0, "action": "create", "outcome": "baseline"}
        if success.enabled(contract):
            known = success.source_keys(initial)
            for origin, row in success.source_candidates(contract, bound["train"], source_receipt):
                cost += success.consider(initial, task, row, origin, known, available=contract["budget"] - cost)
            if cost > contract["budget"]:
                raise ValueError("Budget cannot cover source certification")
            public_hit = success.check_public_hit(initial, event, None, available=contract["budget"] - cost)
            if public_hit is not None:
                event["public_verification_charge"] = contract["costs"]["verify"]
                cost += event["public_verification_charge"]
            initial["source_charge"] = initial["setup_cost"] = initial["spent"] = cost
            event.update(charged=cost, contract_hash=digest(contract), contract_version=contract["version"])
            success.settle(initial, 0, event, public_hit)
            initial["history"].append(event)
        if contract.get("discovery_protocol") == 3:
            from agenticdd import shared_buffer, training_validation
            training_validation.bind(initial)
            shared_buffer.initialize(initial, db, task, source_receipt)
            if source_receipt and "sizing_measurement" in source_receipt:
                initial["source_sizing"] = source_receipt["sizing_measurement"]
        comparator.initialize(initial, source_receipt, task)
        campaign_objective.record(initial, event)
        db.execute("INSERT INTO campaign VALUES(1,?)", (encoded(initial),))
        db.commit()
        return _summary(initial)


def _reserve(s, action, cfg):
    c = s["contract"]
    prices = c["costs"]
    arms = s["arms"]
    if action == "baseline":
        return c["baseline_trials"] * (prices["repair_verify"] + (prices["verify"] if success.enabled(c) else 0))
    if action in ("fit", "refit"):
        if c.get("discovery_protocol") == 3:
            from agenticdd import training_validation
            return training_validation.model_count(s, action) * training_validation.quote(s, cfg["updates"])
        return (1 if not s["iterations"] else sum(name in REFIT_ARMS for name in arms)) * cfg["updates"] * prices["fit_update"]
    if action == "capture":
        models = len({a["checkpoint"] for a in arms.values()})
        return c['capture_trials'] * ((models + 1) * stages.draw_cost(c, cfg) + (
            2 * len(arms) * prices['verify'] if success.enabled(c) else 0))
    if action == "search":
        draws = cfg["iterations"] * cfg["groups"] * cfg["group_size"] * len(arms)
        return (
            draws * (stages.draw_cost(c, s["sampler"], cfg.get("local_action", "default")) + prices["verify"])
            + sum(name not in ("frozen", "refit_only") for name in arms) * cfg["iterations"]
            * (prices["nft_update"] if cfg.get("learn", True) else 0)
        )
    return 0


def _paired_reservation(s, action, settings, physical, mode='live'):
    verify = s['contract']['costs']['verify'] if success.any_public_hit(s['contract']) and physical and (
        action in ('baseline', 'capture', 'search') or 'nevergrad' in s) else 0
    if 'nevergrad' not in s or physical == 0:
        return physical + verify
    primary = physical
    if mode == 'live' and len(s['arms']) > 1 and action in ('refit', 'capture', 'search'):
        name = s['contract']['terminal_utility']['arm']
        primary = _reserve(dict(s, arms={name: s['arms'][name]}), action, settings)
    balance = s['nevergrad']['flow_total_cost'] - s['nevergrad']['nevergrad_total_cost']
    return physical + primary + balance + verify


def _attribute_failed_cost(state, event):
    if 'nevergrad' in state:
        state['nevergrad']['unmatched_reserved'] += event['reserved']
    # A worker lost between groups leaves its exact marginal cost unknown. Use
    # the full reservation as an upper bound for each standalone policy claim.
    if event.get("mode") == "snapshot" or event["action"] not in ("fit", "refit", "capture", "search"):
        return
    if state["arms"]:
        for arm in state["arms"].values():
            arm["cost"] += event["reserved"]
    else:
        state["setup_cost"] += event["reserved"]


def _resolve_refit_reference(s, action, settings):
    if action not in ("refit", "capture") or not isinstance(settings, dict) or "advice_id" not in settings:
        return settings, None
    advice = s.get("capture_recovery")
    if not advice or settings != {"advice_id": advice["advice_id"]}:
        raise ValueError("Supply the current SMAC3 advice_id alone in settings")
    key = "capture_settings" if action == "capture" else "settings"
    return advice[key], advice["advice_id"]


def _validate_proposal(s, db, action, settings, task, policy, expected_revision, mode="live"):
    integer(expected_revision, "expected_revision", 0)
    c = s["contract"]
    if mode not in ("snapshot", "live"):
        raise ValueError("Choose snapshot or live mode")
    if s.get("budget_review"):
        raise ValueError("Numerical work is paused for the mathematician's budget decision")
    extension = s.get("validation_extension")
    if extension and action != "recover" and (mode != "live" or action != "refit" or settings != extension["settings"]):
        raise ValueError("Continue supervised validation with the registered validation_extension settings")
    if action in ("fit", "refit") and c.get("discovery_protocol") == 3:
        from agenticdd import training_validation
        training_validation.check_recipe(s, settings)
        if not callable(getattr(policy, "validation_loss", None)):
            raise ValueError("This policy does not provide a validated supervised fit")
    if (action == "search" and mode == "live" and c.get("discovery_protocol") == 3
            and c["terminal_utility"]["kind"] == "best_score"
            and settings.get("group_size") != c["capture_policy"]["best_of_k"]):
        raise ValueError("Search group_size must match the preregistered best_of_k")
    recovery = s.get("capture_recovery")
    if mode == "snapshot" and (recovery or s["phase"] in CLOSED_CAPTURE_PHASES):
        raise ValueError("SMAC3 refit and capture must pass before any frozen search")
    if not s["pending"] and s["phase"] in CLOSED_CAPTURE_PHASES and not recovery:
        raise ValueError("Call suggest_capture_refit at the current revision before continuing")
    if recovery and not extension and action != "recover":
        required_action = "capture" if s["phase"] == "capture" else "refit"
        required_settings = recovery["capture_settings" if required_action == "capture" else "settings"]
        if action != required_action or settings != required_settings:
            raise ValueError(f"Capture recovery requires the advised {required_action} settings. "
                             "Use capture_recovery.apply from inspect_discovery.")
    if action == "search" and isinstance(settings, dict) and "shuffle_labels" in settings:
        if mode != "live" or not c.get("sibling_shuffle_benchmark") or settings.get("learn", True) is not True:
            raise ValueError("Standalone sibling shuffling requires contract-authorized live NFT learning")
    if mode == "snapshot":
        if action != "search" or "research" not in c or s["pending"]:
            raise ValueError("Only a research campaign may evaluate snapshot search recipes")
    elif action != "stop":
        validate_action(action, settings)
    if expected_revision != s["revision"] or (mode == "live" and action not in _actions(s)):
        raise ValueError("Stale revision or unavailable stage action")
    validate(c, task)
    if (s["task_version"], s["policy_version"]) != (task.version, policy.version):
        raise ValueError("Backend implementation version changed")
    if str(getattr(policy, "device", "adapter")) != s["device"]:
        raise ValueError("Registered device changed")
    if "admission" in s and s["admission"] != getattr(task, "admission", None):
        raise ValueError("Campaign requires its pinned and approved mathematical adapter")
    if mode == "snapshot":
        from agenticdd import development
        return development.proposal(s, task, settings)
    if action == "stop":
        def quote_next(stage, recipe):
            if stage in ("stop", "recover"):
                raise ValueError("Quote a paid next stage")
            physical = _validate_proposal(s, db, stage, recipe, task, policy, expected_revision)[1]
            return _paired_reservation(s, stage, recipe, physical)
        return campaign_objective.stop_reason(s, settings, quote=quote_next), 0
    if action == "search" and ("local_action" in settings or "learn" in settings):
        if not success.enabled(c):
            raise ValueError("Local choices and signal probes require an explicit success target")
        if "local_action" in settings:
            if "local_actions" not in c:
                raise ValueError("Choose a local action from a signed menu")
            option = local_actions.option(c, settings["local_action"])
            task.validate(option["repair"], s["sampler"].get("constraints", c["constraints"]))
    if "research" in c and action == "search" and settings["iterations"] > c["research"]["max_live_iterations"]:
        raise ValueError("Live block exceeds the registered iteration limit")
    if action == "capture" and s["phase"] == "search" and settings == s["sampler"]:
        raise ValueError("This sampler is already qualified")
    if action == "capture" and s["iterations"] and settings != s["sampler"] and not _sampler_tunable(s):
        raise ValueError("The sampler is fixed throughout a matched archive-search comparison")
    if action == "capture" and settings["sampler"] == "pcfm":
        constraints = settings.get("constraints", c["constraints"])
        task.validate(c["repair"], constraints)
        if "constraint_options" in c and constraints not in c["constraint_options"]:
            raise ValueError("Constraint choice is outside the mathematician’s contract")
        if c.get("discovery_protocol") == 3:
            from agenticdd.training_validation import source_rows
            objects = [r["object"] for r in source_rows(s)]
            for arm in s["arms"].values():
                objects.extend(arm["fit_lineage"][-1].get("added_objects", ()))
        else:
            objects = [r["object"] for r in s["data"]["train"]]
            for arm in s["arms"].values():
                objects.extend(arm["promoted"][k]["object"] for k in arm["trained_keys"])
        if not all(task.admissible(obj, constraints) for obj in objects):
            raise ValueError("PCFM constraints exclude fitted training examples")
    if hasattr(policy, "preflight") and action in ("fit", "refit", "capture", "search"):
        store = _Checkpoints(db)
        if action == "refit":
            for name in (name for name in s["arms"] if name in REFIT_ARMS):
                policy.preflight(
                    task, action, settings, previous=store.get(s["arms"][name]["checkpoint"])
                )
        elif action == "search":
            pairs = {(arm["checkpoint"], arm["reference"]) for arm in s["arms"].values()}
            for current, reference in pairs:
                policy.preflight(
                    task, action, settings, previous=store.get(current), reference=store.get(reference)
                )
        else:
            policy.preflight(task, action, settings)
    selected = None
    if "research" in c and action == "search":
        selected = _live_development_recipe(s, settings)
        if selected is None:
            raise ValueError("Live recipe has no compatible projection in the active development space")
    return selected, _reserve(s, action, settings)


def preview(root, action, settings, *, task, policy, expected_revision, mode="live"):
    """Check a candidate recipe and quote its reservation against a consistent campaign snapshot."""
    with closing(_db(root)) as db:
        db.execute("BEGIN")
        s = _load(db)
        task, policy = bind_runtime(s["contract"], task, policy)
        settings, advice_id = _resolve_refit_reference(s, action, settings)
        _, reservation = _validate_proposal(s, db, action, settings, task, policy, expected_revision, mode)
        reservation = _paired_reservation(s, action, settings, reservation, mode)
        remaining = numerical_budget(s) - s["spent"]
        plans = (capture_statistics.campaign_plans(s, settings) if action == "capture" and mode == "live"
                 and capture_statistics.enabled(s["contract"]) else None)
        from agenticdd.capture_recovery import infeasibility
        blocked = infeasibility(s, action, settings, plans=plans) if mode == "live" else None
        if blocked:
            reservation = 0
        controls = {"capture": ["zero_field_repair", "random_start_repair"], "search": list(campaign_arms(s["contract"])[1:])}
        return {
            "action": action,
            "settings": settings,
            **({"submitted_advice_id": advice_id} if advice_id is not None else {}),
            "revision": s["revision"],
            "contract_hash": s["contract_hash"],
            "remaining": remaining,
            "reservation_upper_bound": reservation,
            **({"capture_plans": plans} if plans is not None else {}),
            **({"capture_panel_infeasible": blocked} if blocked else {}),
            "affordable": reservation <= remaining,
            "controls": [] if mode == "snapshot" else controls.get(action, []),
            "mode": mode,
        }


def _check_forecast(research, action, forecast, reserved, *, targeted=False):
    if forecast is None and (not research or reserved == 0):
        return
    field = "expected_gain" if research or targeted else "nft_minus_frozen_classes"
    if (not research and not targeted and action != "search") or not reserved or not isinstance(forecast, dict) or set(forecast) != {field, "rationale"}:
        raise ValueError(f"A paid stage forecast requires {field} and rationale")
    prediction = forecast[field]
    if type(prediction) not in (int, float) or not math.isfinite(prediction):
        raise ValueError("Forecast a finite gain")
    if not isinstance(forecast["rationale"], str) or not forecast["rationale"].strip():
        raise ValueError("A forecast requires a nonempty rationale")


def _live_development_recipe(s, settings):
    from agenticdd import development
    from agenticdd.recipe_spaces import project
    envelope, active = development.spaces(s)
    sampler = s["sampler"]
    values = {**sampler, **settings}
    if sampler["sampler"] == "pcfm":
        options = s["contract"].get("constraint_options", [s["contract"]["constraints"]])
        constraints = sampler.get("constraints", s["contract"]["constraints"])
        if constraints in options:
            values["constraint_index"] = options.index(constraints)
    if settings.get("local_action", "default") != "default" and "local_action" not in envelope:
        return None
    effective = {k: values[k] for k in envelope if k in values}
    selection = project(envelope, active, effective)
    if selection is None and "local_action" in envelope and settings.get("local_action", "default") == "default":
        if "local_action" in effective:
            effective.pop("local_action")
        else:
            effective["local_action"] = "default"
        selection = project(envelope, active, effective)
    return selection


class _FrozenCheckpoints:
    def __init__(self, store):
        self.get = store.get


def _snapshot(s, event, task, policy, store):
    from agenticdd import development
    strategy = development.strategy(task)
    result = strategy.evaluate(
        deepcopy(event["effective_recipe"]), deepcopy(s["development_snapshot"]), event["context"]["horizon"],
        task=task, policy=policy, store=_FrozenCheckpoints(store), contract=deepcopy(s["contract"]))
    if (not isinstance(result, dict) or type(result.get("gate_pass")) is not bool
        or type(result.get("utility")) not in (float, int) or not math.isfinite(result["utility"])
        or type(result.get("cost")) is not int or not 0 < result["cost"] <= event.get("flow_reserved", event["reserved"])
        or not isinstance(result.get("receipts"), list) or not result["receipts"]):
        raise ValueError("Invalid bounded development trial result")
    if success.enabled(s["contract"]):
        receipts = result["receipts"]
        horizon = event["context"]["horizon"]
        if len(receipts) != horizon:
            raise ValueError("A frozen contract trial needs one witness receipt per draw")
        if type(strategy) is not development.FrozenParentStrategy:
            contract = s["contract"]
            verification = horizon * contract["costs"]["verify"]
            if result["cost"] + verification > event.get("flow_reserved", event["reserved"]):
                raise ValueError("Custom evaluation exceeded its reserved tariff before verification")
            for receipt in receipts:
                row = stages.verified(task, deepcopy(receipt["repaired"]), contract["invalid_reward"])
                fields = {"valid": "valid", "key": "key", "score": "verified_score", "witness": "witness"}
                if any(row[k] != receipt.get(v) for k, v in fields.items()):
                    raise ValueError("Development receipt disagrees with the contracted verifier")
                constraint = receipt.get("sampler_constraints", contract["constraints"])
                if constraint not in contract.get("constraint_options", [contract["constraints"]]):
                    raise ValueError("Development receipt uses an unregistered constraint")
                receipt["admissible"] = stages.satisfies_constraints(task, row, contract, constraint)
                if success.any_public_hit(contract):
                    receipt["object"] = row["object"]
            result["cost"] += verification
        estimate = success.frozen_gain(s["contract"], s["development_snapshot"], receipts)
        result["utility"] = estimate["gain"]
        result["target_reached"] = estimate["target_reached"]
        fraction = sum(row["admissible"] for row in receipts) / horizon
        result["gate_pass"] = result["gate_pass"] and fraction >= s["contract"]["research"]["minimum_valid_fraction"]
    encoded(result)
    return result


def _execute(s, event, task, policy, db):
    action, settings = event["action"], event["settings"]
    store = _Checkpoints(db)
    if event.get("mode") == "snapshot":
        result = _snapshot(s, event, task, policy, store)
        return result["cost"], result
    charged = event.get("flow_reserved", event["reserved"])
    if action == "baseline":
        stages.baseline(s, task)
        charged = len(s["baseline"]["rows"]) * s["contract"]["costs"]["repair_verify"] + s["baseline"].get("certificate_charge", 0)
    elif action in ("fit", "refit"):
        actual = stages.fit(s, task, policy, store, settings, action == "refit")
        if actual is not None:
            charged = actual
    elif action == "capture":
        stages.capture(s, task, policy, store, settings)
        if success.enabled(s["contract"]):
            panel = s["capture"][-1]
            draws = (len(panel["by_policy"]) + 1) * panel["capture_trials"]
            charged = draws * stages.draw_cost(s["contract"], settings) + panel["certificate_charge"]
        if (s["contract"].get("discovery_protocol") != 3 and "research" in s["contract"] and s["phase"] == "search"
                and (success.enabled(s["contract"]) or s.get("development_snapshot", {}).get("fit") != s["fits"])):
            from agenticdd import development
            development.freeze(s, task)
    elif action == "search":
        previous_cost = sum(a["cost"] for a in s["arms"].values())
        stages.search(s, task, policy, store, settings)
        charged = sum(a["cost"] for a in s["arms"].values()) - previous_cost
    elif action == "stop":
        s["phase"] = "stopped"
    if not 0 <= charged <= event.get("flow_reserved", event["reserved"]):
        raise RuntimeError("Stage exceeded reserved units")
    return charged, None


def _finish(s, event):
    if success.enabled(s['contract']) and s['arms']:
        s['comparison'] = comparator.compare_arms(s)
    campaign_objective.record(s, event)
    s["history"].append(event)
    s["pending"] = None


def advance(root, action, settings, *, task, policy, expected_revision, forecast=None, mode="live"):
    """Reserve and settle one bounded stage; replay interrupted research stages under the original reservation."""
    if not (Path(root) / "discovery.sqlite3").exists():
        raise FileNotFoundError(root)
    with _writer(root), closing(_db(root)) as db:
        s = _load(db)
        c = s["contract"]
        task, policy = bind_runtime(c, task, policy)
        research = "research" in c
        settings, advice_id = _resolve_refit_reference(s, action, settings)
        selected, flow_reserve = _validate_proposal(s, db, action, settings, task, policy, expected_revision, mode)
        from agenticdd.capture_recovery import infeasibility, settle_infeasible
        blocked = infeasibility(s, action, settings) if mode == "live" else None
        if blocked:
            return settle_infeasible(db, s, blocked, action, settings, forecast=forecast, advice_id=advice_id)
        reserve = _paired_reservation(s, action, settings, flow_reserve, mode)
        _check_forecast(research, action, forecast, reserve, targeted=success.enabled(c))
        recovering = action == "recover"
        if recovering:
            event = s["pending"]
            s["revision"] += 1
            if not research and not success.any_public_hit(c) and not event.get("refit_advice"):
                _attribute_failed_cost(s, event)
                _finish(s, dict(**event, outcome="interrupted", charge="reserved upper bound retained"))
                _save(db, s)
                return _summary(s)
        else:
            remaining = numerical_budget(s) - s["spent"]
            if reserve > remaining:
                if action == "capture" and s.get("capture_recovery"):
                    from agenticdd.capture_recovery import hold_for_review
                    hold_for_review(db, s, reserve)
                    return _summary(s)
                raise ValueError(f"Action requires up to {reserve} units; only {remaining} remain")
            event = dict(action=action, settings=deepcopy(settings), mode=mode, reserved=reserve,
                         revision=expected_revision, contract_hash=s["contract_hash"], contract_version=c["version"])
            if 'nevergrad' in s or success.any_public_hit(c):
                event['flow_reserved'] = flow_reserve
            if action == "capture" and capture_statistics.enabled(c):
                event["capture_entropy"] = secrets.token_hex(32)
            if success.enabled(c) and action == 'capture':
                event['arm_costs_before'] = {name: arm['cost'] for name, arm in s['arms'].items()}
            event["id"] = digest([s["contract_hash"], s["data_hash"], expected_revision, mode, action, settings])
            if s.get("capture_recovery"):
                event["refit_advice"] = deepcopy(s["capture_recovery"])
            if advice_id is not None:
                event["submitted_advice_id"] = advice_id
            from agenticdd.llm.host import current_tool_call
            if current_tool_call() is not None:
                event["marvin_call"] = deepcopy(current_tool_call())
            if forecast is not None:
                event["forecast"] = deepcopy(forecast)
            if action == "stop" and selected is not None:
                event["stop_reason"] = selected
            if research and action == "search":
                from agenticdd import development
                proposal = settings if mode == "snapshot" else selected
                event["decision"] = development.decision(s, proposal)
                event["context"] = deepcopy(s["development_context"])
                event["space_version"] = s.get("space_version", 1)
                if mode == "snapshot":
                    event["effective_recipe"] = selected
            s["spent"] += reserve
            s["pending"] = event
            s["revision"] += 1
            _save(db, s)
        start = time.monotonic()
        old_utility = campaign_objective.value(s)
        first_certificate = len(s["certificates"])
        try:
            designated = c.get('terminal_utility', {}).get('arm')
            previous_arm = s['arms'].get(designated, {}).get('cost')
            shared = c.get("discovery_protocol") == 3
            if shared:
                action_cursor = db.execute("SELECT COALESCE(MAX(id),0) FROM actions").fetchone()[0]
                ng_before = len(s.get("nevergrad", {}).get("rows", ()))
            charged, result = _execute(s, event, task, policy, db)
            standalone = charged
            if success.enabled(c) and event.get('mode') == 'snapshot':
                s['tuning_cost'] = s.get('tuning_cost', 0) + charged
            elif previous_arm is not None and event['action'] in ('refit', 'capture', 'search'):
                standalone = s['arms'][designated]['cost'] - previous_arm
            ng_charge = comparator.continue_to_cost(s, standalone, task)
            if shared:
                from agenticdd import shared_buffer
                shared_buffer.publish(s, db, task, event, result, ng_before, action_cursor)
                if event["action"] == "capture" and research and s["phase"] == "search":
                    from agenticdd import development
                    development.freeze(s, task)
            public_hit = success.check_public_hit(s, event, result, available=event['reserved'] - charged - ng_charge)
            verification = c['costs']['verify'] if public_hit is not None else 0
            total = charged + ng_charge + verification
            if total > event['reserved']:
                raise RuntimeError('Paired comparison exceeded its reservation')
            s["spent"] -= event["reserved"] - total
            completed = dict(event, charged=total, outcome=s["phase"], wall_seconds=time.monotonic() - start)
            if public_hit is not None:
                completed["public_verification_charge"] = verification
                if public_hit['ledger'] == 'snapshot':
                    s['snapshot_certificates'][-1]['cost'] = s['spent']
            if 'nevergrad' in s:
                completed.update(flow_charge=standalone, control_charge=charged - standalone, nevergrad_charge=ng_charge)
            if success.enabled(c) and (event.get("mode") == "live" or public_hit is not None) and event["action"] != "stop":
                success.settle(s, first_certificate, completed, public_hit)
            if recovering:
                completed["recovered"] = True
            if event["action"] == "capture" or s["phase"] == "target_reached":
                s.pop("capture_recovery", None)
            if result is not None:
                completed["result"] = result
            if "forecast" in event and (research or success.enabled(c)):
                current = campaign_objective.value(s)
                observed = result["utility"] if result is not None else (
                    float(score_value(current) - score_value(old_utility)) if current is not None and old_utility is not None else None)
                completed["forecast_outcome"] = dict(observed_gain=observed, observed_minus_predicted=(
                    observed - event["forecast"]["expected_gain"] if observed is not None else None))
            elif "forecast" in event:
                comparison = s["comparison"]
                observed = comparison["nft_quality_keys"] - comparison["frozen_quality_keys"]
                completed["forecast_outcome"] = {
                    "common_cost_horizon": comparison["common_cost_horizon"],
                    "observed_nft_minus_frozen_classes": observed,
                    "observed_minus_predicted": observed - event["forecast"]["nft_minus_frozen_classes"],
                }
            _finish(s, completed)
            _save(db, s)
        except Exception as exc:
            db.rollback()
            original = _load(db)
            if recovering:
                original["revision"] += 1
            _attribute_failed_cost(original, event)
            if event["action"] == "refit":
                original.pop("capture_recovery", None)
            failed = dict(event, charged=event["reserved"], outcome="failed", error=type(exc).__name__ + ": " + str(exc),
                          wall_seconds=time.monotonic() - start)
            if recovering:
                failed["recovered"] = True
            _finish(original, failed)
            _save(db, original)
            raise
        return _summary(s)


def replay_certificate(root, index, *, task=None, arm="campaign"):
    """Recheck a saved witness, its scored action and the observed baseline cost bound."""
    from agenticdd.contract import score_value
    from agenticdd.development import historical_constraints, live_constraints_at
    from agenticdd.problems import get_task

    integer(index, "certificate index", 0)
    with closing(_db(root)) as db:
        db.execute("BEGIN")
        s = _load(db)
        c = s["contract"]
        certificates = success.certificates_for(s, arm)
        if index >= len(certificates):
            raise ValueError('Unknown certificate')
        certificate = certificates[index]
        if s.get("admission"):
            from agenticdd import admission
            task = admission.resolve(c, s["admission"])
        elif task is None:
            task = get_task(c["task"])
        validate(c, task)
        if task.version != s["task_version"] or certificate["contract"] != s["contract_hash"]:
            raise ValueError("Certificate contract or verifier changed")
        if arm == 'nevergrad':
            return comparator.verify(s, db, index, task)
        if arm == 'snapshot':
            return success.replay_snapshot(s, index, task)
        if success.enabled(c):
            return success.replay(s, db, index, task, ledger_arm=arm)
        origin = (certificate["iteration"], certificate["group"], certificate["occurrence"])
        known = {r["key"] for entries in s["data"].values() for r in entries}
        binary_reward = reward_mode(c) == "qualifying_new_class"
        snapshot = set(known)
        _, sampler_by_iteration = historical_constraints(s)
        prior = []
        row = None
        for (body,) in db.execute(
            "SELECT body FROM actions WHERE arm=? ORDER BY id", (certificate["arm"],)
        ):
            record = json.loads(body)
            if binary_reward and record["iteration"] < origin[0]:
                prior_constraints = live_constraints_at(sampler_by_iteration, record)
                if record.get("archive_admitted"):
                    snapshot.add(record["key"])
                if s.get("admission"):
                    prior.append((record, prior_constraints))
            if (record["iteration"], record["group"], record["occurrence"]) == origin:
                row = record
                break
        if row is None:
            raise ValueError("Certificate has no matching raw action")
        candidate = stages.repaired(task, c, row["raw"], row["repair_seed"], retain_input=True)
        receipt_keys = {
            "valid": "valid",
            "key": "key",
            ("verified_score" if "verified_score" in row else "reward"): "score",
            "repaired": "object",
            "witness": "witness",
        }
        if any(row[left] != candidate[right] for left, right in receipt_keys.items()) or any(
            k in row and row[k] != candidate[k] for k in ("repaired_input", "contract_version", "contract_hash")
        ):
            raise ValueError("Saved action outcome disagrees with the verified repair")
        constraints = live_constraints_at(sampler_by_iteration, row)
        if s.get("admission"):
            independent_known, independent_snapshot = admission.replay_class_claim(
                c, s["admission"]["installation"], task, s["data"], s["data_hash"],
                s["baseline"]["rows"], prior, row, candidate)
            if (independent_known, independent_snapshot) != (known, snapshot):
                raise ValueError("Independent witness replay disagrees with archive membership")
        if binary_reward:
            if (
                not candidate["valid"] or row.get("verified_score") != candidate["score"]
                or row["reward"] != 1 or row.get("snapshot_sha256") != digest(sorted(snapshot))
                or candidate["key"] in snapshot or candidate["key"] == row["parent_key"]
                or not stages.satisfies_constraints(task, candidate, c, constraints)
            ):
                raise ValueError("Saved action reward disagrees with its qualifying archive snapshot")
        elif row["reward"] != candidate["score"]:
            raise ValueError("Saved action outcome disagrees with the verified repair")
        rechecked = stages.verified(task, certificate["object"], c["invalid_reward"])
        if any(certificate[k] != v or candidate[k] != v for k, v in rechecked.items()):
            raise ValueError("Repair or independent witness replay disagreed")
        bar = score_value(c["quality_bar"])
        if not candidate["valid"] or candidate["key"] in known or score_value(candidate["score"]) < bar:
            raise ValueError("Witness fails the contracted novelty or quality requirement")
        bound = 0
        censored = True
        from agenticdd.contract import seed_for

        for i, trial in enumerate(s["baseline"]["rows"]):
            bound += c["costs"]["repair_verify"]
            expected_seed = seed_for(c, "baseline", i)
            repair_seed = seed_for(c, "baseline-repair", i)
            raw = task.random_start(expected_seed)
            if expected_seed != trial["seed"] or repair_seed != trial["repair_seed"] or raw != trial["raw"]:
                raise ValueError("Baseline draw or repair seed disagreed")
            result = stages.repaired(task, c, raw, repair_seed, retain_input=True)
            if any(trial.get(k) != result[k] for k in ("valid", "score", "object", "key", "witness")) or any(
                k in trial and trial[k] != result[k] for k in ("repaired_input", "contract_version", "contract_hash")
            ):
                raise ValueError("Baseline repair replay disagreed")
            # Legacy baselines omitted stop_on and used only the shaping mode's admissibility rule.
            if result["key"] not in known and stages.baseline_quality(
                result, c, task, require_admissible=s["baseline"].get("stop_on") == "first_novel_quality_trial"
            ):
                censored = False
                break
        cost = row["cost"] + c["costs"]["verify"]
        if (
            cost != certificate["cost"]
            or bound != certificate["baseline_cost_bound"]
            or censored != certificate["baseline_right_censored"]
            or cost >= bound
        ):
            raise ValueError("The recorded action cost does not beat the replayed baseline")
        return dict(
            verified=True,
            index=index,
            arm=certificate["arm"],
            contract=s["contract_hash"],
            cost=cost,
            baseline_cost_bound=bound,
            baseline_right_censored=censored,
            **candidate,
        )
