"""Mathematician registration, operator replay, and the bounded Marvin interface."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from agenticdd.llm import host
from agenticdd.llm.provider import PROVIDERS, add_run_arguments, get_client

from agenticdd import cycle, public_contract
from agenticdd.contract import CLOSED_CAPTURE_PHASES, READABLE_ARMS
from agenticdd.problems import example_contract, generate_data, get_task
from agenticdd.simulators import read_receipt, simulate_nevergrad


def schema(name, description, properties=None, required=()):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties or {},
            "required": list(required),
            "additionalProperties": False,
        },
    }


ACTION_FIELDS = {
    "action": {"type": "string"},
    "settings": {"type": "object"},
    "expected_revision": {"type": "integer"},
}


TOOLS = [
    schema("suggest_capture_refit", "Ask SMAC3 for a supervised refit and capture recipe after a failed capture.",
           {"expected_revision": {"type": "integer", "minimum": 0}}, ("expected_revision",)),
    schema(
        "inspect_discovery",
        "Inspect the verified initial training source, phase, available actions, budget and control comparisons.",
    ),
    schema(
        "preview_discovery",
        "Validate a proposed stage against this revision and quote its budget reservation without executing it.",
        ACTION_FIELDS, tuple(ACTION_FIELDS),
    ),
    schema(
        "diagnose_discovery",
        "Summarize parent, raw action and repaired outcomes on a bounded page of saved occurrences.",
        {"arm": {"enum": list(READABLE_ARMS)}, "offset": {"type": "integer", "minimum": 0},
         "limit": {"type": "integer", "minimum": 1, "maximum": 1024}},
    ),
    schema(
        "advance_discovery",
        "Run one permitted numerical stage. A search may forecast the cumulative NFT minus frozen "
        "qualifying-class count at the common cost horizon after this block.",
        {**ACTION_FIELDS, "forecast": {
            "type": "object",
            "properties": {"nft_minus_frozen_classes": {"type": "number"}, "rationale": {"type": "string"}},
            "required": ["nft_minus_frozen_classes", "rationale"],
            "additionalProperties": False,
        }},
        tuple(ACTION_FIELDS),
    ),
    schema(
        "read_discovery_evidence",
        "Read actions, archive, capture or certificates for a configured live arm. Omit arm for campaign-wide "
        "history or baseline. The snapshot and nevergrad arms support actions and available certificates. "
        "The campaign arm supports certificates only. Snapshot actions span all completed frozen trials in "
        "order. Start with limit=1 to 4 for receipts or witnesses and use offset to continue.",
        {
            "kind": {"enum": ["actions", "archive", "certificates", "history", "capture", "baseline", "buffer"]},
            "arm": {"enum": [*READABLE_ARMS, "nevergrad", "snapshot", "campaign"]},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
        },
        ("kind",),
    ),
]

PROMPT = """You are the mathematician’s Marvin. Use the registered Flow-TTD instrument and exact verifier. Inspect the initial training source and its quality counts before selecting a fit. Use preview_discovery to compare the cost and legality of proposed settings at the same revision. A quote is an upper bound on the numerical reservation. Use diagnose_discovery to compare observed repair gains and controls. Read the page denominator, stage score definitions and missing evidence before interpreting a change. A search may include a prospective forecast of the cumulative NFT minus frozen distinct qualifying classes at the next common cost horizon and a rationale. Compare its recorded signed error after the block. The mathematician owns the contract and its budgets. A revision identifies one stage decision. Marvin settings for baseline and stop are {}. Fit and refit require updates, batch_size, width, depth and lr; set fields accept heads (default 8). Capture requires sampler (categorical for a categorical policy, otherwise midpoint or pcfm) and steps; PCFM optionally accepts constraints supported by the adapter. Every fitted example must satisfy them. Search requires radius (0,1], groups, group_size (>=2), iterations, lr, nft_beta and nft_reference_coefficient. Specify a scientific reason when explaining your decisions. Inspect source and control rates and cost before proposing another fit. The capture gate applies to sampler followed by the frozen repair. The frozen control runs the same archive search. Only the host can certify discoveries and add verified data. Report empirical evidence, censoring, failures and uncertainty. A changed mathematical contract requires separate registration by the mathematician."""


def _read(path):
    return json.loads(Path(path).read_text())


def _task(contract, admission=None):
    from agenticdd.policy_tasks import policy_task
    if admission:
        from agenticdd.admission import resolve
        task = resolve(contract, admission)
    else:
        task = get_task(contract["task"])
    return policy_task(contract, task)


def _runtime(root):
    from agenticdd.policy import FlowPolicy

    state = cycle.state(root)
    task = _task(state["contract"], state.get("admission"))
    return task, FlowPolicy.for_task(task, state["device"])


# Only the public draw and verification fields have a meaning across external strategies.
_SNAPSHOT_RECEIPT_FIELDS = (
    "raw", "repaired", "object", "valid", "admissible", "key", "verified_score", "witness",
    "parent_key", "seed", "repair_seed", "sampler_constraints", "contract_version", "contract_hash",
    "local_action", "move_output", "local_action_cost",
)


def _snapshot_action_page(root, offset, limit):
    rows = []
    total = 0
    for event in cycle.state(root)["history"]:
        if (event.get("mode") != "snapshot" or event["action"] != "search"
                or event.get("outcome") in {"failed", "interrupted"} or "result" not in event):
            continue
        receipts = event["result"]["receipts"]
        first = max(0, offset - total)
        stop = min(len(receipts), offset + limit - total)
        for index in range(first, stop):
            receipt = receipts[index]
            public = receipt if isinstance(receipt, dict) else {}
            row = {key: public[key] for key in _SNAPSHOT_RECEIPT_FIELDS if key in public}
            rows.append(dict(row, trial_id=event["id"], revision=event["revision"],
                             trial_offset=index, trial_total=len(receipts)))
        total += len(receipts)
    return dict(kind="actions", arm="snapshot", total=total, offset=offset, rows=rows)


def page(root, kind, arm="nft", offset=0, limit=8):
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 32
        or arm not in (*READABLE_ARMS, "nevergrad", "snapshot", "campaign")
    ):
        raise ValueError("Invalid evidence page")
    if kind == "buffer":
        from contextlib import closing
        from agenticdd import shared_buffer
        with closing(cycle._db(root)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='public_draws'").fetchone():
                raise ValueError("Shared buffer requires discovery protocol 3")
            return shared_buffer.page(db, offset, limit)
    if arm == "snapshot":
        if kind == "actions":
            return _snapshot_action_page(root, offset, limit)
        if kind != "certificates":
            raise ValueError("Snapshot evidence supports actions and certificates")
    if arm == "campaign" and kind != "certificates":
        raise ValueError("Campaign evidence supports certificates only")
    if kind == "actions" and arm != "nevergrad":
        return cycle.action_page(root, arm, offset, limit)
    s = cycle.state(root)
    a = s["arms"].get(arm, {})
    if arm == 'nevergrad':
        if 'nevergrad' not in s or kind not in ('actions', 'certificates'):
            raise ValueError('Nevergrad evidence includes only its public continuation actions and certificates')
        rows = s['nevergrad']['rows' if kind == 'actions' else 'certificates']
    elif kind == "archive":
        rows = list(a.get("archive", {}).values())
    elif kind == 'certificates' and 'target' in s['contract'].get('terminal_utility', {}):
        from agenticdd.success import certificates_for
        rows = certificates_for(s, arm)
    elif kind in ('certificates', 'history'):
        rows = s[kind]
    elif kind == "baseline":
        rows = s["baseline"]["rows"] if s["baseline"] else []
    elif kind == "capture":
        panels = s["capture"]
        rows = []
        for i, panel in enumerate(panels[offset : offset + limit], start=offset):
            group = panel["by_policy"][panel["arm_checkpoints"][arm]]
            row = dict(fit=panel.get("fit_round", i + 1), source_rate=panel["source_rate"],
                       zero_rate=panel["zero_rate"], baseline_rate=panel["baseline_rate"],
                       passes=panel["passes"][arm], diagnostics=group["diagnostics"])
            if "distribution_by_arm" in panel:
                decision = panel["distribution_by_arm"][arm]
                row.update(look=decision["registration"]["look"], distribution=decision)
                if "diagnostics" in decision:
                    row["diagnostics"] = decision["diagnostics"]
            rows.append(row)
        return dict(kind=kind, arm=arm, total=len(panels), offset=offset, rows=rows)
    else:
        raise ValueError("Unknown evidence kind")
    return {
        "kind": kind,
        "arm": arm,
        "total": len(rows),
        "offset": offset,
        "rows": rows[offset : offset + limit],
    }


def _diagnose(root, arm="nft", offset=0, limit=128):
    from agenticdd.diagnostics import diagnose

    return diagnose(root, arm=arm, offset=offset, limit=limit)


def _refit_advice_tool(root):
    manifest = root / "host" / "session.json"
    if not manifest.is_file():
        return "suggest_capture_refit"
    names = {tool["name"] for tool in _read(manifest)["tools"]}
    return next((name for name in ("suggest_capture_refit", "preview_discovery", "advance_discovery")
                 if name in names), None)


def _session_advice(root, result):
    """Present the invocation using the attached marvin's immutable tool schema."""
    advice = result if "apply" in result else result.get("capture_recovery")
    manifest = root / "host" / "session.json"
    if advice and "apply" in advice and manifest.is_file():
        if any(tool["name"] in ("preview_discovery", "advance_discovery")
               and "mode" in tool["input_schema"].get("required", ()) for tool in _read(manifest)["tools"]):
            advice["apply"]["mode"] = "live"
    return result


def handlers(root):
    from agenticdd import move_cli, move_study, recipe_study
    if (root / move_study.STATE).is_file():
        return move_cli.handlers(root)
    if (root / recipe_study.STATE).is_file():
        return {
            "inspect_discovery": lambda: recipe_study.snapshot(root),
            "suggest_discovery_recipe": lambda: recipe_study.advice(root),
            "predict_discovery_recipe": lambda radius: recipe_study.advice(root, radius),
            "evaluate_discovery_recipe": lambda radius, expected_revision: recipe_study.evaluate(root, radius, expected_revision),
        }
    task, policy = _runtime(root)
    advice_tool = _refit_advice_tool(root)

    def suggest(expected_revision):
        return _session_advice(root, cycle.suggest_refit(root, expected_revision))

    def preview(action, settings, expected_revision, mode="live"):
        # Older immutable session manifests expose preview but lack suggest_capture_refit.
        if action == "refit" and settings == {} and mode == "live":
            return suggest(expected_revision)
        return cycle.preview(root, action, settings, task=task, policy=policy,
                             expected_revision=expected_revision, mode=mode)

    def advance(action, settings, expected_revision, forecast=None, mode="live"):
        # The first contracted session schema only advertised advance. Preserve its paid entry point
        # for every nonempty recipe and reserve the empty request for advice on those manifests alone.
        if (advice_tool == "advance_discovery" and host.current_tool_call() is not None
                and action == "refit" and settings == {} and mode == "live" and forecast in (None, {})):
            return suggest(expected_revision)
        result = cycle.advance(root, action, settings, task=task, policy=policy,
                               expected_revision=expected_revision, forecast=forecast, mode=mode)
        return _session_advice(root, result)

    def inspect():
        result = _session_advice(root, cycle.inspect(root))
        if result["phase"] in CLOSED_CAPTURE_PHASES:
            if result.get("required_tool"):
                result["required_tool"] = advice_tool
            result["refit_advice"] = _capture_recovery_instruction(result, advice_tool)
        return result

    extra = {}
    if "research" in cycle.state(root)["contract"]:
        from agenticdd import development
        extra = {
            "suggest_discovery_recipe": lambda: development.advice(root),
            "predict_discovery_recipe": lambda recipe: development.predict(root, recipe),
            "recipe_diagnostics": lambda: development.advice(root, diagnostics=True),
            "set_recipe_space": lambda space, expected_revision: development.set_space(root, space, expected_revision),
        }
    return {
        **extra,
        "inspect_discovery": inspect,
        "suggest_capture_refit": suggest,
        "diagnose_discovery": lambda **kw: _diagnose(root, **kw),
        "preview_discovery": preview,
        "read_discovery_evidence": lambda **kw: page(root, **kw),
        "advance_discovery": advance,
    }


def _capture_recovery_instruction(state, advice_tool="suggest_capture_refit"):
    if state.get("stop_reason") or state.get("budget_review") or state.get("available_actions") == ["recover"]:
        return None
    phase = state["phase"]
    if phase == "refit" and state.get("validation_extension"):
        return ("The held-out loss has not plateaued. Continue with the same "
                "validation_extension.settings and current revision using advance_discovery. "
                "If the extension is unaffordable, call suggest_capture_refit for budget review.")
    advice = state.get("capture_recovery")
    if phase in CLOSED_CAPTURE_PHASES and not advice:
        if advice_tool is None:
            return "This session has no tool for requesting refit advice. The operator can use discovery suggest-refit."
        arguments = ('action="refit", settings={} and the current expected_revision'
                     if advice_tool != "suggest_capture_refit" else "the current expected_revision")
        return (f"Call {advice_tool} with {arguments} for a zero-cost SMAC3 quote. The host will "
                "return the recipe or request an operator budget decision before any refit is run.")
    if advice and (phase in CLOSED_CAPTURE_PHASES or phase == "capture"):
        action, key = ("capture", "capture_settings") if phase == "capture" else ("refit", "settings")
        if advice.get("apply"):
            return (f"Use advance_discovery for {action} with the arguments in capture_recovery.apply. "
                    "Supply the forecast required by this contract.")
        return (f"Call advance_discovery with action={action!r} using capture_recovery.{key} from "
                "inspect_discovery and its current revision. Supply the forecast required by this contract.")
    return None


def _context_summary(root, campaign):
    """Public instrument state for a shortened provider history, without per-trial rows."""
    if not campaign:
        from agenticdd import move_study, recipe_study
        if (root / move_study.STATE).is_file():
            return move_study.inspect(root, for_context=True)
        return {key: value for key, value in recipe_study.snapshot(root).items() if key != "history"}
    state = _session_advice(root, cycle.inspect(root, include_report_certificate=True))
    fields = ("contract_hash", "phase", "revision", "available_actions", "snapshot_actions", "required_tool",
              "spent", "budget", "remaining", "budget_review", "last_budget_decision", "utility", "terminal_utility",
              "policy_version", "capture_rule", "validation_extension", "fit_validation", "minimum_fit_updates", "last_fit_validation", "source_sizing", "public_buffer", "stop_reason", "certificates", "fit_rounds", "iterations", "training_source", "capture", "capture_recovery",
              "baseline", "comparison", "nevergrad_comparison", "development_context", "report_certificate")
    summary = {key: state[key] for key in fields if key in state}
    if "required_tool" in summary:
        summary["required_tool"] = _refit_advice_tool(root)
    summary["arms"] = {name: {key: arm[key] for key in ("checkpoint", "dataset_version", "cost", "draws", "updates")}
                       for name, arm in state["arms"].items()}
    if state["pending"]:
        summary["pending"] = {key: state["pending"][key] for key in ("id", "action", "mode", "revision", "reserved")
                              if key in state["pending"]}
    return summary


def session_command(root, op, *, packet=None, message=None, base_url=None, context_window=None, completion_reserve=0):
    from agenticdd.move_cli import published_result

    path = root / "host"
    campaign = (root / "discovery.sqlite3").is_file()
    hold = {"budget_review": lambda: cycle.inspect(root).get("budget_review")} if campaign else {}
    boundary = dict(hold, last_budget_decision=lambda: cycle.inspect(root).get("last_budget_decision")) if campaign else {}
    def report_ready():
        state = cycle.inspect(root)
        # Contracted terminal-utility summaries always carry stop_reason, including when it is None.
        if "stop_reason" in state:
            return state.get("stop_reason") is not None
        return (state["phase"] not in (*CLOSED_CAPTURE_PHASES, "awaiting_budget_review")
                and not (state["phase"] == "capture" and state.get("capture_recovery")))

    report_guard = {"report_ready": report_ready,
                    "recovery_instruction": lambda: _capture_recovery_instruction(
                        cycle.inspect(root), _refit_advice_tool(root))} if campaign else {}
    if op == "inspect":
        table = handlers(root)
        return (table.get("inspect_move_trial") or table["inspect_discovery"])()
    if op == "request":
        return host.request_turn(path, **boundary)
    if op == "status":
        return published_result(root, host.status(path, **boundary))
    if op == "steer":
        return host.steer(path, message, **boundary)
    if op == "respond":
        response = _read(packet)
        result = host.submit_turn(
            path,
            request_id=response["request_id"],
            response=response["response"],
            provenance=response.get("provenance"),
            handlers=handlers(root), **report_guard, **boundary,
        )
        return published_result(root, result)
    if op == "run":
        m = _read(path / "session.json")
        if m["transport"] != "provider":
            raise ValueError("Provider mode is required for run")
        current = host.status(path, **hold)
        if current["status"] == "awaiting_budget_review":
            return current
        result = host.run_provider(
            path, get_client(m["provider"], m["model"], base_url=base_url), handlers(root),
            context_window=context_window, completion_reserve=completion_reserve,
            context_summary=lambda: _context_summary(root, campaign), **report_guard, **boundary,
        )
        return published_result(root, result)
    raise ValueError("Unsupported marvin operation")


RESEARCH_PROMPT = """You operate the contract-approved discovery campaign. Inspect its phase and budget.
Preview and advance use action, settings, expected_revision and mode. For every paid action submit
forecast={expected_gain: number, rationale: string} before dispatch. Run the registered baseline,
fit and capture. After a passed capture, consult suggest_discovery_recipe, predict_discovery_recipe
and recipe_diagnostics. Discount forecasts while trusted is false. Use mode=snapshot, action=search
for a metered development trial from the frozen checkpoint, and mode=live for an actual search block.
For baseline use empty settings. Fit requires updates, batch_size, width, depth and lr.
Capture requires sampler and steps. For a frozen search, explicitly set mode=snapshot on both
preview and advance. Its settings contain only the ConfigSpace recipe. Live search uses the FlowTTD settings.
Only frozen search snapshots train the search-recipe adviser. Settled capture panels inform the supervised-refit adviser.
Reconfiguration changes eligible settings within the authorized space.
To deploy a different sampler, commit a live capture with its steps and constraints and check its gate.
Inspect terminal utility and the matched controls. Stop with the registered marginal gain or budget
reason when it applies. Stop settings examples are {"reason":"marginal_gain","forecast_gain_per_cost":0,
"rationale":"Explain the forecast"} and {"reason":"budget","next_stage":"search","next_recipe":<full live settings>}.
After a failed, saturated or inconclusive capture, request a refit proposal. A numerical budget review
belongs to the operator. Report checked evidence and charge. Consult your contract for controller defaults."""


TARGET_PROMPT = """The contract specifies the terminal utility, target, equivalence and mathematical reward.
Inspect the current utility, available actions, budget, controls and public certificates. The host checks
every public stage against that same target. In phase target_reached, report the witness or collection,
its generating stage and the settled cost. A failed capture gate can still yield a mathematical discovery.
When the contract sets stop_scope to any_public_hit, read the certificate at stop_reason.certificate_index
from stop_reason.ledger. The utility trajectory still measures the designated arm. Attribute the public
witness to the arm and stage named in the stop receipt.
Each search block uses radius, groups, group_size, iterations, lr, nft_beta and nft_reference_coefficient.
Inspect local_actions for approved moves, repair settings and per-draw tariffs. Select local_action in a trial or live block. A block with learn=false samples and verifies without
updating the weights. Inspect mixed_groups and all_tie_groups before buying more learning. Only informative groups enter the update.
Use the paired Nevergrad and frozen comparisons only when listed. Distinguish each method’s cost and
findings from the whole campaign charge. Report empirical learning evidence separately from certified objects."""


def marvin_tools(*, adviser=True):
    import copy
    tools = copy.deepcopy(TOOLS)
    for tool in tools:
        if tool["name"] in ("advance_discovery", "preview_discovery"):
            props = tool["input_schema"]["properties"]
            props["mode"] = {"enum": ["snapshot", "live"]}
            if adviser:
                tool["input_schema"]["required"].append("mode")
                props["mode"].update(default="live", description="Choose live for campaign stages or snapshot for a frozen recipe trial.")
                props["settings"]["description"] = (
                    'For a frozen trial set action="search" and mode="snapshot". Pass the recipe object from '
                    'suggest_discovery_recipe as settings, or change values within its ConfigSpace. '
                    'For mode="live", supply the fields required by the numerical stage.'
                )
            if tool["name"] == "advance_discovery":
                props["forecast"] = {"type": "object", "properties": {
                    "expected_gain": {"type": "number"}, "rationale": {"type": "string"}},
                    "required": ["expected_gain", "rationale"], "additionalProperties": False}
                tool["description"] = "Commit one bounded stage against a revision. Paid stages require a forecast."
    if not adviser:
        for tool in tools:
            if tool["name"] == "advance_discovery":
                tool["description"] = "Commit one stage. An optional forecast predicts gain in the registered utility."
        return tools
    return tools + [
        schema("suggest_discovery_recipe", "Ask SMAC3 for a development recipe on the current frozen panel."),
        schema("predict_discovery_recipe", "Predict pass probability and conditional utility.",
               {"recipe": {"type": "object"}}, ("recipe",)),
        schema("recipe_diagnostics", "Check grouped validation, interval coverage and forecast trust."),
        schema("set_recipe_space", "Version the active ConfigSpace within its authorized domain.",
               {"space": {"type": "object"}, "expected_revision": {"type": "integer"}}, ("space", "expected_revision")),
    ]


def attach(root, model, provider, max_steps, *, append_only_limits=False):
    from agenticdd import move_cli, move_study, recipe_study
    if (root / move_study.STATE).is_file():
        return move_cli.session(root, model, provider, max_steps, append_only_limits)
    if (root / recipe_study.STATE).is_file():
        radius = {"radius": {"type": "number", "minimum": 0.01, "maximum": 0.28}}
        tools = [
            schema("inspect_discovery", "Inspect development measurements, the best observed recipe, and remaining budget."),
            schema("suggest_discovery_recipe", "Propose a development radius using SMAC3."),
            schema("predict_discovery_recipe", "Ask SMAC3 for a development-utility forecast at a chosen radius.", radius, ("radius",)),
            schema("evaluate_discovery_recipe", "Charge one development evaluation at the current revision.",
                   {**radius, "expected_revision": {"type": "integer", "minimum": 0}}, ("radius", "expected_revision")),
        ]
        prompt = ("You are Marvin. SMAC3 is your outer recipe optimizer for the registered N=21 "
                  "frozen checkpoints. Inspect the incumbent and budget. Use suggest_discovery_recipe to ask "
                  "SMAC3 for a radius, or predict_discovery_recipe to assess a radius of your own. "
                  "Choose whether to stop or commit one radius with evaluate_discovery_recipe at the current "
                  "revision. The host saves the prospective forecast. Every completed evaluation informs "
                  "SMAC3's subsequent suggestions and predictions. "
                  "The host scores all five fits against the registered source and three controls. "
                  "Report forecast uncertainty in the units provided by the model.")
        brief = recipe_study.snapshot(root)
    else:
        tools, prompt, brief = TOOLS, PROMPT, cycle.state(root)["contract"]
        if "research" in brief:
            tools, prompt = marvin_tools(), RESEARCH_PROMPT
            if "default_recipe" in brief["research"]:
                sample = {"action": "search", "mode": "snapshot", "settings": brief["research"]["default_recipe"]}
                prompt += (
                    "\nA frozen-trial example for this contract uses " + json.dumps(sample)
                    + ". Supply the current expected_revision for a preview or a commitment, "
                    "and the forecast for a commitment."
                )
        if "target" in brief.get("terminal_utility", {}):
            if "research" in brief:
                prompt += "\n" + TARGET_PROMPT
            else:
                tools, prompt = marvin_tools(adviser=False), TARGET_PROMPT
    if not (root / recipe_study.STATE).is_file():
        from agenticdd import capture_statistics
        if capture_statistics.enabled(brief):
            mode = "categorical" if cycle.inspect(root)["policy_version"] == "categorical-mixture-nft-v1" else "midpoint or adapter-supported pcfm"
            prompt += (f"\nThe fitted policy supports {mode} sampling. Use preview_discovery before capture. "
                       "The capture_plans quote the fixed panel, the chance of passing each registered tail at the training rate, "
                       "and the validity and canonical-copying requirements. Inspect each arm’s distribution result after capture. "
                       "A certified public target closes the campaign independently of capture.")
        if brief.get("discovery_protocol") == 3:
            prompt += ("\nFor the initial supervised fit and recovery, use at least minimum_fit_updates. "
                       "Each fit checks held-out loss in blocks. Inspect validation_extension for an exact "
                       "continuation or last_fit_validation for the accepted checkpoint. "
                       "Capture may stop early. For best_score, either histogram equivalence or a larger "
                       "expected maximum of best_of_k independent draws can pass, with validity and copying guards. "
                       "Live search uses group_size=best_of_k. The buffer evidence page preserves public origin. "
                       "Classical discoveries can seed the NFT arm only after a stage closes.")
        prompt += ("\nAfter a failed capture, call suggest_capture_refit with the current revision. "
                   "Use the returned apply arguments for preview_discovery or advance_discovery. "
                   "After the warm-start refit, inspect again for the capture invocation. An unaffordable recovery "
                   "round pauses for the operator's numerical-budget decision.")
    return host.create_session(
        root / "host",
        user_prompt=json.dumps(brief),
        system_prompt=prompt,
        tools=tools,
        transport="provider" if provider else "external_host",
        model=model,
        provider=provider,
        max_steps=max_steps,
        append_only_limits=append_only_limits,
    )


def create_recipe_study(root, registration, model, provider, max_steps):
    from tempfile import TemporaryDirectory
    from agenticdd import recipe_study
    spec = recipe_study.registration(registration)
    if root.exists():
        raise ValueError("Choose an unused recipe study directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        staging = Path(tmp) / "study"
        recipe_study.initialize(staging, spec)
        attach(staging, model, provider, max_steps)
        staging.rename(root)
    return recipe_study.snapshot(root)


def recover_recipes(root, revision):
    from agenticdd import recipe_study
    view = recipe_study.snapshot(root)
    if view["revision"] != revision:
        raise ValueError("Stale study revision")
    session = root / "host"
    if not session.is_dir():
        return recipe_study.recover(root, revision)

    def reconcile():
        state = recipe_study.snapshot(root)
        if state["revision"] != revision:
            raise ValueError("Stale study revision")
        if state["pending"] is not None:
            recipe_study.recover(root, revision)
        return {"revision": revision, "reexecuted": False}

    def recovered_result(call, request_id):
        args = call["arguments"]
        if call["name"] == "evaluate_discovery_recipe" and type(args.get("expected_revision")) is int:
            index = args["expected_revision"]
            rows = recipe_study.snapshot(root)["history"]
            try:
                radius = recipe_study.radius_value(args.get("radius"))
            except ValueError:
                radius = None
            identity = {"request_id": request_id, "tool_call_id": call["id"]}
            if (0 <= index < len(rows) and rows[index]["radius"] == radius
                    and rows[index].get("marvin_call") == identity):
                return {"recorded_trial": rows[index], "executed_again": False}
        return {"status": "interrupted", "executed_again": False}

    return host.reconcile_tools(session, reconcile=reconcile, recovered_result=recovered_result,
                                if_idle=lambda: recipe_study.recover(root, revision))


def recover_campaign(root, revision):
    """Repair the host journal using the exact stage invoked by the interrupted request."""
    from agenticdd.contract import encoded, integer
    integer(revision, "expected revision", 0)
    initial = cycle.state(root)
    if initial["revision"] != revision:
        raise ValueError("Stale campaign revision")
    session = root / "host"

    def recover_idle():
        current = cycle.state(root)
        if current["revision"] != revision:
            raise ValueError("Stale campaign revision")
        if current["pending"] is None:
            return dict(recovered=False, revision=revision)
        if current["pending"].get("marvin_call"):
            raise ValueError("The charged Marvin call requires its interrupted host journal")
        task, policy = _runtime(root)
        return cycle.advance(root, "recover", {}, task=task, policy=policy, expected_revision=revision)

    if not session.is_dir():
        return recover_idle()

    def verify_revision():
        if cycle.state(root)["revision"] != revision:
            raise ValueError("Campaign changed before host reconciliation")
        return {"revision_before": revision}

    def recovered_result(call, request_id):
        if call["name"] != "advance_discovery":
            return {"status": "interrupted", "executed_again": False}
        identity = {"request_id": request_id, "tool_call_id": call["id"]}
        state = cycle.state(root)
        events = [e for e in state["history"] + [state["pending"]] if e and e.get("marvin_call") == identity]
        if not events:
            return {"status": "no matching charged receipt", "executed_again": False}
        event, = events
        args = call["arguments"]
        submitted = event["settings"]
        if "submitted_advice_id" in event:
            advice = event["refit_advice"]
            key = {"refit":"settings", "capture":"capture_settings"}[event["action"]]
            if event["submitted_advice_id"] != advice["advice_id"] or encoded(submitted) != encoded(advice[key]):
                raise ValueError("Interrupted stage differs from its stored SMAC3 advice")
            submitted = {"advice_id": advice["advice_id"]}
        bound = dict(action=event["action"], settings=submitted, expected_revision=event["revision"],
                     forecast=event.get("forecast"), mode=event.get("mode", "live"))
        if encoded(dict({"mode":"live", "forecast":None}, **args)) != encoded(bound):
            raise ValueError("Interrupted call differs from its bound campaign receipt")
        executed_again = False
        if state["pending"] == event:
            task, policy = _runtime(root)
            try:
                cycle.advance(root, "recover", {}, task=task, policy=policy, expected_revision=revision)
            except Exception:
                # A deterministic worker error can settle the charge and produce a failed receipt.
                failed = cycle.state(root)["history"]
                if not failed or failed[-1].get("id") != event["id"] or failed[-1]["outcome"] != "failed":
                    raise
            finished = [e for e in cycle.state(root)["history"]
                        if e.get("id") == event["id"] and e.get("marvin_call") == identity]
            if len(finished) != 1:
                raise ValueError("Recovery did not settle exactly one bound campaign receipt")
            event = finished[0]
            executed_again = event.get("recovered", False)
        fields = ("id", "revision", "action", "mode", "settings", "contract_hash", "contract_version",
                  "reserved", "charged", "outcome", "utility", "marvin_call", "error", "recovered", "submitted_advice_id")
        return {"recorded_stage": {key: event[key] for key in fields if key in event},
                "executed_again": executed_again}

    return host.reconcile_tools(session, reconcile=verify_revision, recovered_result=recovered_result,
                                if_idle=recover_idle, budget_review=lambda: cycle.inspect(root).get("budget_review"))


def create_marvin(argv, *, require_v4=False):
    """Validate contracted-create syntax, then dispatch by the parsed contract."""

    p = argparse.ArgumentParser(prog="agenticdd create")
    p.add_argument("campaign", type=Path)
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--admission", type=Path)
    p.add_argument("--development", action="store_true", help="Explicit unsigned development qualification")
    p.add_argument("--data", type=Path, help="Provide verified data or omit to generate the contracted Nevergrad source")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    identity = p.add_mutually_exclusive_group(required=True)
    identity.add_argument("--model")
    identity.add_argument("--no-llm", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--qualification", action="store_true")
    modes.add_argument("--rehearsal", action="store_true")
    modes.add_argument("--tutorial", action="store_true",
                       help="Development qualification under the tutorial floors (a laptop run)")
    p.add_argument("--floors", type=Path,
                   help="Development only: a JSON file of floors that replace registered ones, or the name of a shipped "
                        "set (tutorial). With --rehearsal, a failed gate is reported and does not stop the run.")
    p.add_argument("--open-ended", action="store_true",
                   help="With --rehearsal: after the minimum of FlowTTD the campaign stays open until Marvin reports "
                        "or the clock ends")
    p.add_argument("--brief", type=Path, help="Supply the mathematician’s Markdown brief to Marvin verbatim")
    p.add_argument("--calibration-from", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--provider", choices=sorted(PROVIDERS))
    p.add_argument("--max-steps", type=int, choices=range(1, host.MAX_STEPS + 1), metavar="N", default=None)
    p.add_argument("--append-only-limits", action="store_true",
                   help="Append system-role limit notices. Requires an openai-compatible endpoint supporting that role mid-conversation.")
    a = p.parse_args(argv)
    if a.append_only_limits and a.provider != "openai-compatible":
        p.error("--append-only-limits requires --provider openai-compatible")
    if a.no_llm and a.provider:
        p.error("the no-LLM driver cannot use --provider")
    if a.model is not None and not a.model.strip():
        p.error("A model identity is required")
    if any((a.campaign / name).exists() for name in ("host", "campaign.json")):
        p.error("Choose an unused campaign directory")
    try:
        c = public_contract.translate(_read(a.contract))
    except ValueError as error:
        p.error(str(error))
    if a.max_steps is None:
        a.max_steps = 400 if isinstance(c,dict) and c.get("discovery_protocol")==6 else 100
    if isinstance(c, dict) and c.get("discovery_protocol") in (4, 5, 6):
        if a.append_only_limits:
            p.error("--append-only-limits is unsupported for protocol 4")
        from agenticdd.core.cli import create_campaign
        return create_campaign(a, c, p)
    if a.brief or a.rehearsal or a.tutorial or a.floors:
        p.error("--brief, --rehearsal, --tutorial and --floors require an AgenticDD v1 contract")
    if require_v4:
        p.error("expected a protocol 4 contract")
    for option in ("no_llm", "qualification", "calibration_from", "seed"):
        value = getattr(a, option)
        if value is not None and value is not False:
            p.error(f"--{option.replace('_', '-')} requires a protocol 4 contract")
    if (a.campaign / "recipe-study.json").exists():
        p.error("Choose an unused campaign directory")
    from agenticdd.policy import FlowPolicy

    task = _task(c, a.admission)
    out = cycle.create(a.campaign, c, _read(a.data) if a.data else None, task=task, policy=FlowPolicy.for_task(task, a.device), development=a.development,
                       source_receipt=read_receipt(a.data, c) if a.data else None)
    out["host"] = attach(a.campaign, a.model, a.provider, a.max_steps, append_only_limits=a.append_only_limits)
    print(json.dumps(out, allow_nan=False, sort_keys=True))


def main(argv):
    if argv and argv[0] == "move-trial":
        from agenticdd.move_cli import main as move_trial
        return move_trial(argv[1:])
    if argv and argv[0] == "admit":
        from agenticdd.admission import main as admit
        return admit(argv[1:])
    if argv and argv[0] in ("rescore", "compare-views"):
        from agenticdd.rescore import main as rescore
        return rescore(argv)
    p = argparse.ArgumentParser(prog="agenticdd discovery", description="Operate the contracted Flow-TTD discovery instrument.")
    sub = p.add_subparsers(dest="op", required=True)
    for name in ("recipe-init", "suggest", "predict", "evaluate-recipe", "recipe-recover"):
        command = sub.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "recipe-init":
            command.add_argument("--registration", type=Path, required=True)
            command.add_argument("--model", default="external-marvin")
            command.add_argument("--provider", choices=sorted(PROVIDERS))
            command.add_argument("--max-steps", type=int, default=100)
        if name == "predict":
            target = command.add_mutually_exclusive_group(required=True)
            target.add_argument("--radius", type=float)
            target.add_argument("--recipe", type=json.loads)
        if name == "evaluate-recipe":
            command.add_argument("--radius", required=True, type=float)
        if name in ("evaluate-recipe", "recipe-recover"):
            command.add_argument("--revision", required=True, type=int)
    sub.add_parser("move-trial", help="Run a separately funded paired trial of a marvin-authored move")
    recovery = sub.add_parser("recover", help="reconcile the interrupted campaign and Marvin journals")
    recovery.add_argument("root", type=Path)
    recovery.add_argument("--revision", type=int, required=True)
    suggest = sub.add_parser("suggest-refit", help="Request a supervised refit and capture proposal")
    suggest.add_argument("root", type=Path)
    suggest.add_argument("--revision", type=int, required=True)
    review = sub.add_parser("review-budget", help="Settle a pending numerical budget request as the operator")
    review.add_argument("root", type=Path)
    review.add_argument("--request-id", required=True)
    decision = review.add_mutually_exclusive_group(required=True)
    decision.add_argument("--additional-units", type=int)
    decision.add_argument("--decline", action="store_true")
    sub.add_parser("recipe-diagnostics").add_argument("root", type=Path)
    configure = sub.add_parser("set-recipe-space")
    configure.add_argument("root", type=Path)
    configure.add_argument("--space", type=Path, required=True)
    configure.add_argument("--revision", type=int, required=True)
    example = sub.add_parser("example")
    example.add_argument("name", choices=["cube21", "sign-determinant"])
    example.add_argument("root", type=Path)
    example.add_argument("--train", type=int, default=16)
    example.add_argument("--reference", type=int, default=8)
    example.add_argument("--seed", type=int, default=17)
    simulate = sub.add_parser("simulate", help="generate verified stage-one data from independent optimizer roots")
    simulate.add_argument("root", type=Path)
    simulate.add_argument("--contract", type=Path, required=True)
    simulate.add_argument("--backend", choices=["nevergrad"], default="nevergrad")
    simulate.add_argument("--optimizer", help="Override the default optimizer when the contract permits it")
    simulate.add_argument("--train", type=int, required=True)
    simulate.add_argument("--reference", type=int, required=True)
    simulate.add_argument("--evaluations-per-root", type=int, required=True)
    simulate.add_argument("--max-evaluations", type=int)
    simulate.add_argument("--seed", type=int, default=17)
    for op in (
        "create",
        "revise",
        "verify",
        "step",
        "preview",
        "diagnose",
        "inspect",
        "evidence",
        "attach",
        "request",
        "respond",
        "steer",
        "status",
        "run",
    ):
        a = sub.add_parser(op)
        a.add_argument("root", type=Path)
        if op in ("create", "revise"):
            if op == "revise":
                a.add_argument("previous", type=Path)
            a.add_argument("--admission", type=Path)
            a.add_argument("--development", action="store_true", help="Explicit unsigned development qualification")
            a.add_argument("contract", type=Path)
            a.add_argument("data", type=Path, nargs="?", help="Verified supplied data; omit to run the signed Nevergrad source plan")
            a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if op in ("step", "preview"):
            a.add_argument("action")
            a.add_argument("--mode", choices=("live","snapshot"), default="live")
            a.add_argument("--settings", type=json.loads, default={})
            a.add_argument("--revision", required=True, type=int)
        if op == "step":
            a.add_argument("--forecast", type=json.loads, help="Optional prospective search forecast as JSON")
        if op == "diagnose":
            a.add_argument("--arm", choices=READABLE_ARMS, default="nft")
            a.add_argument("--offset", type=int, default=0)
            a.add_argument("--limit", type=int, default=128)
        if op == "verify":
            a.add_argument("index", type=int)
            a.add_argument("--arm", choices=("campaign", "nevergrad", "snapshot", *READABLE_ARMS), default="campaign")
        if op == "attach":
            a.add_argument("--model", required=True)
            a.add_argument("--provider", choices=sorted(PROVIDERS))
            a.add_argument("--max-steps", type=int, default=100)
        if op == "respond":
            a.add_argument("packet", type=Path)
        if op == "steer":
            a.add_argument("message")
        if op == "run":
            add_run_arguments(a)
    a = p.parse_args(argv)
    root = a.root

    def operator_write():
        session = root / "host"
        return host.session_writer(session) if session.is_dir() else nullcontext()

    try:
        from agenticdd import recipe_study
        if a.op == "recipe-init":
            out = create_recipe_study(root, a.registration, a.model, a.provider, a.max_steps)
        elif a.op in ("suggest", "predict", "recipe-diagnostics", "set-recipe-space") and (root / "discovery.sqlite3").is_file():
            from agenticdd import development
            if a.op == "set-recipe-space":
                with operator_write():
                    out = development.set_space(root, _read(a.space), a.revision)
            elif a.op == "predict":
                out = development.predict(root, {"radius": a.radius} if a.radius is not None else a.recipe)
            else:
                out = development.advice(root, diagnostics=a.op == "recipe-diagnostics")
        elif a.op == "suggest-refit":
            with operator_write():
                out = _session_advice(root, cycle.suggest_refit(root, a.revision))
        elif a.op == "review-budget":
            if a.additional_units is not None and a.additional_units <= 0:
                raise ValueError("--additional-units must be positive")
            with operator_write():
                session = root / "host"
                if session.is_dir():
                    state = host.status(session)
                    blocked = state["status"] not in host.MODEL_BOUNDARIES | {"awaiting_clarification"}
                    exhausted = a.additional_units is not None and not state["computational_steps_remaining"]
                    final_decline = (a.decline and state["status"] in host.TERMINAL
                                     and state["search_stop_reason"] in host.HARD_REPORT_REASONS)
                    if (blocked and not final_decline) or exhausted:
                        prior = cycle.inspect(root).get("budget_decisions", [])
                        if not any(d["request_id"] == a.request_id for d in prior):
                            raise ValueError("the host cannot accept a new budget decision at this boundary")
                out = _session_advice(root, cycle.review_budget(root, a.request_id, additional_units=a.additional_units))
                if session.is_dir():
                    host.record_budget_decision(session, a.request_id, a.additional_units)
        elif a.op == "suggest":
            out = recipe_study.advice(root)
        elif a.op == "predict":
            out = recipe_study.advice(root, a.radius)
        elif a.op == "evaluate-recipe":
            with operator_write():
                out = recipe_study.evaluate(root, a.radius, a.revision)
        elif a.op == "recipe-recover":
            out = recover_recipes(root, a.revision)
        elif a.op == "recover":
            out = recover_campaign(root, a.revision)
        elif a.op == "simulate":
            c = public_contract.translate(_read(a.contract))
            out = simulate_nevergrad(
                root, c, get_task(c["task"]), train=a.train, reference=a.reference, seed=a.seed,
                optimizer=a.optimizer, evaluations_per_root=a.evaluations_per_root,
                max_evaluations=a.max_evaluations,
            )
        elif a.op == "example":
            c = example_contract(a.name)
            task = get_task(c["task"])
            d = generate_data(
                task,
                c["repair"],
                train=a.train,
                reference=a.reference,
                seed=a.seed,
                constraints=c["constraints"],
            )
            root.mkdir(parents=True, exist_ok=False)
            for k, v in [("contract", c), ("data", d)]:
                (root / (k + ".json")).write_text(json.dumps(v, indent=2) + "\n")
            out = {"contract": str(root / "contract.json"), "data": str(root / "data.json")}
        elif a.op in ("create", "revise"):
            if (root / recipe_study.STATE).exists():
                raise ValueError("This directory already contains a frozen recipe study")
            from agenticdd.policy import FlowPolicy

            c = public_contract.translate(_read(a.contract))
            task = _task(c, a.admission)
            out = cycle.create(
                root,
                c,
                _read(a.data) if a.data else None,
                task=task,
                policy=FlowPolicy.for_task(task, a.device), development=a.development,
                previous_campaign=getattr(a, "previous", None),
                source_receipt=read_receipt(a.data, c) if a.data else None,
            )
        elif a.op == "verify":
            out = cycle.replay_certificate(root, a.index, arm=a.arm)
        elif a.op in ("step", "preview"):
            name = "advance_discovery" if a.op == "step" else "preview_discovery"
            extra = {"forecast": a.forecast} if a.op == "step" else {}
            writes = a.op == "step" or (a.action == "refit" and a.settings == {} and a.mode == "live")
            with operator_write() if writes else nullcontext():
                out = handlers(root)[name](a.action, a.settings, a.revision, mode=a.mode, **extra)
        elif a.op == "diagnose":
            out = _diagnose(root, a.arm, a.offset, a.limit)
        elif a.op == "evidence":
            out = cycle.evidence(root)
        elif a.op == "attach":
            out = attach(root, a.model, a.provider, a.max_steps)
        else:
            out = session_command(
                root,
                a.op,
                packet=getattr(a, "packet", None),
                message=getattr(a, "message", None),
                base_url=getattr(a, "base_url", None),
                context_window=getattr(a, "context_window", None),
                completion_reserve=getattr(a, "completion_reserve", 0),
            )
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as err:
        p.exit(1, f"{p.prog}: {err}\n")
    print(json.dumps(out, allow_nan=False, sort_keys=True))
