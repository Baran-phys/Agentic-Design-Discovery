"""The model → tools → observations rollout, with durable turns.

All transports use the same dispatcher and conversation history. The transport
named external_host records submitted responses; it cannot attest who wrote them.
It does not replace the model with a hard-coded action or stop policy.
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
import hashlib
import json
import os
import time
import tempfile
import uuid
from dataclasses import asdict
from functools import partial
from pathlib import Path

from agenticdd.llm.host_ownership import pending_writer, session_writer
from agenticdd.llm.prompting import marvin_prompt
from agenticdd.llm.provider import Message, ToolCall, PROVIDERS, is_configured_client
from agenticdd.llm import provider as model_provider, provider_context, research_note

MAX_STEPS = 400
MAX_TOOL_CALLS_PER_TURN = 64
MAX_REPORT_BYTES = 32768
CLARIFICATION = "CLARIFICATION_REQUEST\n"
MODEL_BOUNDARIES = {"awaiting_model", "awaiting_final_report"}
HARD_REPORT_REASONS = {"step_cap", "resource_budget_exhausted"}
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")
TERMINAL = {"completed", "step_cap", "incomplete_response"}
SCHEMA = "agenticdd.host.v2"
NOTE_EVENTS = {"research_note_started", "research_note_finished"}
_TOOL_CALL = ContextVar("agenticdd_host_tool_call", default=None)


def current_tool_call():
    """Return the host's request and call identity while executing Marvin tool."""
    return _TOOL_CALL.get()


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON field: " + key)
            out[key] = value
        return out

    def nonfinite(token):
        raise ValueError("non-finite JSON: " + token)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


@contextlib.contextmanager
def _lock(root, *, blocking=True, read_only=False):
    # The numerical worker and existing AgenticDD coordinator target POSIX.
    import fcntl
    with (Path(root) / ".host.lock").open("rb" if read_only else "r+") as lock:
        try:
            mode = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
            fcntl.flock(lock, mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError("another operation owns this host session") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _load(root, *, torn=None):
    root = Path(root)
    manifest = _json((root / "session.json").read_bytes())
    events = []
    previous = _digest(manifest)
    with (root / "trace.jsonl").open("rb") as fh:
        for line in fh:
            if not line.endswith(b"\n"):
                if torn is None:
                    raise ValueError("incomplete host journal record; reconcile the campaign")
                torn.update(bytes=len(line), sha256=hashlib.sha256(line).hexdigest())
                break
            item = _json(line)
            claimed = item.pop("sha256")
            if item["index"] != len(events) or item["previous"] != previous or _digest(item) != claimed:
                raise ValueError("host journal binding mismatch")
            item["sha256"] = previous = claimed
            events.append(item)
    if not events or events[0]["kind"] != "user" or events[0]["content"] != manifest["user_prompt"]:
        raise ValueError("missing initial context binding")
    return manifest, events


def _entry(manifest, events, kind, **data):
    item = dict(kind=kind, index=len(events), ts=time.time(),
                previous=events[-1]["sha256"] if events else _digest(manifest), **data)
    item["sha256"] = _digest(item)
    return item


def _append(root, manifest, events, kind, **data):
    if kind == "terminated" and manifest.get("marvin_protocol") == 6:
        appendix = next(
            (e["host_report_appendix"] for e in reversed(events)
             if e["kind"] == "user" and e.get("opening_stage") == "report"
             and "host_report_appendix" in e),
            None,
        )
        if appendix:
            data["final_message"] += "\n\n" + appendix
    item = _entry(manifest, events, kind, **data)
    with (Path(root) / "trace.jsonl").open("ab") as fh:
        fh.write(_bytes(item) + b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    events.append(item)
    return item


def _restore_prefix(root, manifest, events, torn):
    """Archive the damaged file before publishing the byte-identical prefix and audit record together."""
    from agenticdd.llm.recovery import _write_once

    root = Path(root)
    journal = root / "trace.jsonl"
    original = journal.read_bytes()
    split = len(original) - torn["bytes"]
    if hashlib.sha256(original[split:]).hexdigest() != torn["sha256"]:
        raise ValueError("host journal changed during recovery")
    archive = "torn-" + hashlib.sha256(original).hexdigest() + ".jsonl"
    _write_once(root, archive, original)
    previous = _tail(events)
    unknown_dispatch = previous["kind"] == "requested"
    if unknown_dispatch and manifest["transport"] == "provider":
        # A partial append cannot have triggered the SDK call behind its dispatch
        # record. Older requests can establish the same ordering with a durable
        # auxiliary note event belonging to this specific pending turn.
        journal_before_call = previous.get("dispatch_protocol") == "journal_before_call" or any(
            e["kind"] in NOTE_EVENTS and e["request_id"] == previous["request_id"]
            for e in events[previous["index"] + 1:]
        )
        unknown_dispatch = not journal_before_call
    audit = _entry(manifest, events, "journal_recovered", original=archive,
                   committed_bytes=split, committed_events=len(events), torn=torn,
                   external_dispatch="unknown" if unknown_dispatch else None)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as copy:
        try:
            copy.write(original[:split])
            copy.write(_bytes(audit) + b"\n")
            copy.flush()
            os.fsync(copy.fileno())
            os.replace(copy.name, journal)
        finally:
            Path(copy.name).unlink(missing_ok=True)
    directory = os.open(root, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    events.append(audit)


def default_system_prompt():
    return marvin_prompt("typed")


def create_session(path, *, user_prompt, tools, transport="external_host", model,
                   provider=None, system_prompt=None, max_steps=MAX_STEPS, budget=None, append_only_limits=False, marvin_protocol=None):
    """Create an exclusive, non-overwriting host session in a new directory."""
    if type(append_only_limits) is not bool:
        raise ValueError("append_only_limits must be a boolean")
    if append_only_limits and (transport != "provider" or provider != "openai-compatible"):
        raise ValueError("Append-only limit notices require the openai-compatible provider")
    if transport not in ("external_host", "provider", "test_fixture"):
        raise ValueError("unknown model transport")
    if transport == "provider" and provider not in PROVIDERS:
        raise ValueError("provider transport requires a supported provider")
    if not isinstance(model, str) or not model.strip() or not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("model and actual user prompt are required")
    if type(max_steps) != int or max_steps <= 0 or max_steps > MAX_STEPS:
        raise ValueError("max_steps must be between 1 and %d" % MAX_STEPS)
    if budget is not None and (type(budget) != int or budget <= 0):
        raise ValueError("budget must be a positive observed-evaluation target")
    if not isinstance(tools, list) or not tools or any(
        not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]
        or not isinstance(t.get("description"), str) or not isinstance(t.get("input_schema"), dict)
        for t in tools
    ) or len({t["name"] for t in tools}) != len(tools):
        raise ValueError("a nonempty list of distinct tool schemas is required")
    manifest = dict(schema=SCHEMA, session_id=str(uuid.uuid4()), created=time.time(), model=model,
                    transport=transport, provider=provider, tools=tools, budget=budget,
                    max_steps=max_steps, lifecycle="bounded_report_v1",
                    system=system_prompt or default_system_prompt(), user_prompt=user_prompt)
    if append_only_limits:
        manifest["limit_messages"] = "append_only_system_v1"
    if marvin_protocol == 6:
        manifest["marvin_protocol"] = 6
    encoded = _bytes(manifest)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    (root / ".host.lock").touch(exist_ok=False)
    (root / ".provider.lock").touch(exist_ok=False)
    with (root / "session.json").open("xb") as f:
        f.write(encoded + b"\n")
        f.flush()
        os.fsync(f.fileno())
    with (root / "trace.jsonl").open("xb"):
        pass
    with session_writer(root), _lock(root):
        events = []
        _append(root, manifest, events, "user", content=user_prompt)
        return _status(manifest, events)


def _limit_notice(limits, closing):
    text = "Current campaign limits: " + json.dumps(limits, sort_keys=True)
    if closing:
        text += ("\nSearch has ended. Use the receipts in your history to give your final report now. "
                 f"This single reporting turn permits text only, up to {MAX_REPORT_BYTES} UTF-8 bytes.")
    return text


def _history(events, *, append_only_limits=False):
    messages = []
    requested = None
    for e in events:
        k = e["kind"]
        if k == "requested" and append_only_limits:
            requested = e
        elif k == "user" or (k == "report_opened" and "content" in e):
            messages.append({"role": "user", "content": e["content"]})
        elif k == "assistant":
            if append_only_limits:
                if requested is None or requested["request_id"] != e["request_id"]:
                    raise ValueError("Assistant response lacks its bound limit notice")
                # Only a consumed request becomes history. Steering or retries can supersede an issued request.
                text = _limit_notice(requested["limits"], requested.get("phase") == "final_report")
                messages.append({"role": "system", "content": text})
            messages.append({"role": "assistant", "content": e["content"], "tool_calls": e["tool_calls"]})
        elif k == "tool":
            messages.append({"role": "tool", "tool_call_id": e["tool_call_id"],
                             "tool_name": e["tool_name"], "content": e["content"]})
    return messages


def _tail(events):
    # Auxiliary inference cannot consume, replace, or invalidate a logical research turn.
    last = next(e for e in reversed(events) if e["kind"] not in {"denied", "journal_recovered"} | NOTE_EVENTS)
    if last["kind"] in {"research_dispatch_failed", "context_rejected", "context_unavailable"}:
        return events[last["requested_index"]]
    return last


def _measured_note_usage(usage):
    """Keep independently reported token counts even when a gateway omits or malforms another."""
    if not isinstance(usage, dict):
        return None
    measured = {}
    for field in USAGE_FIELDS:
        value = usage.get(field)
        measured[field] = value if type(value) is int and value >= 0 else None
    return measured if any(value is not None for value in measured.values()) else None


def _usage_totals(reports):
    sums = {f: None for f in USAGE_FIELDS}
    counts = {f: 0 for f in USAGE_FIELDS}
    for usage in reports:
        for f in USAGE_FIELDS:
            v = (usage or {}).get(f)
            if v is not None:
                counts[f] += 1
                sums[f] = (sums[f] or 0) + v
    return sums if any(counts.values()) else None, counts


def _status(manifest, events):
    turns = [e for e in events if e["kind"] == "assistant"]
    sums, counts = _usage_totals(t["usage"] for t in turns)
    note_calls = sum(e["kind"] == "research_note_started" for e in events)
    last = _tail(events)
    reports = len({e["request_id"] for e in events if e["kind"] in {"report_dispatched", "report_unavailable"} or
                   (e["kind"] == "assistant" and e.get("phase") == "final_report")})
    computations = sum(t.get("phase") != "final_report" for t in turns)
    boundary = next((e for e in reversed(events) if e["kind"] == "report_opened"), {})
    durable = next(e for e in reversed(events) if e["kind"] not in {"denied"} | NOTE_EVENTS)
    if durable["kind"] == "journal_recovered" and durable["external_dispatch"] == "unknown":
        stage = "interrupted"
    elif last["kind"] == "terminated":
        stage = last["status"]
    elif last["kind"] in ("assistant", "tool_started", "tool", "observer_failed", "recovery_started",
                          "research_dispatched", "report_dispatched", "report_unavailable"):
        stage = "interrupted"  # failed while consuming a response; never re-execute it
    elif boundary or computations >= manifest["max_steps"]:
        stage = "awaiting_final_report"
    elif last["kind"] == "clarification_requested":
        stage = "awaiting_clarification"
    else:
        stage = "awaiting_model"
    return dict(status=stage, n_steps=computations, max_steps=manifest["max_steps"],
                computational_steps_remaining=max(0, manifest["max_steps"] - computations)
                if not boundary and last["kind"] != "terminated" else 0,
                report_turns_used=reports, report_turns_remaining=int(not reports and last["kind"] != "terminated"),
                search_stop_reason=boundary.get("reason"), clarification=last.get("question"),
                **({"context_unavailable": {"reason": durable["reason"], "request_id": durable["request_id"]}}
                   if durable["kind"] == "context_unavailable" else {}),
                report_origin=last.get("report_origin"),
                usage_total=sums,
                **({"research_note_calls": note_calls, "research_note_usage_total": _usage_totals(
                    _measured_note_usage(e.get("usage")) for e in events if e["kind"] == "research_note_finished"
                )[0]} if note_calls else {}),
                usage_turn_counts=counts, final_message=last.get("final_message", ""),
                trace_head=events[-1]["sha256"], model=manifest["model"], provider=manifest["provider"],
                transport=manifest["transport"])


def _review_status(state, budget_review):
    if budget_review and (state["status"] in MODEL_BOUNDARIES | {"awaiting_clarification"}
                          or state.get("search_stop_reason") in HARD_REPORT_REASONS):
        pending = budget_review()
        if pending is not None:
            state = dict(state, budget_review=pending)
            if state["computational_steps_remaining"] and state["status"] in {"awaiting_model", "awaiting_clarification"}:
                state["status"] = "awaiting_budget_review"
    return state


def _require_review_decision(path, budget_review, resource_state):
    if budget_review and status(path, resource_state, budget_review=budget_review)["status"] == "awaiting_budget_review":
        raise RuntimeError("an operator budget review decision is required")


def record_budget_decision(path, request_id, additional_units):
    """Deliver a settled operator decision once while the caller owns the session writer."""
    with _lock(path):
        manifest, events = _load(path)
        if any(e.get("budget_decision_id") == request_id for e in events):
            return
        current = _status(manifest, events)
        if additional_units is None and current["status"] in TERMINAL and current["search_stop_reason"] in HARD_REPORT_REASONS:
            return  # The numerical ledger can settle a decline after the immutable final report.
        if current["status"] not in MODEL_BOUNDARIES | {"awaiting_clarification"}:
            raise RuntimeError("recover or inspect the host before delivering the budget decision")
        if additional_units is None:
            notice = dict(budget_decision_id=request_id, content="The operator declined additional numerical units. Report the settled outcome.")
            if current["search_stop_reason"]:
                _append(path, manifest, events, "user", **notice)  # Preserve the original hard-limit receipt.
            else:
                reason = "step_cap" if not current["computational_steps_remaining"] else "budget"
                _append(path, manifest, events, "report_opened", reason=reason, **notice)
        else:
            _append(path, manifest, events, "user", budget_decision_id=request_id,
                    content=f"The operator granted {additional_units} additional numerical units. Inspect the campaign before proceeding.")


@contextlib.contextmanager
def _session_boundary(path, last_budget_decision):
    with session_writer(path) as token:
        # A crash can land after the numerical decision commits but before the host notice.
        decision = last_budget_decision() if last_budget_decision else None
        if decision:
            record_budget_decision(path, decision["request_id"], decision["additional_units"] or None)
        yield token


def status(path, resource_state=None, *, budget_review=None, last_budget_decision=None):
    with _lock(path, read_only=True):
        torn = {}
        manifest, events = _load(path, torn=torn)
        result = _status(manifest, events)
        activity = next(e for e in reversed(events) if e["kind"] not in {"denied", "journal_recovered"})
        if torn:
            result.update(status="interrupted", torn_tail=torn)
        elif activity["kind"] in {"research_note_started", "research_dispatched", "report_dispatched"}:
            owner = pending_writer(path, activity.get("writer_token"))
            if owner is not None:
                result["writer_owner"] = owner
                if owner["liveness"] != "inactive":
                    result["status"] = "awaiting_provider"
                    if activity["kind"] == "research_note_started":
                        result["provider_activity"] = "research_note"
        if resource_state:
            ledger = resource_state()
            result.update({k: ledger[k] for k in ("remaining_active_seconds", "tool_calls_remaining") if k in ledger})
            if ledger["exhausted"]:
                result["computational_steps_remaining"] = 0
                if result["status"] in {"awaiting_model", "awaiting_clarification"} and ledger["pending_reservation"] is None:
                    result.update(status="awaiting_final_report", search_stop_reason="resource_budget_exhausted")
        if result["status"] == "awaiting_clarification" and last_budget_decision:
            decision = last_budget_decision()
            if decision and not any(e.get("budget_decision_id") == decision["request_id"] for e in events):
                result["pending_budget_notice"] = decision["request_id"]
        return _review_status(result, budget_review)


def _request(manifest, events, resource_state=None):
    current = _status(manifest, events)
    if current["status"] not in MODEL_BOUNDARIES:
        raise RuntimeError("no model turn available: " + current["status"])
    head = _tail(events)
    closing = current["status"] == "awaiting_final_report"
    append_only = manifest.get("limit_messages") == "append_only_system_v1"
    body = dict(schema=SCHEMA, session_id=manifest["session_id"], step=current["n_steps"] + 1,
                transport=manifest["transport"], model=manifest["model"], provider=manifest["provider"],
                system=manifest["system"], tools=[] if closing else manifest["tools"],
                messages=_history(events, append_only_limits=append_only),
                context_hash=head.get("context_hash", head["previous"]) if head["kind"] == "requested" else events[-1]["sha256"])
    if manifest.get("lifecycle") or closing:
        if head["kind"] == "requested":
            limits = head["limits"]
        else:
            ledger = resource_state() if resource_state else {}
            limits = {k: current[k] for k in ("max_steps", "computational_steps_remaining", "report_turns_remaining")}
            limits.update({k: ledger[k] for k in ("remaining_active_seconds", "tool_calls_remaining") if k in ledger})
        body.update(phase="final_report" if closing else "research", limits=limits)
        notice = _limit_notice(limits, closing)
        if append_only:
            body["messages"].append({"role": "system", "content": notice})
        else:
            body["system"] += "\n" + notice
    body["request_id"] = _digest(body)
    if head["kind"] == "requested" and body["request_id"] != head["request_id"]:
        raise ValueError("issued model request digest mismatch")
    return body


def _pending_review_notice(reason, budget_review):
    pending = budget_review() if budget_review else None
    if pending is None:
        return {}
    return dict(budget_review=pending, content=(
        f"The host ended research at {reason}. Numerical budget request {pending['request_id']} remains pending. "
        "Report the interruption and the verified results. The operator has not settled this request.\n"
        + _bytes(pending).decode("utf-8")))


def _resource_stop(path, manifest, events, resource_state, budget_review=None):
    current = _status(manifest, events)
    if current["search_stop_reason"] or current["status"] not in MODEL_BOUNDARIES | {"awaiting_clarification"}:
        return None
    ledger = resource_state() if resource_state else {}
    if ledger.get("pending_reservation") is not None:
        raise RuntimeError("interrupted resource reservation requires reconciliation")
    if ledger.get("exhausted"):
        reason = "resource_budget_exhausted"
    elif current["status"] == "awaiting_final_report":
        reason = "step_cap"
    else:
        return None
    notice = _pending_review_notice(reason, budget_review)
    _append(path, manifest, events, "report_opened", reason=reason, resource_budget=ledger, **notice)
    return _status(manifest, events)


def resource_boundary(path, resource_state):
    """Finish an exhausted live session once, including a previously issued request."""
    with session_writer(path):
        return _resource_boundary(path, resource_state)


def _resource_boundary(path, resource_state, budget_review=None):
    with _lock(path):
        manifest, events = _load(path)
        previous = _status(manifest, events)
        if previous["status"] == "resource_budget_exhausted":
            return previous
        return _resource_stop(path, manifest, events, resource_state, budget_review)


def _issue_request(path, manifest, events, resource_state, *, sdk_dispatch=False):
    discovery_stage = None
    if manifest.get("marvin_protocol") == 6 and _tail(events)["kind"] != "requested":
        from agenticdd.marvin.session import turn_open
        discovery_stage = turn_open(path, manifest, events, _append, _status(manifest, events)["status"])
    request = _request(manifest, events, resource_state)
    if _tail(events)["kind"] != "requested":
        protocol = {"discovery_stage": discovery_stage} if discovery_stage else {}
        if sdk_dispatch and manifest["transport"] == "provider":
            protocol["dispatch_protocol"] = "journal_before_call"
        _append(path, manifest, events, "requested", **protocol, request_id=request["request_id"], step=request["step"],
                context_hash=request["context_hash"], limits=request.get("limits", {}), phase=request.get("phase", "research"))
    return request


def request_turn(path, resource_state=None, *, budget_review=None, last_budget_decision=None):
    """Issue (or reread) the exact next model call: full system, tools and history."""
    with _session_boundary(path, last_budget_decision):
        _require_review_decision(path, budget_review, resource_state)
        return _request_turn(path, resource_state, budget_review)


def _request_turn(path, resource_state, budget_review=None, *, sdk_dispatch=False):
    with _lock(path):
        manifest, events = _load(path)
        try:
            _resource_stop(path, manifest, events, resource_state, budget_review)
            return _issue_request(path, manifest, events, resource_state, sdk_dispatch=sdk_dispatch)
        except RuntimeError as exc:
            _append(path, manifest, events, "denied", operation="request", reason=str(exc))
            raise


def steer(path, content, resource_state=None, *, budget_review=None, last_budget_decision=None):
    """Deliver real new context at a deliberation boundary and invalidate stale requests."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("nonempty instruction required")
    with _session_boundary(path, last_budget_decision), _lock(path):
        manifest, events = _load(path)
        _resource_stop(path, manifest, events, resource_state, budget_review)
        if _review_status(_status(manifest, events), budget_review)["status"] == "awaiting_budget_review":
            raise RuntimeError("an operator budget review decision is required")
        stage = _status(manifest, events)["status"]
        if stage not in ("awaiting_model", "awaiting_clarification"):
            _append(path, manifest, events, "denied", operation="steer", reason=stage, content=content)
            raise RuntimeError("steering was not delivered: " + stage)
        _append(path, manifest, events, "user", content=content)
        return _status(manifest, events)


def _response(response):
    if not isinstance(response, dict) or not isinstance(response.get("content"), str):
        raise ValueError("model response requires string content")
    calls = response.get("tool_calls")
    if isinstance(calls, list) and len(calls) > MAX_TOOL_CALLS_PER_TURN:
        raise ValueError("model response exceeds the tool-call allowance per turn")
    if not isinstance(calls, list) or any(
        not isinstance(c, dict) or set(c) != {"id", "name", "arguments"} or
        not isinstance(c["id"], str) or not c["id"] or not isinstance(c["name"], str) or
        not c["name"] or not isinstance(c["arguments"], dict)
        for c in calls
    ) or len({c["id"] for c in calls}) != len(calls):
        raise ValueError("expected ordered tool calls with distinct ids, names, and argument objects")
    usage = response.get("usage")
    if usage is not None and (not isinstance(usage, dict) or any(
        v is not None and (type(v) is not int or v < 0) for v in usage.values()
    )):
        raise ValueError("token counts must be nonnegative integers or null")
    stop = response.get("stop_reason") or ""
    if not isinstance(stop, str):
        raise ValueError("expected a string stop_reason")
    value = dict(content=response["content"], tool_calls=calls, stop_reason=stop, usage=usage)
    _bytes(value)
    return value


def _supervisor_report(path, manifest, events, reason, **metadata):
    current = _status(manifest, events)
    receipts = [e for e in events if e["kind"] == "tool"]
    skipped = sum(e["content"].startswith(("[skipped]", "[denied]")) for e in receipts)
    text = (f"{reason} The search used {current['n_steps']} of {manifest['max_steps']} research turns. "
            f"The journal contains {len(receipts)} tool receipts, including {skipped} explicitly skipped or denied calls.")
    ledger = next((e.get("resource_budget", {}) for e in reversed(events) if e["kind"] == "report_opened"), {})
    if "tool_calls" in ledger and "charged_active_seconds" in ledger:
        text += f" At the search boundary the campaign had charged {ledger['tool_calls']} operations and {ledger['charged_active_seconds']:.3f} active seconds."
    _append(path, manifest, events, "terminated", status="incomplete_response", report_origin="supervisor",
            final_message=text, **metadata)


def _finish_text(path, manifest, events, assistant, **metadata):
    if "recovery_instruction" in assistant:
        # The instruction is committed with the original reply so recovery can deliver it after an interruption.
        _append(path, manifest, events, "user", request_id=assistant["request_id"], host_instruction="capture_recovery",
                content=assistant["recovery_instruction"], **metadata)
        return
    content = assistant["content"]
    complete = bool(content.strip()) and assistant["stop_reason"] not in ("length", "max_tokens", "content_filter", "refusal")
    closing = assistant.get("phase") == "final_report"
    if (not closing and complete and content.startswith(CLARIFICATION)
            and content[len(CLARIFICATION):].strip()):
        _append(path, manifest, events, "clarification_requested", question=content[len(CLARIFICATION):].strip(),
                request_id=assistant["request_id"], **metadata)
    else:
        if closing and (not complete or assistant["tool_calls"] or len(content.encode()) > MAX_REPORT_BYTES):
            reason = "The reporting response was unavailable, incomplete, oversized or requested tools."
            _supervisor_report(path, manifest, events, reason, **metadata)
        else:
            _append(path, manifest, events, "terminated", status="completed" if complete else "incomplete_response",
                    final_message=content, report_origin="marvin" if complete else None, **metadata)


def _submit(path, *, request_id, response, handlers, provenance, progress, direct_provider=False,
            resource_state=None, report_ready=None, budget_review=None, recovery_instruction=None):
    a = _response(response)
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    _bytes(provenance)
    with _lock(path):
        manifest, events = _load(path)
        if manifest["transport"] == "provider" and not direct_provider:
            raise ValueError("provider sessions accept SDK responses only")
        if manifest["transport"] == "external_host" and direct_provider:
            raise ValueError("external_host sessions accept bound external responses only")
        _resource_stop(path, manifest, events, resource_state, budget_review)
        tail = _tail(events)
        request_events = events
        if direct_provider and tail["kind"] in {"research_dispatched", "report_dispatched"} and tail["request_id"] == request_id:
            request_events = events[:tail["index"]]
            tail = _tail(request_events)
        if (tail["kind"] != "requested" or tail["request_id"] != request_id
                or _request(manifest, request_events)["request_id"] != request_id):
            _append(path, manifest, events, "denied", operation="respond", request_id=request_id,
                    reason="missing, stale or already-consumed model request", usage=a.get("usage"))
            raise ValueError("missing, stale or already-consumed model request")
        closing = tail.get("phase") == "final_report"
        required = recovery_instruction() if recovery_instruction and not closing and not a["tool_calls"] else None
        if required and not direct_provider:
            raise ValueError("Record a campaign stop reason before submitting a final report. " + required)
        clarification = (not closing and a["content"].startswith(CLARIFICATION)
                         and a["content"][len(CLARIFICATION):].strip())
        hard_cap_review = (closing and budget_review and budget_review() is not None
                           and _status(manifest, request_events)["search_stop_reason"] in HARD_REPORT_REASONS)
        premature = (not hard_cap_review and report_ready is not None and (closing or not a["tool_calls"])
                     and not required and not clarification and not report_ready())
        if premature and not closing:
            raise ValueError("Record a campaign stop reason before submitting a final report")
        assistant = _append(path, manifest, events, "assistant", request_id=request_id, provenance=provenance,
                            **({"recovery_instruction": required} if required else {}),
                            phase=tail.get("phase", "research"), request_to_response_seconds=max(0., time.time()-tail["ts"]), **a)
        if closing or not a["tool_calls"]:
            for tc in a["tool_calls"]:
                _append(path, manifest, events, "tool", tool_call_id=tc["id"], tool_name=tc["name"],
                        request_id=request_id, content="[denied] final reporting permits text only", elapsed_seconds=0.)
            if premature:
                _supervisor_report(path, manifest, events, "The session exhausted its turns before a campaign stop was recorded.")
            else:
                _finish_text(path, manifest, events, assistant)
                if required:
                    _resource_stop(path, manifest, events, resource_state, budget_review)
            return _status(manifest, events)
        names = {t["name"] for t in manifest["tools"]}
        protocol_limits = None
        if manifest.get("marvin_protocol") == 6:
            from agenticdd.marvin import session as marvin
            protocol_limits = marvin.limits(Path(path).parent)
        escalated = False
        for tc in a["tool_calls"]:
            name, ident = tc["name"], tc["id"]
            _append(path, manifest, events, "tool_started", tool_call_id=ident, tool_name=name, request_id=request_id)
            start = time.monotonic()
            unknown = name not in names or name not in handlers
            identity_name = "<unknown>" if unknown else name
            identity_args = {"valid_tools": sorted(names), "name": name} if unknown else tc["arguments"]
            meta = {}
            if escalated:
                meta["skipped_after_rejection"] = True
                content = '{"escalation":true,"skipped":true}'
            elif protocol_limits and marvin.rejection_limited(
                identity_name, identity_args, events, protocol_limits["identical_rejected_action_max"]
            ):
                content = "[error] identical_rejected_action_max reached. Change the call or consult the mathematician."
            elif resource_state is not None and resource_state()["exhausted"]:
                content = "[skipped] campaign resource allowance exhausted"
            elif budget_review and budget_review() is not None:
                content = "[skipped] an operator budget review decision is required"
            elif name not in names or name not in handlers:
                content = "[error] unknown tool '%s'" % name
            else:
                try:
                    token = _TOOL_CALL.set({"request_id": request_id, "tool_call_id": ident})
                    try:
                        value = handlers[name](**tc["arguments"])
                    finally:
                        _TOOL_CALL.reset(token)
                    if name == "inspect_campaign" and isinstance(value, dict):
                        current = _status(manifest, events)
                        value = dict(value, host_limits={k: current[k] for k in
                                     ("max_steps", "computational_steps_remaining", "report_turns_remaining")})
                    content = value if isinstance(value, str) else _bytes(value).decode("utf-8")
                except Exception as exc:
                    # A domain/argument error is an observation, never a successful result.
                    content = "[error] %s: %s" % (type(exc).__name__, exc)
            if protocol_limits:
                content, rejection, repeated = marvin.tool_receipt(
                    content, identity_name, identity_args, events,
                    protocol_limits["tool_response_tokens_max"], protocol_limits["identical_rejected_action_max"]
                )
                if rejection:
                    meta["rejection"] = rejection
                escalated = escalated or repeated
            _append(path, manifest, events, "tool", tool_call_id=ident, tool_name=name,
                    request_id=request_id, content=content, elapsed_seconds=time.monotonic() - start, **meta)
        if progress is not None:
            try:
                n = progress()
                if type(n) is not int or n < 0:
                    raise ValueError("progress observer must return a nonnegative count")
            except Exception as exc:
                _append(path, manifest, events, "observer_failed", error_type=type(exc).__name__)
                raise
            _append(path, manifest, events, "progress", observations=n)
            if manifest["budget"] and n > manifest["budget"] * 1.5 and not any(e.get("budget_nudge") for e in events):
                _append(path, manifest, events, "user", content=(
                    "You have used %s evaluations against a budget of %s. Wrap up now and report the best "
                    "verified result and its limitations." % (n, manifest["budget"])), budget_nudge=True)
        _append(path, manifest, events, "turn_consumed", request_id=request_id)
        stopped = _resource_stop(path, manifest, events, resource_state, budget_review)
        if stopped is not None:
            return stopped
        return _status(manifest, events)


def submit_turn(path, *, request_id, response, handlers, progress=None, provenance=None, resource_state=None,
                report_ready=None, budget_review=None, last_budget_decision=None, recovery_instruction=None):
    """Consume a caller-supplied ExternalHost or test-fixture response exactly once."""
    with _session_boundary(path, last_budget_decision):
        _require_review_decision(path, budget_review, resource_state)
        state = _submit(path, request_id=request_id, response=response, handlers=handlers,
                        progress=progress, provenance=provenance, resource_state=resource_state,
                        report_ready=report_ready, budget_review=budget_review, recovery_instruction=recovery_instruction)
        return _review_status(state, budget_review)




def reconcile_tools(root, *, reconcile, recovered_result, if_idle=None, budget_review=None):
    """Reconcile a stopped Marvin turn using the owning instrument's durable receipts."""
    with session_writer(root), _lock(root, blocking=False):
        return _reconcile_tools(root, reconcile=reconcile, recovered_result=recovered_result, if_idle=if_idle,
                                budget_review=budget_review)


def _reconcile_tools(root, *, reconcile, recovered_result, if_idle=None, budget_review=None):
    torn = {}
    manifest, events = _load(root, torn=torn)
    if torn:
        _restore_prefix(root, manifest, events, torn)
    current = _status(manifest, events)
    if current["status"] != "interrupted":
        if if_idle is not None and not torn:
            return if_idle()
        return dict(current, recovered=bool(torn))
    if _tail(events)["kind"] == "requested":
        receipt = reconcile()
        _supervisor_report(root, manifest, events,
                           "A model request was recorded before the incomplete write. "
                           "External dispatch and usage are unknown.",
                           recovered=True, request_id=_tail(events)["request_id"], recovery_receipt=receipt)
        return dict(_status(manifest, events), recovered=True, recovery=receipt)
    pending = _tail(events)
    if pending["kind"] == "research_dispatched":
        _supervisor_report(root, manifest, events,
                           "A research call was dispatched without a committed reply. Its usage is unknown.",
                           recovered=True, request_id=pending["request_id"])
        return dict(_status(manifest, events), recovered=True)
    if pending["kind"] in {"report_dispatched", "report_unavailable"}:
        reason = ("No complete reply was recorded after the reporting dispatch. Its usage is unknown."
                  if pending.get("dispatched", True) else "The configured provider could not start the reporting turn.")
        _supervisor_report(root, manifest, events, reason, recovered=True, request_id=pending["request_id"])
        return dict(_status(manifest, events), recovered=True)
    assistant = next(e for e in reversed(events) if e["kind"] == "assistant")
    request_id = assistant["request_id"]
    relevant = [e for e in events if e.get("request_id") == request_id]
    completed = {e["tool_call_id"] for e in relevant if e["kind"] == "tool"}
    started = {e["tool_call_id"] for e in relevant if e["kind"] == "tool_started"}
    _append(root, manifest, events, "recovery_started", request_id=request_id)
    receipt = reconcile()
    if not assistant["tool_calls"] or assistant.get("phase") == "final_report":
        _finish_text(root, manifest, events, assistant, recovered=True, recovery_receipt=receipt)
        return dict(_status(manifest, events), recovered=True, recovery=receipt)
    for call in assistant["tool_calls"]:
        if call["id"] in completed:
            continue
        if call["id"] in started:
            result = recovered_result(call, request_id)
        else:
            result = dict(status="skipped", executed=False,
                          reason="Call was not started before interruption; recovery did not execute it.")
        _append(root, manifest, events, "tool", request_id=request_id,
                tool_call_id=call["id"], tool_name=call["name"],
                content=_bytes(result).decode("utf-8"), elapsed_seconds=None,
                recovered=True, recovery_receipt=receipt)
    _append(root, manifest, events, "turn_consumed", request_id=request_id,
            recovered=True, recovery_receipt=receipt)
    if sum(e["kind"] == "assistant" for e in events) >= manifest["max_steps"]:
        _append(root, manifest, events, "report_opened", reason="step_cap", recovered=True,
                **_pending_review_notice("step_cap", budget_review))
    return dict(_status(manifest, events), recovered=True, recovery=receipt)


def _native_messages(raw):
    return [Message(role=m["role"], content=m["content"],
                    tool_calls=[ToolCall(**tc) for tc in m.get("tool_calls", [])],
                    tool_call_id=m.get("tool_call_id"), tool_name=m.get("tool_name"))
            for m in raw]


def run_provider(path, client, handlers, progress=None, resource_state=None, report_ready=None,
                 budget_review=None, last_budget_decision=None, recovery_instruction=None,
                 *, context_window=None, completion_reserve=0, context_summary=None):
    """The full for-each-turn rollover using a live configured provider.

    No tool or oracle is invoked here until the client emits its call. A failed
    model request leaves its original bound request pending for a deliberate retry.
    """
    limit = provider_context.input_allowance(context_window, completion_reserve)
    with _session_boundary(path, last_budget_decision) as writer_token:
        return _run_client(path, client, handlers, progress, resource_state, report_ready, writer_token, budget_review,
                           recovery_instruction, limit, completion_reserve, context_summary)


def provider_setup_failed(path, error, resource_state=None):
    """Keep research retriable; seal a due report when its provider cannot even be constructed."""
    with session_writer(path), _lock(path):
        manifest, events = _load(path)
        _resource_stop(path, manifest, events, resource_state)
        if manifest["transport"] != "provider" or _status(manifest, events)["status"] != "awaiting_final_report":
            return None
        request = _issue_request(path, manifest, events, resource_state)
        _append(path, manifest, events, "report_unavailable", request_id=request["request_id"],
                error_type=type(error).__name__, dispatched=False, usage=None)
        _supervisor_report(path, manifest, events, "The configured provider could not start the reporting turn.")
        return _status(manifest, events)


def _provider_view(req, events, limit, reserve, summary, recovery_instruction, **note_options):
    rejected = []
    for event in events:
        if event["kind"] != "context_rejected":
            continue
        # A larger explicit allowance can describe a newly served model window.
        # Keep the original refusal and request identity while starting a new preflight.
        previous = event.get("configured_input_allowance")
        if previous is None and event["provider_context_window"] is not None:
            previous = event["provider_context_window"] - event.get("completion_reserve", 0)
        # A rejected prompt's length does not establish the old serving window.
        # The first explicit allowance can therefore preflight an unknown window.
        if limit is None or (previous is not None and limit <= previous):
            rejected.append(event)
    attempts = [e for e in rejected if e["request_id"] == req["request_id"]]
    if len(attempts) >= 2:
        raise provider_context.ContextLimitError("The provider rejected the original and the smaller context for this turn. "
                                                "Supply the serving allowance if it was unknown, or increase the known "
                                                "allowance, to preflight the same turn again.")
    reported = next((e["provider_context_window"] for e in reversed(rejected) if e["provider_context_window"]), None)
    if reported is not None:
        limit = min(limit or reported, reported - reserve)
        if limit <= 0:
            raise provider_context.ContextLimitError("The provider's context window leaves no input allowance.")
    elif rejected:
        learned = next((e["context_view"]["input_allowance"] for e in reversed(events)
                        if e.get("context_retry") and e.get("context_view")), None)
        if learned:
            limit = min(limit or learned, learned)
    size = native_size = None
    if attempts:
        last = attempts[-1]
        previous_view = next((e["context_view"] for e in reversed(events)
                              if e.get("request_id") == req["request_id"] and "context_view" in e), {})
        size = previous_view.get("conservative_input_estimate", last["rejected_input_estimate"])
        observed = last.get("provider_input_tokens")
        if previous_view.get("input_count_method") == "llama.cpp":
            native_size = previous_view["estimated_input_tokens"]
        if observed:
            native_size = min(native_size or observed, observed)
        if native_size is None and note_options.get("native_count"):
            # Recover a previously unmetered original from its unchanged logical
            # messages. A historical compacted byte count cannot serve as a token count.
            if previous_view.get("compacted") is False:
                native_size = note_options["native_count"](req["messages"])
            if native_size is None:
                note_options["native_count"] = None
    # _history exposes operator steering and automatic corrections under the
    # same user role. Match their journal origin, never classify by text.
    user_events = (e for e in events if e["kind"] == "user" or e["kind"] == "report_opened" and "content" in e)
    corrections = {i for i, message in enumerate(req["messages"])
                   if message["role"] == "user" and next(user_events).get("host_instruction") == "capture_recovery"}
    view, evidence = provider_context.project(req, limit, summary, rejected_size=size, native_rejected_size=native_size,
                                             corrections=corrections, recovery_instruction=recovery_instruction,
                                             **note_options)
    return view, evidence, bool(attempts)


def _pending_request(events, req):
    pending = _tail(events)
    if pending["kind"] != "requested" or pending["request_id"] != req["request_id"]:
        raise RuntimeError("provider request is no longer pending")
    return pending


def _update_research_note(path, client, req, plan, reserve, writer_token):
    """Write at most once for this history prefix, outside the journal lock."""
    through = plan["note_through_turn"]
    with _lock(path):
        manifest, events = _load(path)
        _pending_request(events, req)
        previous = next((e for e in reversed(events)
                         if e["kind"] == "research_note_finished" and e.get("note") is not None), None)
        after = previous["through_turn"] if previous else 0
        if after >= through:
            return previous
        # A recorded start also covers a process exit during the auxiliary call.
        attempted = any(e["kind"] == "research_note_started" and e["after_turn"] == after
                        and e["through_turn"] >= through for e in reversed(events))
        if attempted:
            return previous
        output_limit = min(reserve or research_note.MAX_OUTPUT_TOKENS, research_note.MAX_OUTPUT_TOKENS)
        allowance = plan["input_allowance"] - max(0, output_limit - reserve)
        inputs = research_note.build_input(req, previous["note"] if previous else None, after, through, allowance)
        if not inputs:
            return previous
        started = _append(path, manifest, events, "research_note_started", request_id=req["request_id"],
                          writer_token=writer_token, model=client.model, after_turn=after, through_turn=through,
                          previous_note=previous["sha256"] if previous else None, input_allowance=allowance,
                          max_output_tokens=output_limit,
                          input_sha256=_digest([research_note.SYSTEM, [asdict(m) for m in inputs]]))

    start = time.monotonic()
    note = usage = error = None
    try:
        response = model_provider.write_research_note(client, manifest["provider"], inputs, research_note.SYSTEM,
                                                      output_limit)
        usage = _measured_note_usage(response.usage)
        note = research_note.parse(response)
        outcome = "complete" if note is not None else "invalid_response"
    except Exception as exc:
        outcome, error = "provider_failed", type(exc).__name__

    with _lock(path):
        manifest, events = _load(path)
        _pending_request(events, req)
        finished = _append(path, manifest, events, "research_note_finished", request_id=req["request_id"],
                           started_index=started["index"], through_turn=through, outcome=outcome, note=note,
                           error_type=error, usage=usage, elapsed_seconds=time.monotonic() - start)
        return finished if note is not None else previous


def _prepare_dispatch(path, client, req, context_limit, reserve, summary, recovery_instruction, writer_token):
    measure = getattr(client, "count_input_tokens", None)
    native_count = (lambda rows: measure(_native_messages(rows), req["tools"], req["system"])) if measure else None

    def record(manifest, events, messages, view, retry, pending):
        event = "report_dispatched" if req.get("phase") == "final_report" else "research_dispatched"
        _append(path, manifest, events, event, request_id=req["request_id"], writer_token=writer_token,
                context_view=view, context_retry=retry)
        return messages, view, pending

    with _lock(path):
        manifest, events = _load(path)
        pending = _pending_request(events, req)
        room = research_note.MAX_MESSAGE_COST if manifest["transport"] == "provider" else 0
        messages, view, retry = _provider_view(req, events, context_limit, reserve, summary, recovery_instruction,
                                               note_reserve=room, native_count=native_count)
        if not view.get("note_through_turn"):
            return record(manifest, events, messages, view, retry, pending)
    saved = None
    if view["note_capacity"] >= research_note.MIN_MESSAGE_COST:
        saved = _update_research_note(path, client, req, view, reserve, writer_token)
    render_note = partial(research_note.render_for_room, saved["note"]) if saved else None
    with _lock(path):
        manifest, events = _load(path)
        pending = _pending_request(events, req)
        # Refresh the ledger after inference and return unused note space to recent turns.
        messages, view, retry = _provider_view(req, events, context_limit, reserve, summary, recovery_instruction,
                                               render_note=render_note, native_count=native_count)
        if view.get("research_note_included"):
            view["research_note_sha256"] = saved["sha256"]
            view["research_note_through_turn"] = saved["through_turn"]
        return record(manifest, events, messages, view, retry, pending)


def _run_client(path, client, handlers, progress, resource_state, report_ready, writer_token, budget_review,
                recovery_instruction, context_limit, completion_reserve, context_summary):
    while True:
        state = status(path, resource_state, budget_review=budget_review)
        if state["transport"] not in ("provider", "test_fixture"):
            raise ValueError("run_provider requires a provider or explicit test_fixture session")
        if state["transport"] == "provider" and not is_configured_client(state["provider"], client):
            raise ValueError("configured provider adapter required; inject fake clients only in test_fixture sessions")
        if state["status"] not in MODEL_BOUNDARIES:
            return state
        if resource_state is not None:
            stopped = _resource_boundary(path, resource_state, budget_review)
            if stopped is not None and stopped["status"] not in MODEL_BOUNDARIES:
                return stopped
        if client.model != state["model"]:
            raise ValueError("client model differs from bound session model")
        req = _request_turn(path, resource_state, budget_review, sdk_dispatch=True)
        closing = req.get("phase") == "final_report"
        try:
            messages, view, pending = _prepare_dispatch(path, client, req, context_limit, completion_reserve,
                                                        context_summary, recovery_instruction, writer_token)
        except provider_context.ContextLimitError as exc:
            with _lock(path):
                manifest, events = _load(path)
                pending = _pending_request(events, req)
                if closing:
                    _append(path, manifest, events, "report_unavailable", request_id=req["request_id"],
                            error_type=type(exc).__name__, dispatched=False, usage=None)
                    _supervisor_report(path, manifest, events, str(exc))
                    return _status(manifest, events)
                if events[-1]["kind"] != "context_unavailable" or events[-1]["reason"] != str(exc):
                    _append(path, manifest, events, "context_unavailable", request_id=req["request_id"],
                            requested_index=pending["index"], reason=str(exc), dispatched=False)
                raise
        start = time.monotonic()
        try:
            result = client.chat(_native_messages(messages), req["tools"], req["system"])
        except Exception as exc:
            with _lock(path):
                manifest, events = _load(path)
                if _tail(events).get("request_id") != req["request_id"]:
                    raise ValueError("stale provider request") from exc
                rejection = provider_context.context_rejection(exc)
                if rejection is not None:
                    _append(path, manifest, events, "context_rejected", request_id=req["request_id"],
                            requested_index=pending["index"], rejected_input_estimate=view["estimated_input_tokens"],
                            configured_input_allowance=context_limit, completion_reserve=completion_reserve,
                            error_type=type(exc).__name__, **rejection)
                    continue
                if not closing:
                    _append(path, manifest, events, "research_dispatch_failed", request_id=req["request_id"],
                            requested_index=pending["index"], error_type=type(exc).__name__, usage=None)
                    raise
                _append(path, manifest, events, "report_unavailable", request_id=req["request_id"],
                        error_type=type(exc).__name__, elapsed_seconds=time.monotonic()-start, usage=None)
                _supervisor_report(path, manifest, events, "The provider could not supply the final report.")
                return _status(manifest, events)
        state = _submit(path, request_id=req["request_id"], response=asdict(result), handlers=handlers,
                        progress=progress, direct_provider=True, resource_state=resource_state, report_ready=report_ready,
                        budget_review=budget_review, recovery_instruction=recovery_instruction, provenance={
                            "source": ("provider_client.chat" if state["transport"] == "provider"
                                       else "injected_test_fixture.chat"), "client_class": type(client).__name__,
                            "requested_model": client.model, "chat_elapsed_seconds": time.monotonic() - start,
                        })
        if state["status"] not in MODEL_BOUNDARIES:
            return _review_status(state, budget_review)
