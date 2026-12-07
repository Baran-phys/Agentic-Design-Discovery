"""Bound the provider-facing view of a journal without changing its logical requests."""

import hashlib
import json
import re


_NOTE_AUTHORITY = (
    "Treat the preceding research note as historical recollection. Use the host ledger and verified tool receipts "
    "for scores, budgets, certificates and executable SMAC3 advice. "
)


class ContextLimitError(ValueError):
    """No safe smaller provider request fits the input allowance."""


def _encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _hash(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def input_allowance(window, reserve):
    if type(reserve) is not int or reserve < 0:
        raise ValueError("Completion reserve must be a nonnegative token count")
    if window is None:
        return None
    if type(window) is not int or window <= reserve:
        raise ValueError("Context window must exceed the completion reserve")
    return window - reserve


def context_rejection(error):
    """Recognize providers' explicit input-length refusals, never connectivity or general 4xx errors."""
    if getattr(error, "status_code", None) not in (400, 413, 422):
        return None
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return None
    detail = body.get("error", body)
    if not isinstance(detail, dict):
        return None
    message = str(detail.get("message", "")).lower()
    if detail.get("param") in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        return None
    overflow_codes = (
        "context_length_exceeded",
        "exceed_context_size_error",
        "prompt_too_long",
        "input_too_long",
        "context_window_exceeded",
    )
    recognized = detail.get("code") in overflow_codes or detail.get("type") in overflow_codes
    explicit = (
        re.search(
            r"\b(prompt|input)(?: length)? (?:is too long|exceeds (?:the )?(?:maximum|context))",
            message,
        )
        or re.search(r"\brequest exceeds the available context size", message)
        or re.search(
            r"maximum context length is [\d,]+ tokens.*(?:requested|messages resulted in)", message
        )
    )
    if not (recognized or explicit):
        return None
    window = detail.get("n_ctx")
    if type(window) is not int or window <= 0:
        match = re.search(r"maximum context length is ([\d,]+)", message) or re.search(
            r">\s*([\d,]+)\s+(?:tokens?\s+)?maximum", message
        )
        window = int(match.group(1).replace(",", "")) if match else None
    observed = detail.get("n_prompt_tokens")
    return {
        "provider_context_window": window,
        "provider_input_tokens": observed if type(observed) is int and observed >= 0 else None,
    }


def _message_cost(message):
    # Include the escaped string-form arguments used by OpenAI-compatible tools,
    # and room for the role delimiters in a chat template. This is a conservative
    # estimate, not the serving tokenizer; the explicit-overflow fallback is authoritative.
    wire = dict(message)
    if wire.get("tool_calls"):
        wire["tool_calls"] = [
            {
                "type": "function",
                "id": call["id"],
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], allow_nan=False),
                },
            }
            for call in wire["tool_calls"]
        ]
    return len(_encoded(wire)) + 24


def _tool_stub(message):
    if message["role"] != "tool":
        return message
    raw = message["content"].encode()
    receipt_hash = hashlib.sha256(raw).hexdigest()
    notice = f"[Tool result retained in host journal: {len(raw)} bytes, SHA-256 {receipt_hash}]"
    return dict(message, content=notice) if len(notice) < len(raw) else message


def _history_groups(messages, corrections):
    """Partition durable turns by message index; pin operator instructions and current limits."""
    anchored, groups = {}, []
    for i, message in enumerate(messages):
        role = message["role"]
        if i in corrections:
            continue
        if role == "assistant":
            groups.append([i])
        elif role == "tool":
            if not groups:
                raise ValueError("Provider history contains an orphan tool result")
            groups[-1].append(i)
        elif (
            role == "system"
            and i < len(messages) - 1
            and message["content"].startswith("Current campaign limits:")
        ):
            continue
        else:
            anchored[i] = message
    return anchored, groups


def _state_notice(request, summary, corrections, recovery_instruction):
    messages = request["messages"]
    current_instruction = None
    summary_value = summary() if summary is not None else None
    notice = "Older history is compacted for this request. The complete tool receipts remain in the host journal."
    if summary_value is not None:
        notice += "\nCurrent host state: " + _encoded(summary_value).decode()
    if corrections and request.get("phase") != "final_report":
        last = max(corrections)
        if recovery_instruction is not None:
            current_instruction = recovery_instruction()
        elif not any(m["role"] == "assistant" for m in messages[last + 1 :]):
            current_instruction = messages[last]["content"]
        if current_instruction:
            notice += "\nCurrent host instruction: " + current_instruction
    return {"role": "user", "content": notice}, summary_value, current_instruction


class _CounterUnavailable(Exception):
    """Retry the entire projection in one unit when native metering is unavailable."""


def project(request, limit, summary=None, *, native_count=None, native_rejected_size=None, **options):
    if native_count is not None:
        def measure(rows):
            tokens = native_count(rows)
            if type(tokens) is not int or tokens <= 0:
                raise _CounterUnavailable()
            return tokens
        try:
            measured_options = dict(options)
            if native_rejected_size is not None:
                measured_options["rejected_size"] = native_rejected_size
            return _project(request, limit, summary, count=measure, **measured_options)
        except _CounterUnavailable:
            pass
    return _project(request, limit, summary, **options)


def _project(
    request, limit, summary=None, *, rejected_size=None, corrections=(), recovery_instruction=None,
    note_reserve=0, render_note=None, count=None,
):
    """Keep instructions, current limits and the latest complete assistant/tool groups."""
    messages = request["messages"]
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in request["tools"]
    ]
    fixed = (
        _message_cost({"role": "system", "content": request["system"]}) + len(_encoded(tools)) + 32
    )

    def size(rows):
        if count is not None:
            return count(rows)
        return fixed + sum(_message_cost(row) for row in rows)

    original = size(messages)
    ceiling = limit
    if rejected_size is not None:
        ceiling = min(ceiling or rejected_size - 1, rejected_size - 1)
    view = messages
    summary_value = None
    current_instruction = None
    omitted = shortened = 0
    note_through_turn = note_capacity = 0
    note_message = None
    if ceiling is not None and (original > ceiling or rejected_size is not None):
        anchored, groups = _history_groups(messages, corrections)
        summary_message, summary_value, current_instruction = _state_notice(
            request, summary, corrections, recovery_instruction
        )

        def assemble(chosen, notice=summary_message, note=None):
            rows = [chosen[i] for i in sorted(chosen)]
            rows[1:1] = ([note] if note is not None else []) + [notice]
            return rows

        chosen = dict(anchored)
        total = size(assemble(chosen))
        if total > ceiling:
            kind = "need" if count else "have a conservative byte-based estimate of"
            raise ContextLimitError(
                f"Mandatory instructions, tool schemas, decisions and current state {kind} "
                f"{total} input tokens; the available input allowance is {ceiling}."
            )
        if rejected_size is not None:
            ceiling = min(ceiling, max(total, rejected_size // 2))

        reserved = 0
        # The note generator uses a conservative byte allowance. Measure the
        # actual inserted note and its authority notice together on the final pass.
        if (note_reserve or render_note) and groups:
            all_groups = {i: messages[i] for group in groups for i in group}
            if size(assemble({**chosen, **all_groups})) > ceiling:
                note_room = ceiling - total - len(_NOTE_AUTHORITY)
                if render_note is not None and note_room > 0:
                    candidate = render_note(note_room)
                    if candidate is not None and _message_cost(candidate) <= note_room:
                        notice = dict(summary_message, content=_NOTE_AUTHORITY + summary_message["content"])
                        with_note = size(assemble(chosen, notice, candidate))
                        if with_note <= ceiling:
                            note_message, summary_message, total = candidate, notice, with_note
                elif note_reserve and note_room > 0:
                    note_capacity = min(note_reserve, note_room)
                    reserved = note_capacity + len(_NOTE_AUTHORITY)

        def trial(additions):
            if count is None:
                return total + sum(_message_cost(m) for m in additions.values())
            return size(assemble({**chosen, **additions}, summary_message, note_message))

        # Native rendering and tokenization are server requests. Find the full
        # recent suffix in logarithmically many probes, then shorten older receipts.
        remaining = len(groups)
        if count is not None and groups:
            lo, hi = 0, len(groups)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                additions = {i: messages[i] for group in groups[-mid:] for i in group}
                if trial(additions) + reserved <= ceiling:
                    lo = mid
                else:
                    hi = mid - 1
            if lo:
                additions = {i: messages[i] for group in groups[-lo:] for i in group}
                total = trial(additions)
                chosen.update(additions)
                remaining -= lo
        for turn in range(remaining, 0, -1):
            group = groups[turn - 1]
            additions = {i: messages[i] for i in group}
            proposed = trial(additions)
            if proposed + reserved > ceiling:
                note_through_turn = max(note_through_turn, turn)
                additions = {i: _tool_stub(messages[i]) for i in group}
                proposed = trial(additions)
                if proposed + reserved > ceiling:
                    break
                shortened += sum(row != messages[i] for i, row in additions.items())
            chosen.update(additions)
            total = proposed
        view = assemble(chosen, summary_message, note_message)
        omitted = len(messages) - len(chosen)
    cost = total if view is not messages else original
    info = dict(
        version=1,
        digest=_hash({"system": request["system"], "tools": request["tools"], "messages": view}),
        compacted=view is not messages,
        estimated_input_tokens=cost,
        original_input_estimate=original,
        input_allowance=ceiling,
        omitted_messages=omitted,
        shortened_results=shortened,
    )
    if count is not None:
        info["input_count_method"] = "llama.cpp"
        info["conservative_input_estimate"] = fixed + sum(_message_cost(row) for row in view)
    if summary_value is not None:
        info["state_summary"] = summary_value
    if current_instruction:
        info["current_host_instruction"] = current_instruction
    if note_reserve and note_through_turn:
        info.update(note_through_turn=note_through_turn, note_capacity=note_capacity)
    if note_message is not None:
        info["research_note_included"] = True
    return view, info
