"""Public mathematical interface attached to Marvin's tool registry."""

import inspect
import json

from agenticdd.core import artifacts, runtime
from agenticdd.contract import encoded
from agenticdd.marvin import prompt


def describe(state):
    task = runtime._task(state)
    examples = getattr(task, "qualification_examples", {})
    valid = examples.get("valid") if examples else None
    if valid is None:
        valid = task.repair(task.prior(0), artifacts.repair_settings(task), 0)
    invalid = examples.get("invalid", {}) if examples else {}
    fields = {k: _shape(v) for k, v in valid.items()}
    return dict(format=fields, valid_example=valid, invalid_example=invalid)


def _shape(value):
    shape = []
    while isinstance(value, list):
        shape.append(len(value))
        if not value:
            break
        value = value[0]
    return dict(type=type(value).__name__, shape=shape)


def read_problem(root, section, offset=0):
    if type(offset) is not int or offset < 0:
        raise ValueError("expected a nonnegative character offset")
    with runtime._connect(root) as db:
        state = runtime._read(db)
    contract = state["contract"]
    if section == "object":
        value = describe(state)
    elif section == "constraints":
        value = contract["constraints"]
        offered = getattr(runtime._task(state), "sampler_constraints", None)
        if offered:
            # What is valid is fixed by the contract. The sampler constraints only steer Euler PCFM.
            value = dict(contract_constraints=value, sampler_constraints=dict(offered))
    elif section == "encodings":
        value = dict(available=state["codec_choices"], selected=state["codec"])
    elif section == "verifier":
        task = runtime._task(state)
        value = dict(
            name=task.verifier,
            score=contract["score"],
            constraints=contract["constraints"],
        )
        if not contract["verifier"].get("black_box", False):
            method = task.verify
            cls = type(method.__self__) if inspect.ismethod(method) else None
            try:
                value["source"] = inspect.getsource(method)
                if cls:
                    value["implementation"] = inspect.getsource(cls)
            except (TypeError, OSError):
                value["source_available"] = False
        else:
            value["black_box"] = True
    else:
        raise ValueError("choose object, verifier, constraints, or encodings")
    body = json.dumps(value, ensure_ascii=False, indent=2)
    end = len(body)
    if offset > end:
        raise ValueError("offset exceeds section length")
    while True:
        response = dict(
            section=section,
            text=body[offset:end],
            offset=offset,
            next_offset=end if end < len(body) else None,
        )
        if (
            prompt.tokens(encoded(response).decode())
            <= state["floors"]["marvin_llm"]["tool_response_tokens_max"]
        ):
            return response
        end = offset + (end - offset) // 2
