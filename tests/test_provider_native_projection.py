"""Serving-token limits on required text and compacted tool groups."""

import json
import pytest
from agenticdd.llm import provider_context


def test_native_projection_counts_complete_views_at_the_boundary():
    req = dict(
        system="abcdefgh " * 1200,
        tools=[],
        messages=[{"role": "user", "content": "keep goal"}],
    )

    def measure(rows):
        return 2700 + len(rows)

    view, evidence = provider_context.project(req, 2701, native_count=measure)
    assert view == req["messages"]
    assert (
        evidence["input_count_method"] == "llama.cpp"
        and evidence["estimated_input_tokens"] == 2701
    )
    with pytest.raises(provider_context.ContextLimitError):
        provider_context.project(req, 2700, native_count=measure)


def test_native_compaction_keeps_host_state_and_truncates_verified_receipts():
    req = dict(
        system="abcdefgh " * 1200,
        tools=[],
        messages=[
            {"role": "user", "content": "original goal"},
            {
                "role": "assistant",
                "content": "measure",
                "tool_calls": [dict(id="r", name="read", arguments={})],
            },
            {"role": "tool", "content": "several " * 5000, "tool_call_id": "r"},
            {"role": "system", "content": "Current campaign limits: bound"},
        ],
    )
    counts = []

    def measure(rows):
        value = 2200 + len(json.dumps(rows)) // 3
        counts.append(value)
        return value

    view, evidence = provider_context.project(
        req, 2800, lambda: {"advice": "pinned"}, native_count=measure, note_reserve=200
    )
    assert evidence["compacted"] and evidence["shortened_results"] == 1
    assert evidence["note_through_turn"] == 1
    assert evidence["estimated_input_tokens"] == measure(view) <= 2800
    assert view[0] == req["messages"][0] and "pinned" in view[1]["content"]
    assert view[-1] == req["messages"][-1]
    assert view[-2]["tool_call_id"] == view[-3]["tool_calls"][0]["id"]
    assert counts[0] > 2800
