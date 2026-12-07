import json
from types import SimpleNamespace

import pytest

from agenticdd.llm import research_note
from agenticdd.llm.provider import ChatResponse, ToolCall
from agenticdd.llm.provider_context import project


NOTE = {
    "hypotheses": ["A degree-3 factor may explain the repeated roots."],
    "rejected_approaches": ["The diagonal family was singular in each trial."],
    "next_experiment": "Cross the two nonsingular families.",
}


def reply(value, stop_reason="stop", calls=()):
    return ChatResponse(json.dumps(value), list(calls), stop_reason)


@pytest.mark.parametrize("reason", ["stop", "end_turn"])
def test_qualitative_note_round_trips_as_untrusted_assistant_text(reason):
    note = research_note.parse(reply(NOTE, reason))
    assert note == NOTE
    rendered = research_note.render(note)
    assert set(rendered) == {"role", "content"} and rendered["role"] == "assistant"
    assert "non-authoritative" in rendered["content"].lower()
    assert all(value in rendered["content"] for value in [*NOTE["hypotheses"], *NOTE["rejected_approaches"], NOTE["next_experiment"]])


def test_retraction_and_missing_evidence_can_be_reported_without_invention():
    empty = {"hypotheses": [], "rejected_approaches": [], "next_experiment": ""}
    assert research_note.parse(reply(empty)) == empty


@pytest.mark.parametrize("response", [
    reply(NOTE, "length"),
    reply(NOTE, "max_tokens"),
    reply(NOTE, "content_filter"),
    reply(NOTE, calls=[ToolCall("a", "commit_job", {})]),
    ChatResponse("Here is a note:\n" + json.dumps(NOTE), [], "stop"),
    ChatResponse(json.dumps(NOTE)[:-1], [], "stop"),
    ChatResponse('{"hypotheses":["wrong"],' + json.dumps(NOTE)[1:], [], "stop"),
    reply(dict(NOTE, budget=150)),
    reply({"hypotheses": [], "next_experiment": ""}),
    reply(dict(NOTE, rejected_approaches="discard this")),
    reply(dict(NOTE, hypotheses=[8])),
    reply(dict(NOTE, hypotheses=["  "])),
    reply(dict(NOTE, next_experiment={"tool": "commit_job"})),
    reply(dict(NOTE, hypotheses=["hi"] * 15)),
    reply(dict(NOTE, next_experiment="x" * 2000)),
    reply(dict(NOTE, hypotheses=["\ud800"])),
])
def test_malformed_oversized_or_incomplete_responses_yield_no_note(response):
    assert research_note.parse(response) is None


def input_cost(system, messages):
    _, estimate = project({"system": system, "tools": [], "messages": messages}, limit=None)
    return estimate["estimated_input_tokens"]


def test_dispatch_note_fits_whole_ideas_by_next_experiment_then_breadth():
    note = {"hypotheses": ["A" * 170, "The two families may intersect.", "A tie."],
            "rejected_approaches": ["The reflected family repeats the original. " + "β" * 20],
            "next_experiment": "Test the intersection."}
    expected = dict(note, hypotheses=note["hypotheses"][1:2])
    assert research_note.parse(reply(note)) == note
    expected_message = research_note.render(expected)
    room = input_cost("", [expected_message]) - input_cost("", [])
    assert research_note.render_for_room(note, room) == expected_message
    assert research_note.render_for_room(note, research_note.MAX_MESSAGE_COST) == research_note.render(note)


def test_dispatch_note_skips_whole_oversize_ideas_without_clipping_or_mutation():
    rejected = 'The orbit repeated "α".'
    note = {"hypotheses": ["h" * 100], "rejected_approaches": [rejected], "next_experiment": "n" * 150}
    expected = {"hypotheses": [], "rejected_approaches": [rejected], "next_experiment": ""}
    message = research_note.render(expected)
    room = input_cost("", [message]) - input_cost("", [])
    stored = json.dumps(note)
    assert research_note.render_for_room(note, room) == message
    assert research_note.render_for_room(note, room - 1) is None
    assert json.dumps(note) == stored
    assert research_note.render_for_room(dict(expected, rejected_approaches=[]), room) is None


def test_accepted_escaped_multibyte_note_fits_reserved_message_cost():
    budget = research_note.MAX_MESSAGE_COST
    assert 0 < budget <= 1800
    base = input_cost("", [])
    for copies in (1, 10, 25, 50, 100):
        rich = '\"\\🔬' * copies
        note = research_note.parse(reply(dict(NOTE, rejected_approaches=[rich] * 3)))
        if copies == 1:
            assert note is not None
        if note is not None:
            assert input_cost("", [research_note.render(note)]) - base <= budget


def evidence(turn, padding=""):
    return [
        {"role": "assistant", "content": f"Claim-{turn}.{padding}",
         "reasoning_content": "PRIVATE-THOUGHT", "tool_calls": [
             {"id": f"p{turn}", "name": f"propose_{turn}", "arguments": {
                 "centers": [[padding]], "hypothesis": f"Family-{turn}.{padding}",
                 "prediction": f"Outcome-{turn}.{padding}", "thinking": "PRIVATE-THOUGHT"}}]},
        {"role": "tool", "content": f"Observation-{turn}.{padding}",
         "tool_call_id": f"p{turn}", "tool_name": f"propose_{turn}"},
    ]


def test_writer_uses_previous_note_and_requested_public_turns_only():
    request = {"system": "SYSTEM-SECRET", "ledger": {"private": "HOST-PRIVATE"}, "messages": [
        {"role": "user", "content": "OPERATOR-STEERING"}, *evidence(1),
        {"role": "system", "content": "Current campaign limits: OLD-LIMIT"},
        *evidence(2), *evidence(3), *evidence(4),
    ]}
    native = research_note.build_input(request, NOTE, 1, 3, 5000)
    assert len(native) == 1 and native[0].role == "user" and not native[0].tool_calls
    content = native[0].content
    assert NOTE["hypotheses"][0] in content
    for turn in (2, 3):
        for field in ("Claim-", "Family-", "Outcome-", "Observation-", "propose_"):
            assert field + str(turn) in content
    for excluded in ("Claim-1", "Observation-4", "SYSTEM-SECRET", "HOST-PRIVATE",
                     "OPERATOR-STEERING", "PRIVATE-THOUGHT", "OLD-LIMIT"):
        assert excluded not in content


def test_large_receipts_keep_cross_turn_coverage_within_full_wire_budget():
    padding = '\"\\🔬' * 8000
    history = [message for turn in range(1, 7) for message in evidence(turn, padding)]
    for allowance in (100, 2300, 4000, 6000, None):
        native = research_note.build_input({"messages": history}, None, 0, 6, allowance)
        if allowance == 100:
            assert not native
            continue
        raw = [{"role": m.role, "content": m.content} for m in native]
        assert raw and input_cost(research_note.SYSTEM, raw) <= (allowance or 8192)
        assert "Claim-1" in native[0].content and "Observation-6" in native[0].content
        if allowance in (6000, None):
            assert all(f"Family-{turn}" in native[0].content for turn in range(1, 7))


def test_writer_skips_empty_range_and_ranges_without_public_material():
    request = {"messages": [{"role": "assistant", "content": "", "reasoning_content": "hidden"}]}
    assert research_note.build_input(request, NOTE, 0, 1, 3000) == []
    assert research_note.build_input({"messages": evidence(1)}, NOTE, 1, 1, 3000) == []


def test_embedded_model_thinking_is_excluded_before_visible_statement_is_clipped():
    request = {"messages": [
        {"role": "assistant", "content": "<think>PRIVATE PHRASE</think>Compare odd genera."},
        {"role": "assistant", "content": "<think>INCOMPLETE PRIVATE THOUGHT"},
    ]}
    text = research_note.build_input(request, None, 0, 2, 3500)[0].content
    assert "Compare odd genera" in text and "PRIVATE" not in text


def test_unknown_public_fields_and_nested_forecasts_survive_a_crowded_turn():
    calls = [
        {"id": str(i), "name": "inspect_" + str(i), "arguments": {}}
        for i in range(63)
    ] + [{"id": "last", "name": "try_variant", "arguments": {
        "parameters": ["vector component"] * 4000, "source": "irrelevant" * 10000,
        "idea": "Pair inverse characters.", "forecast": {
            "expected_gain": 2, "rationale": "Opposite traces cancel."}}}]
    request = {"messages": [
        {"role": "assistant", "content": "The involution may explain the tie.", "tool_calls": calls},
        *[{"role": "tool", "content": "Public receipt for " + call["name"] + ".",
           "tool_name": call["name"], "tool_call_id": call["id"]} for call in calls],
    ]}
    text = research_note.build_input(request, None, 0, 1, 2600)[0].content
    assert "The involution" in text and "Pair inverse" in text and "Opposite traces" in text
    assert "try_variant" in text and "Public receipt" in text and "vector component" not in text


def test_marked_reasoning_is_excluded_from_all_source_channels_and_model_notes():
    request = {"messages": [
        {"role": "assistant", "content": "PRIVATE</think>Visible claim.", "tool_calls": [
            {"id": "a", "name": "propose", "arguments": {
                "hypothesis": "<think>PRIVATE</think>Visible hypothesis.",
                "reasoning_content": "PRIVATE", "forecast": {"thinking": "PRIVATE"}}}]},
        {"role": "tool", "tool_name": "propose", "tool_call_id": "a",
         "content": "<think>PRIVATE</think>Observed failure."},
    ]}
    text = research_note.build_input(request, None, 0, 1, 4000)[0].content
    assert "PRIVATE" not in text
    assert all(value in text for value in ("Visible claim", "Visible hypothesis", "Observed failure"))
    assert research_note.parse(reply(dict(NOTE, hypotheses=["<think>PRIVATE</think>"]))) is None


@pytest.mark.parametrize("response", [
    None, {}, SimpleNamespace(tool_calls=[]), SimpleNamespace(tool_calls=[], stop_reason="stop"),
    ChatResponse(json.dumps(NOTE), None, "stop"),
])
def test_invalid_provider_envelope_returns_no_note(response):
    assert research_note.parse(response) is None
