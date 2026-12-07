import json
from pathlib import Path

import pytest

from agenticdd import move_program


def read(source, *path):
    return ["get", source, *path]


def edit(path, value):
    return {"path": path, "value": value}


def test_relative_translation_preserves_first_polynomial_and_uses_original_coefficients():
    # g(x) = a + bx + cx² -> (a+b+c) + (b+2c)x + cx² in F5.
    coefficients = [read("candidate", "polynomials", 1, i) for i in range(3)]
    a, b, c = coefficients
    proposal = {"edits": [
        edit(["polynomials", 1, 0], ["mod", ["add", ["add", a, b], c], 5]),
        edit(["polynomials", 1, 1], ["mod", ["add", b, ["mul", 2, c]], 5]),
    ]}
    original = {"polynomials": [[2, 0, 1], [3, 0, 1]]}
    out, work = move_program.apply(proposal, original, original, seed=13)
    assert out == {"polynomials": [[2, 0, 1], [4, 2, 1]]}
    assert original["polynomials"][1] == [3, 0, 1]
    assert work == move_program.work_bound(proposal) > 0




def test_recipe_on_different_schema_can_read_parent_and_seed_and_swap_simultaneously():
    proposal = {"edits": [
        edit(["matrix", 0, 0], read("candidate", "matrix", 0, 1)),
        edit(["matrix", 0, 1], read("candidate", "matrix", 0, 0)),
        edit(["matrix", 1, 0], read("parent", "matrix", 0, 0)),
        edit(["matrix", 1, 1], ["sub", ["mul", 2, ["randbelow", 2]], 1]),
    ]}
    candidate = {"matrix": [[1, -1], [1, -1]]}
    parent = {"matrix": [[-1, -1], [1, 1]]}
    first = move_program.apply(proposal, parent, candidate, 4)
    assert first == move_program.apply(proposal, parent, candidate, 4)
    assert first[0]["matrix"][0] == [-1, 1]
    assert first[0]["matrix"][1][0] == -1
    assert first[0]["matrix"][1][1] in {-1, 1}
    assert first[1] == move_program.work_bound(proposal)


def test_identity_and_float_coordinates():
    original = {"points": [-0.5]}
    identical, work = move_program.apply({"edits": []}, {}, original, 0)
    assert (identical, work) == (original, 0)
    identical["points"][0] = 100
    program = {"edits": [edit(["points", 0], ["mul", read("candidate", "points", 0), 0.5])]}
    assert move_program.apply(program, {}, original, 0)[0] == {"points": [-0.25]}


def test_replay_is_identical_for_in_memory_and_serialized_parent_rows():
    row = [1, -1]
    original = {"matrix": [row, row]}
    program = {"edits": [edit(["matrix", 0, 0], -1)]}
    expected = {"matrix": [[-1, -1], [1, -1]]}
    assert move_program.apply(program, original, original, 0)[0] == expected
    replayed = json.loads(json.dumps(original))
    assert move_program.apply(program, replayed, replayed, 0)[0] == expected


def test_candidate_must_be_a_bounded_json_tree():
    cyclic = []
    cyclic.append(cyclic)
    for candidate in (cyclic, [float("nan")], {0: 1}, object()):
        with pytest.raises(move_program.MoveError) as error:
            move_program.apply({"edits": []}, {}, candidate, 0)
        assert error.value.work == 0


@pytest.mark.parametrize("program", [
    {"edits": [edit(["x"], ["import", "os"])]},
    {"edits": [edit(["x"], ["get", "campaign", "sealed"])]},
    {"edits": [edit(["x"], ["get", "parent", True])]},
    {"edits": [edit(["x"], ["get", "parent", -1])]},
    {"edits": [edit(["x"], float("inf"))]},
    {"edits": [edit(["x"], 1 << 500)]},
    {"edits": [edit(["x"], True)]},
    {"edits": [edit([], 1)]},
    {"edits": [edit(["x"], 1), edit(["x"], 2)]},
    {"edits": [edit(["x"], 1), edit(["x", 0], 2)]},
    {"edits": [edit(["x"] * 100, 1)]},
    {"edits": [edit(["x"], ["randbelow", 0])]},
])
def test_invalid_programs_are_rejected_before_sampling(program):
    with pytest.raises(ValueError):
        move_program.work_bound(program)


@pytest.mark.parametrize("path,value", [
    (["missing"], 1),
    (["a", 9], 1),
    (["a"], 3),
    (["a", 0], ["get", "candidate", "a"]),
    (["a", 0], ["mod", 1, 0]),
    (["a", 0], ["mul", 1 << 100, 1 << 100]),
])
def test_failed_draws_retain_a_bounded_work_count_and_original(path, value):
    program = {"edits": [edit(["a", 1], 13), edit(path, value)]}
    # For the attempt to replace the entire container, avoid duplicate prefix writes.
    if path == ["a"]:
        program["edits"] = [edit(path, value)]
    candidate = {"a": [1, 2]}
    bound = move_program.work_bound(program)
    with pytest.raises(move_program.MoveError) as error:
        move_program.apply(program, {}, candidate, 0)
    assert 0 < error.value.work <= bound
    assert candidate == {"a": [1, 2]}


def test_deep_or_oversized_program_is_rejected_during_validation():
    expression = 1
    for _ in range(200):
        expression = ["add", expression, 1]
    with pytest.raises(ValueError):
        move_program.work_bound({"edits": [edit(["x"], expression)]})
    with pytest.raises(ValueError):
        move_program.work_bound({"edits": [edit([i], i) for i in range(1000)]})
    wide_expression = 2
    for _ in range(10):
        wide_expression = ["add", wide_expression, wide_expression]
    with pytest.raises(ValueError, match="maximum work"):
        move_program.work_bound({"edits": [edit([i], wide_expression) for i in range(5)]})
