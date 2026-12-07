"""Selecting a copy-prone radius by true score must still leave formal guards binding."""

import sqlite3
from agenticdd.sampling import capture


def test_inclusive_radius_rank_uses_exact_rational_rewards_and_keeps_fitted_copy_guard(
    tmp_path,
):
    from agenticdd.sampling import radius

    def row(key, score):
        return dict(key=key, score=score, valid=True, sealed=False)

    parent = row("parent", "3/2")
    better = row("new", "11/7")
    worse = row("worse", "7/5")

    def group(noise):
        children = (
            [parent, better, better, better]
            if noise == 0.01
            else [worse] * 2 + [better] * 2
        )
        return dict(
            parent=parent, learned=children, zero=[worse] * 4, random_edit=[worse] * 4
        )

    selection = radius.sweep(
        store=radius.Store(sqlite3.connect(tmp_path / "radius.sqlite3")),
        identity={"fit": "test"},
        grid=[0.01, 0.5],
        checkpoints=["fit"],
        replicates=2,
        groups=1,
        children=4,
        seed=2,
        draw=lambda checkpoint, noise, *launch_context: [group(noise)],
    )
    assert selection["winners"] == {"fit": 0.01}
    small, large = selection["cells"]
    assert (small["ties"], small["wins"], small["copies"]) == (2, 6, 2)
    assert large["wins"] == 4
    plan = capture.make_plan(
        dict(
            contract=dict(target=2, score={}),
            reward_bounds=(0, 2),
            invalid_reward=-1,
            profile={},
        ),
        [parent],
        [parent["key"]],
    )
    confirmed = capture.summarize_iteration(plan, [group(selection["winners"]["fit"])])
    decision = capture.decide(plan, [confirmed] * 4096, attempt=1, looks=1)
    assert decision["routes"]["matched_random_edit"]["passed"]
    assert decision["guards"]["valid"]["passed"]
    assert not decision["guards"]["copy"]["passed"]
    assert not decision["passed"]
