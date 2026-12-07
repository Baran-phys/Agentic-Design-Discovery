"""No implicit move may enter the sampler certified for protocol 6."""

import json

import pytest

from agenticdd.contract import digest
from agenticdd.core import field, flow, moves, runtime
from agenticdd.sampling.sampling import launcher
from agenticdd.marvin import numeric
from scripts.fixtures.protocol6_live_demo import prepare_admitted
from test_marvin_tools import campaign


def test_new_campaign_reads_no_move_floor_and_receipts_bind_it(tmp_path):
    root = campaign(tmp_path)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        defaults = flow.defaults("screen", state, task)
        assert defaults.get("local_move") == "none"
        state["phase"] = "recipe"
        sampler = {
            k: defaults[k] for k in ("sampler", "steps", "constraints", "local_move")
        }
        state["results"]["screen"] = dict(
            complete=True,
            sampler=sampler,
            probe_radius=0.1,
            plausible=True,
            resolution_pass=True,
        )
        state["history"].append(
            dict(action="screen", settings=defaults, result=state["results"]["screen"])
        )
        runtime._save(db, state)
    for action in ("recipe", "screen"):
        with pytest.raises(ValueError, match="local_move"):
            runtime.preview(root, action, {"local_move": "greedy"}, 0)
    quote = runtime.preview(root, "recipe", {}, 0)
    assert quote["settings"]["local_move"] == "none"
    runtime.advance(root, "recipe", {}, 0)
    committed = runtime.inspect(root)
    assert committed["launch_recipe"] == {**sampler, "radius": 0.1}
    assert committed["phase"] == "capture"
    floor = committed["floors"]["sampling.local_move_default"]
    assert floor["selected"] == floor["observed"] == "none"


def test_rejects_an_unsupported_local_move_in_the_signed_default(tmp_path):
    root = campaign(tmp_path)
    with runtime._connect(root) as db:
        state = runtime._read(db)
    state["floors"]["sampling"]["local_move_default"] = "greedy"
    with pytest.raises(ValueError, match="local_move"):
        numeric.project(state["floors"])


@pytest.mark.parametrize(
    "stage", ["capture", "group_probe", "trial", "live", "move_trial"]
)
def test_worker_rejects_a_forged_matching_local_move_before_any_draw(tmp_path, stage):
    root = campaign(tmp_path)
    key, _ = prepare_admitted(root)
    with runtime._connect(root) as db:
        state = runtime._read(db)
    task = runtime._task(state)
    state["phase"] = "live"
    state["results"]["fit"]["complete"] = True
    screen = state["results"]["screen"]
    launch = launcher(
        state, screen["sampler"].copy(), {**state["profile"], "radius": 0.1}, key
    )
    screen["sampler"]["local_move"] = "greedy"
    state["launch_recipe"]["local_move"] = state["frozen_recipe"]["local_move"] = (
        "greedy"
    )
    state["results"]["capture"]["launch_digest"] = digest(
        {**launch, "sampler": screen["sampler"]}
    )
    cfg = (
        dict(hypothesis="Flip one entry.", program={"edits": []}, pairs=1)
        if stage == "move_trial"
        else flow.defaults(stage, state, task)
    )
    worker = moves if stage == "move_trial" else flow
    with pytest.raises(ValueError, match="local_move"):
        worker.execute(
            stage,
            state,
            task,
            cfg,
            lambda *a, **k: pytest.fail("unvalidated draw"),
            lambda: 60,
        )


def test_move_trial_is_separate_from_the_next_normal_launch(tmp_path):
    root = campaign(tmp_path)
    checkpoint, recipe = prepare_admitted(root)
    runtime.advance(
        root,
        "move_trial",
        dict(
            program={"edits": [{"path": ["matrix", 0, 0], "value": -1}]},
            hypothesis="Changing the first entry can change the determinant.",
            pairs=2,
        ),
        0,
    )
    runtime.advance(root, "group_probe", {}, 1)
    with runtime._connect(root) as db:
        state = runtime._read(db)

        def fetch(stage):
            return [
                json.loads(raw)
                for (raw,) in db.execute(
                    "SELECT row_json FROM occurrences WHERE stage=?", (stage,)
                )
            ]

        proposals = [r for r in fetch("move_trial") if r["origin"]["arm"] == "proposal"]
        probe = fetch("group_probe")
    assert len(proposals) == 2 and all(r["origin"]["move_work"] for r in proposals)
    assert state["launch_recipe"] == state["frozen_recipe"] == recipe
    assert recipe.get("local_move") == "none"
    assert len(probe) == 128
    assert all(
        r["origin"]["local_move"] == "none" and "move_work" not in r["origin"]
        for r in probe
    )
    task = runtime._task(state)
    first_group = [row for row in probe if row["origin"]["group"] == 0]
    parent_key = first_group[0]["origin"]["parent_key"]
    parent = next(
        r["object"]
        for r in state["results"]["acquire"]["training"]
        if r["key"] == parent_key
    )
    raw = field.Policy("cpu").sample_many(
        task,
        field.load(root, checkpoint),
        parent,
        recipe["radius"],
        [r["origin"]["seed"] for r in first_group],
        recipe["sampler"],
        recipe["steps"],
        recipe["constraints"],
    )
    assert raw == [r["raw"] for r in first_group]
    for row in probe:
        assert row["raw_object"] == runtime._raw_object(task, row["raw"])
        assert row["submitted"] == task.repair(
            row["raw"], runtime.artifacts.repair_settings(task), row["repair_seed"]
        )


def test_existing_campaign_keeps_its_admitted_hash_through_a_waiver(
    tmp_path, monkeypatch
):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        for key in ("profile", "registered_profile"):
            state[key].pop("local_move_default", None)
        state["profile_digest"] = digest(state["profile"])
        runtime._save(db, state)
    _, recipe = prepare_admitted(root)
    with runtime._connect(root) as db:
        old = runtime._read(db)
    stored = old["results"]["capture"]["launch_digest"]
    assert "local_move" not in recipe
    request = handlers(root)["request_waiver"](
        floor="training_min", proposed_value=9500, reason="Verifier cost."
    )
    # Signatures have separate integration coverage. Exercise the real waiver and worker here.
    monkeypatch.setattr(runtime, "verify_signature", lambda *a, **k: None)
    runtime.waive(root, request["payload"], "test signature", 1)
    runtime.advance(root, "group_probe", {}, 2)
    with runtime._connect(root) as db:
        state = runtime._read(db)
    assert "local_move_default" not in state["profile"]
    assert state["results"]["capture"]["launch_digest"] == stored
    assert state["results"]["group_probe"]["complete"]
