"""Verify paid-prefix recovery across checkpoint, radius and launch boundaries."""

import json

import pytest

from agenticdd.core import runtime
from agenticdd.core.artifacts import resolve
from agenticdd.sampling import radius, sampling
from test_core_host import brief


def test_committed_slots_are_reused_only_by_their_original_launch(tmp_path):
    contract = {**brief(2), "discovery_protocol": 5}
    runtime.create(tmp_path, contract, development=True, mode="qualification")
    task = resolve(contract)
    public = task.encode({"matrix": [[1, 1], [1, -1]]})
    heldout = task.encode({"matrix": [[1, 1], [1, 1]]})
    starting = task.encode({"matrix": [[1, -1], [1, -1]]})

    class Policy:
        def sample_many(self, task, blob, parent, noise, seeds, *args, **kwargs):
            return [public if s % 3 else heldout for s in seeds]

    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        store = radius.Store(db)
        verify = runtime._observer(db, state, task, "screen", "fixture", lambda: 60)
        parent = verify(starting, 1, stage="preparation")
        verify(heldout, 2, stage="preparation", sealed=True)
        grouped_calls = []
        seen_ids = set()
        allowance = 2

        def launch(checkpoint, noise, seed, replicate, launch_id):
            nonlocal allowance
            seen_ids.add((checkpoint, noise, replicate, launch_id))
            saved = store.recorded_draws(launch_id, 2, 3)

            def observe(raw, repair_seed, *, origin, **kwargs):
                nonlocal allowance
                if allowance == 0:
                    raise TimeoutError
                allowance -= 1
                row = verify(
                    raw,
                    repair_seed,
                    origin={**origin, "radius_launch": launch_id},
                    **kwargs,
                )
                grouped_calls.append((launch_id, origin["group"], origin["sibling"]))
                db.commit()
                return row

            return sampling._one(
                state,
                task,
                Policy(),
                checkpoint,
                dict(sampler="midpoint", steps=16, constraints={}),
                dict(groups=2, children=3, radius=noise),
                [parent],
                observe,
                lambda: 60,
                seed,
                replicate,
                stage="screen",
                arms=(),
                learned_arm="radius_" + checkpoint,
                saved_groups=saved,
            )

        config = dict(
            store=store,
            identity={"fit": "A"},
            grid=[0.1, 0.65],
            checkpoints=["a", "b"],
            replicates=2,
            groups=2,
            children=3,
            seed=121,
            draw=launch,
        )
        assert not radius.sweep(**config)["complete"]
        assert len(grouped_calls) == 2
        prefix = grouped_calls.copy()
        db.execute("SAVEPOINT corrupt_partial")
        db.execute(
            "UPDATE occurrences SET row_json=json_set(row_json,'$.score',999,'$.sealed',0) "
            "WHERE id=(SELECT MIN(occurrence) FROM radius_slots)"
        )
        with pytest.raises(ValueError, match="checksum"):
            radius.sweep(**config)
        assert grouped_calls == prefix
        db.execute("ROLLBACK TO corrupt_partial")
        db.execute("RELEASE corrupt_partial")
        allowance = 100
        completed = radius.sweep(**config)
        assert completed["complete"]
        assert len(seen_ids) == len({row[-1] for row in seen_ids}) == 8
        assert len(grouped_calls) == len(set(grouped_calls)) == 48
        assert grouped_calls[:2] == prefix
        observations = [
            json.loads(body)
            for (body,) in db.execute(
                "SELECT row_json FROM occurrences WHERE stage='screen'"
            )
        ]
        assert len(observations) == 48
        assert (
            db.execute(
                "SELECT COUNT(*) FROM occurrences WHERE stage='screen' AND admitted"
            ).fetchone()[0]
            == 1
        )
        assert 0 < sum(r["sealed"] for r in observations) < 48
        assert sum(c["valid_public"] for c in completed["cells"]) == sum(
            not r["sealed"] for r in observations
        )
        assert radius.sweep(**config) == completed and len(grouped_calls) == 48
