import pytest
import json
import sqlite3

from agenticdd.core import flow, runtime
from agenticdd.core.artifacts import resolve
from test_core_host import brief


@pytest.mark.parametrize("driver", ["marvin", "deterministic"])
def test_new_campaign_prices_an_ordered_sweep_and_old_sessions_keep_their_recipe(
    tmp_path, driver
):
    c = dict(brief(7), discovery_protocol=5)
    runtime.create(tmp_path, c, development=True, mode="qualification", driver=driver)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["phase"] = "screen"
        state["results"]["fit"] = {
            "checkpoint": "weights",
            "selection_candidates": [{"checkpoint": "weights"}],
        }
        runtime._save(db, state)
    preview = runtime.preview(tmp_path, "screen", {}, 0)
    cfg = preview["settings"]
    assert cfg["radius_grid"] == [0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65]
    assert "radius" not in cfg
    assert (
        preview["radius_sweep"]["planned_child_slots"]
        == 8 * 4 * cfg["children"] * cfg["groups"]
    )
    for bad in ([0.3, 0.1], [0.2, 0.2], [0, 0.1], [0.1], [True, 0.2]):
        with pytest.raises(ValueError, match="radius_grid"):
            runtime.preview(tmp_path, "screen", {"radius_grid": bad}, 0)
    with pytest.raises(ValueError, match="radius_replicates"):
        runtime.preview(tmp_path, "screen", {"radius_replicates": 1}, 0)
    assert runtime.inspect(tmp_path)["draws"] == 0
    state.pop("radius_selection")
    legacy = flow.defaults("screen", state, resolve(c))
    assert legacy["radius"] == 0.65 and "radius_grid" not in legacy


def test_sweep_counts_every_slot_orders_radii_and_resumes_complete_launches(tmp_path):
    from agenticdd.sampling import radius

    calls = []

    def fake_draw(checkpoint, noise, seed, rep, launch_id):
        calls.append((checkpoint, noise, seed, rep))
        if len(calls) == 4:
            raise TimeoutError
        parent = {"key": "parent", "score": 10}

        def child(key, points, valid=True, sealed=False):
            return dict(key=key, score=points, valid=valid, sealed=sealed)

        rows = (
            [child("parent", 10), child("parent", 10), child("a", 9)]
            if noise == 0.01
            else [
                child("new", 10),
                child("invalid", 100, valid=False),
                child("held", 100, sealed=True),
            ]
        )
        return [dict(parent=parent, learned=rows)]

    db = sqlite3.connect(tmp_path / "store.sqlite3")
    args = dict(
        store=radius.Store(db),
        identity={"fit": "a"},
        grid=[0.01, 0.2],
        checkpoints=["a", "b"],
        replicates=2,
        groups=1,
        children=3,
        seed=82,
        draw=fake_draw,
    )
    partial = radius.sweep(**args)
    assert not partial["complete"] and "winners" not in partial
    completed = radius.sweep(**args)
    assert completed["winners"] == {"a": 0.01, "b": 0.01}
    assert completed["distinct_winners"] == {"a": 0.2, "b": 0.2}
    assert [r["radius"] for r in completed["cells"]] == [0.01, 0.01, 0.2, 0.2]
    small, _, large, _ = completed["cells"]
    assert (small["slots"], small["ties"], small["copies"], small["distinct_ties"]) == (
        6,
        4,
        4,
        0,
    )
    assert (large["slots"], large["valid_public"], large["distinct_ties"]) == (6, 2, 2)
    assert small["tie_or_beat_rate"] == pytest.approx(2 / 3)
    assert len(calls) == 9
    assert len({seed for cp, r, seed, rep in calls if rep == 0}) == 1
    assert len({seed for cp, r, seed, rep in calls if rep == 1}) == 1
    assert calls[0][2] != calls[1][2]
    assert radius.sweep(**args)["winners"] == completed["winners"]
    assert len(calls) == 9


@pytest.mark.parametrize(
    "mode,expected_draws", [("discovery", 1), ("qualification", 4)]
)
def test_target_in_first_calibration_draw_follows_host_stop_rule(
    tmp_path, mode, expected_draws
):
    from agenticdd.sampling import radius

    c = dict(brief(2), discovery_protocol=5, target=2)
    runtime.create(tmp_path, c, development=True, mode=mode)
    task = resolve(c)
    raw = task.encode({"matrix": [[1, 1], [1, -1]]})
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        observe = runtime._observer(db, state, task, "screen", "fixture", lambda: 10)

        def draw(key, noise, seed, replicate, launch_id):
            child = observe(
                raw,
                seed,
                stage="screen",
                recipe="radius_" + key,
                origin={"radius": noise, "replicate": replicate},
            )
            return [{"parent": {"key": "parent", "score": 1}, "learned": [child]}]

        args = dict(
            store=radius.Store(db),
            identity={"fit": "test"},
            grid=[0.01, 0.1],
            checkpoints=["a"],
            replicates=2,
            groups=1,
            children=1,
            seed=62,
            draw=draw,
        )
        if mode == "discovery":
            with pytest.raises(runtime.PublicTarget, match="screen"):
                radius.sweep(**args)
        else:
            result = radius.sweep(**args)
            assert result["winners"] == {"a": 0.01}
        assert (
            db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
            == expected_draws
        )
        cert = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        assert cert["stage"] == "screen" and cert["origin"]["radius"] == 0.01
        assert cert["score"] == cert["independent"]["score"] == 2


def test_observations_and_their_completed_cursor_commit_together(tmp_path):
    from agenticdd.sampling import radius

    path = tmp_path / "campaign.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE draw_and_charge(i, units)")
    store = radius.Store(db)

    def draw(checkpoint, noise, seed, replicate, launch_id):
        db.execute("INSERT INTO draw_and_charge VALUES(?, ?)", (replicate, 1))
        if noise == 0.2:
            raise TimeoutError
        return [
            dict(
                parent=dict(key="p", score=3),
                learned=[dict(valid=True, key="p", score=3)],
            )
        ]

    cfg = dict(
        store=store,
        identity={"launch": "fixture"},
        grid=[0.1, 0.2],
        checkpoints=["a"],
        replicates=2,
        groups=1,
        children=1,
        seed=2,
    )
    partial = radius.sweep(draw=draw, **cfg)
    assert not partial["complete"]
    db.rollback()
    db.close()
    with sqlite3.connect(path) as restored:
        assert (
            restored.execute("SELECT COUNT(*) FROM draw_and_charge").fetchone()[0] == 2
        )
        cfg["store"] = radius.Store(restored)

        def finish(checkpoint, noise, seed, replicate, launch_id):
            assert noise == 0.2
            return [
                dict(
                    parent=dict(key="p", score=3),
                    learned=[dict(valid=True, key="p", score=3)],
                )
            ]

        assert radius.sweep(draw=finish, **cfg)["complete"]


def test_hard_restart_does_not_expose_calibration_children_to_frozen_known_class_set(
    tmp_path,
):
    from agenticdd.sampling import radius, sampling

    state = dict(
        root=str(tmp_path),
        codec="native",
        results={"acquire": {"training": []}},
        eligible_rows=[dict(key="original", valid=True)],
    )
    fit = dict(revision=7, corpus="fixed")
    file = tmp_path / "ledger.sqlite3"
    with sqlite3.connect(file) as db:
        before = sampling._radius_population(radius.Store(db), state, fit, "weights")
    state["eligible_rows"].append(dict(key="discovered_in_sweep", valid=True))
    with sqlite3.connect(file) as db:
        restored = sampling._radius_population(radius.Store(db), state, fit, "weights")
        after_refit = sampling._radius_population(
            radius.Store(db), state, {**fit, "revision": 8}, "new-weights"
        )
    assert before == restored and before[1] == ["original"]
    assert after_refit[1] == ["discovered_in_sweep", "original"]


@pytest.mark.parametrize(
    "invocation,interrupt_after,commit_seconds",
    [(None, 128, None), ("marvin-call", 66, 0), ("before-cursor", 130, 0), ("marvin-call", 66, None), ("before-cursor", 130, None)],
)
def test_real_advance_charges_and_reuses_every_durable_child(
    tmp_path, monkeypatch, invocation, interrupt_after, commit_seconds
):
    """Crash after a real meter commit, including the instant before cursor settlement.

    The ledger is committed by time. With an interval of zero every child is durable at once; with the
    default interval a crash loses the children since the last commit, and they are drawn again.
    Either way the slots, the ledger and the charges agree, and every durable child is reused.
    """
    from agenticdd.sampling import radius, sampling

    if commit_seconds is not None:
        monkeypatch.setattr(runtime, "COMMIT_SECONDS", commit_seconds)

    class PowerLoss(BaseException):
        pass

    c = dict(brief(2), discovery_protocol=5)
    runtime.create(tmp_path, c, development=True, mode="discovery")
    task = resolve(c)
    obj = {"matrix": [[1, 1], [1, -1]]}
    fixed = task.encode(obj)
    parent = {**task.verify(obj), "object": obj}
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["phase"] = "screen"
        state["results"]["fit"] = {
            "checkpoint": "weights",
            "selection_candidates": [{"checkpoint": "weights"}],
        }
        runtime._save(db, state)

    generated = []

    class FixedProposal:
        def sample_many(self, task, blob, parent, radius, seeds, *args, **kwargs):
            generated.extend(seeds)
            return [fixed for _ in seeds]

    verified = 0
    armed = True

    def numerical_worker(action, state, task, cfg, observe, remaining, *, radius_store):
        def draw(key, noise, seed, rep, launch_id):
            def record(raw, repair_seed, *, origin, **kwargs):
                nonlocal verified
                child = observe(
                    raw,
                    repair_seed,
                    origin={**origin, "radius_launch": launch_id},
                    **kwargs,
                )
                verified += 1
                if armed and verified == interrupt_after:
                    raise PowerLoss
                return child

            return sampling._one(
                state,
                task,
                FixedProposal(),
                {},
                dict(sampler="categorical", steps=16, constraints={}),
                dict(groups=2, children=65, radius=noise),
                [parent],
                record,
                remaining,
                seed,
                rep,
                stage="screen",
                arms=(),
                saved_groups=radius_store.recorded_draws(launch_id, 2, 65),
            )

        result = radius.sweep(
            store=radius_store,
            identity=["same-fit"],
            grid=[0.1, 0.2],
            checkpoints=["a"],
            replicates=2,
            groups=2,
            children=65,
            seed=2,
            draw=draw,
        )
        return dict(complete=False, reason="fixture_finished", radius_sweep=result)

    monkeypatch.setattr(flow, "execute", numerical_worker)
    with pytest.raises(PowerLoss):
        runtime.advance(tmp_path, "screen", {}, 0, invocation_id=invocation)
    with runtime._connect(tmp_path) as db:
        durable = db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
        assert db.execute("SELECT COUNT(*) FROM radius_slots").fetchone()[0] == durable
        assert 1 <= durable <= interrupt_after
        if commit_seconds == 0:
            assert durable == interrupt_after
        paid = db.execute("SELECT SUM(wall) FROM charges").fetchone()[0]
        assert paid > 0
        assert db.execute("SELECT COUNT(*) FROM radius_evidence").fetchone()[0] == 0
    assert runtime.recover(tmp_path, 0)["phase"] == "interrupted"
    # Recovery preserves the hard stop. Restore only the phase in this test
    # to exercise a separately authorized retry against the untouched paid ledger.
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state.update(phase="screen", stop_reason=None)
        runtime._save(db, state)
    armed = False
    generated.clear()
    result = runtime.advance(
        tmp_path, "screen", {}, state["revision"], invocation_id=invocation
    )
    assert result["results"]["screen"]["radius_sweep"]["winners"] == {"a": 0.1}
    assert len(generated) == 520 - durable
    assert verified == interrupt_after + 520 - durable
    with runtime._connect(tmp_path, write=True) as db:
        assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0] == 520
        assert db.execute("SELECT SUM(wall) FROM charges").fetchone()[0] >= paid
        launch_id, oid = db.execute(
            "SELECT launch,occurrence FROM radius_slots LIMIT 1"
        ).fetchone()
        db.execute(
            "UPDATE occurrences SET row_json=json_set(row_json,'$.score',700) WHERE id=?",
            (oid,),
        )
        with pytest.raises(ValueError, match="checksum"):
            radius.Store(db).recorded_draws(launch_id, 2, 65)
