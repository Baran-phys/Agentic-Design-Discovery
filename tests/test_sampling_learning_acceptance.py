"""Independent checks for protocol 5 learning-path admission and budget accounting."""

import json
import os
from math import isqrt
from pathlib import Path

import pytest


def independent_two_disk_check(spec, obj):
    """Exact wall and inter-center clearance on the two-disk fixture's integer grid."""
    assert spec["count"] == spec["dimension"] == 2
    assert spec["equivalence"] == "relabeling"
    centers = obj["centers_ticks"]
    grid = 10**9
    if len(centers) != 2 or any(
        len(p) != 2 or any(type(x) is not int or not 0 <= x <= grid for x in p)
        for p in centers
    ):
        return {"valid": False}
    (x, y), (u, v) = centers
    wall = min(x, y, u, v, grid - x, grid - y, grid - u, grid - v)
    radius = min(wall, isqrt((x - u) ** 2 + (y - v) ** 2) // 2)
    key = ";".join(f"{a},{b}" for a, b in sorted(centers))
    return {"valid": True, "key": key, "score": radius}


def pilot_fixture(path, *, wall, sample_seconds):
    from agenticdd.core.profile import floor_profile
    from agenticdd.core import source
    from test_core_source import st, Tokens

    state, task = st(path), Tokens()
    state["profile"] = floor_profile(5)
    state["contract"].update(
        discovery_protocol=5, budget=dict(cpu_count=8, gpu_count=1, wall_seconds=wall)
    )
    pilot = dict(
        calibration_id=source.calibration_id(state, task),
        median_verify_seconds=0.001,
        median_fit_update_seconds=0.001,
        median_sample_seconds=sample_seconds,
        batch_size=64,
        distinct_fraction=1.0,
        elapsed_seconds=4.0,
    )
    return source.feasibility_quote(state, task, pilot)


def test_pilot_separates_measured_fit_feasibility_from_conditional_live_projection(
    tmp_path,
):
    quote = pilot_fixture(tmp_path, wall=4800, sample_seconds=1.0)
    # An expensive unconditional sampler cannot veto a yet-unmeasured partial-noise kernel.
    assert quote["status"] == "pre_capture_estimated_affordable"
    assert quote["fit_seconds"] == 480
    assert quote["resource_basis"] == "8 allocated CPU(s), 1 allocated GPU(s)"
    assert quote["formal_capture_draws_by_arm"] == {
        "learned": 512,
        "zero": 512,
        "random_edit": 512,
    }
    assert (
        quote["live_proposals"] == 128_000
        and quote["frozen_control_proposals"] == 128_000
    )
    assert quote["unconditional_rate_live_projection_seconds"] >= 256_000
    assert quote["full_qualification_seconds"] is None
    assert quote["nominal_formal_capture_seconds"] >= 512 * (1.0 + 3 * 0.001)


def test_pilot_reports_hard_fit_share_shortfall_even_when_updates_are_cheap(tmp_path):
    quote = pilot_fixture(tmp_path, wall=1500, sample_seconds=0.001)
    assert quote["status"] == "estimated_insufficient"
    assert quote["fit_seconds"] == 300
    assert quote["limiting_pre_capture_stages"] == ["fit"]
    assert quote["suggested_wall_seconds"] >= 2000


@pytest.mark.parametrize("driver", ["deterministic", "marvin"])
@pytest.mark.parametrize("radius_law", ["archived", "default_grid", "positive_gain_fixture"])
def test_public_cli_transports_restored_fit_set_through_capture_to_real_nft(
    tmp_path, capsys, monkeypatch, driver, radius_law
):
    """Both drivers continue through certified hits and train on genuinely new children."""
    import subprocess

    from agenticdd.contract import encoded
    from agenticdd.core import artifacts, field, ledger, runtime
    from agenticdd.__main__ import main

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    # Register a development checker in the supervised CLI worker and in replay.
    metadata = tmp_path / "packing_fixture-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: packing-fixture\nVersion: 1.0\n"
    )
    (metadata / "entry_points.txt").write_text(
        "[agenticdd.discovery_checkers]\n"
        "unit-cube-packing = test_sampling_learning_acceptance:independent_two_disk_check\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    worker_paths = [str(tmp_path), str(Path(__file__).resolve().parent)]
    if os.environ.get("PYTHONPATH"):
        worker_paths.append(os.environ["PYTHONPATH"])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(worker_paths))
    root = tmp_path / "campaign"
    brief = dict(
        discovery_protocol=5,
        design_type=dict(
            name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling"
        ),
        constraints={"min_radius_ticks": 0},
        verifier={"name": "unit-cube-grid-radius-v1"},
        score=dict(direction="maximize", bounds=[-1, 500000000], invalid=-1),
        target=1,
        budget=dict(cpu_count=1, gpu_count=0, wall_seconds=4800),
    )
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief))

    def cli(*args):
        main(list(map(str, args)))
        return json.loads(capsys.readouterr().out)

    info = cli(
        "create",
        root,
        "--contract",
        path,
        "--development",
        *(["--no-llm"] if driver == "deterministic" else ["--model", "external-qa"]),
        "--qualification",
    )
    assert info["driver"] == driver

    def advance(action, cfg):
        if driver == "deterministic":
            return cli(
                "discovery", "step", root, action, "--revision", info["revision"],
                "--settings", json.dumps(cfg),
            )
        request = cli("discovery", "request", root)
        reply = tmp_path / "reply.json"
        call = {
            "id": f"{action}-{info['revision']}",
            "name": "advance_discovery",
            "arguments": dict(action=action, settings=cfg, expected_revision=info["revision"]),
        }
        reply.write_text(json.dumps({
            "request_id": request["request_id"],
            "response": {"content": "", "tool_calls": [call]},
        }))
        cli("discovery", "respond", root, reply)
        return cli("discovery", "inspect", root)

    key = tmp_path / "operator"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True
    )
    trusted = tmp_path / "trusted"
    trusted.write_text("operator " + key.with_suffix(".pub").read_text())
    monkeypatch.setenv("AGENTICDD_OPERATOR_ALLOWED_SIGNERS", str(trusted))
    # Signed, campaign-scoped reductions keep this CPU integration test separate
    # from qualification on research problems. All three inference routes,
    # guards and the complete formal resolution check retain production rules.
    bounds = {
        "fit_active_min_seconds": 1,
        "fit_active_share_min": 0.00001,
        "width": 64,
        "depth": 1,
        "batch_min": 4,
        "fit_updates": 4,
        "fit_passes": 1,
        "validation_block_min": 2,
        "validation_patience_min": 1,
        "validation_relative_tolerance_max": 0.99,
        "steps": 1,
        "groups": 1,
        "children": 2,
        "live_iterations": 1,
        "pilot_evaluations_min": 32,
        "chance_valid_min": 32,
        "run_evaluations_min": 8,
        "run_evaluations_per_site": 1,
        "training_min": 24,
        "training_per_site": 1,
        "holdout_min": 8,
        "chance_quantile": 0.25,
    }
    for floor, bound in bounds.items():
        waiver = dict(
            campaign=info["campaign"],
            profile_digest=info["profile_digest"],
            floor=floor,
            bound=bound,
            scope="campaign",
            reason="small CPU learning fixture",
        )
        packet = tmp_path / f"{floor}.json"
        packet.write_bytes(encoded(waiver))
        subprocess.run(
            [
                "ssh-keygen",
                "-Y",
                "sign",
                "-q",
                "-n",
                "agenticdd-operator-waiver-v5",
                "-f",
                str(key),
                str(packet),
            ],
            check=True,
        )
        info = cli(
            "discovery",
            "waive",
            root,
            "--payload",
            packet,
            "--signature",
            str(packet) + ".sig",
            "--revision",
            info["revision"],
        )

    info = advance("pilot", {})
    assert info["phase"] == "acquire", info["results"]["pilot"]
    # Bound this test's soft acquisition goal. All acquisition, split, quality and
    # concentration floor checks still run against the measured chance sample.
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if radius_law == "archived":
            # Original v5 sessions had a fixed launch radius and no policy marker.
            state.pop("radius_selection")
        state["results"]["pilot"]["proposed_training_size"] = 24
        runtime._save(db, state)
    info = advance("acquire", {})
    assert info["phase"] == "learnability", info["results"]["acquire"]

    # Restore a regression fixture at the post-acquisition boundary. All
    # initial and validation scores and canonical keys come from the actual
    # two-disk verifier. Every training packing touches the wall, so its score
    # is exactly zero and a new positive-radius child can improve on it.
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = artifacts.resolve(brief)
        rows = []
        for i in range(56):
            obj = {
                "centers_ticks": [[0, 100000000 + 9000000 * i], [750000000, 700000000]]
            }
            verified = task.verify(obj)
            assert verified["valid"] and verified["score"] == 0
            row = {
                **verified,
                "stage": "acquire",
                "root": i // 4,
                "recipe": "restored_cpu_fixture",
                "origin": {"fixture": True},
                "raw_valid": True,
                "sealed": i >= 48,
            }
            ledger.append(db, row)
            rows.append(row)
        state["results"]["acquire"] = {"training": rows[:48], "holdout": rows[48:]}
        state["results"]["learnability"] = {
            "complete": True,
            "provenance": "restored CPU fixture",
        }
        state["phase"] = "fit"
        runtime._save(db, state)

    info = advance(
        "fit",
        dict(
            width=64,
            depth=1,
            heads=1,
            batch_size=4,
            lr=0.0001,
            updates=12,
            patience=1,
            relative_tolerance=0.99,
            block_updates=12,
        ),
    )
    assert info["phase"] == "screen"
    settings = dict(steps=1, groups=1, children=2, resolution_draws=4096)
    if radius_law == "positive_gain_fixture":
        # All parents touch the wall. A quarter-radius move produces a gain
        # large enough for a bounded formal panel to resolve on this fixture.
        settings["radius_grid"] = [.25, .50, .65]
    info = advance("screen", settings)
    screen = info["results"]["screen"]
    assert info["phase"] == "capture", screen
    chosen_radius = screen["launch_settings"]["radius"]
    with runtime._connect(root) as db:
        screen_draws = [
            json.loads(packet)
            for (packet,) in db.execute(
                "SELECT row_json FROM occurrences WHERE stage='screen' ORDER BY id"
            )
        ]
    calibration = [r for r in screen_draws if "/radius_" in r["recipe"]]
    if radius_law == "archived":
        assert chosen_radius == .65 and not calibration
    else:
        sweep = screen["radius_sweep"]
        assert sweep["winners"][screen["selected_checkpoint"]] == chosen_radius
        assert calibration and screen_draws[:len(calibration)] == calibration
        assert len(calibration) == sum(cell["slots"] for cell in sweep["cells"])
    assert all(
        r["origin"]["radius"] == chosen_radius
        for r in screen_draws
        if r["recipe"].endswith(("/doubled", "/resolution", "/learned", "/zero"))
    )
    cfg = {"draws": 1024}
    if screen["inactive"]:
        cfg["exception_reason"] = (
            "Registered CPU fixture tests parent gain with a weak field"
        )
    quote = cli(
        "discovery",
        "preview",
        root,
        "capture",
        "--revision",
        info["revision"],
        "--settings",
        json.dumps(cfg),
    )["precision_quote"]
    assert quote["replicates"] == 512
    info = advance("capture", cfg)
    if radius_law == "default_grid":
        # Every valid move ties/beats this zero-scoring parent. The smallest
        # radius wins, but its positive gain is too small to certify here.
        assert chosen_radius == .01
        decision = info["results"]["capture"]["decision"]
        assert 0 < decision["routes"]["sibling_gain"]["estimate"]
        assert decision["routes"]["sibling_gain"]["lower"] <= 0
        assert not decision["deciding_routes"] and info["phase"] == "refit"
        assert info["live_iterations"] == 0
        return
    assert info["phase"] == "group_probe", info["results"]["capture"]
    assert "sibling_gain" in info["results"]["capture"]["decision"]["deciding_routes"]
    info = advance("group_probe", {})
    assert info["phase"] == "live"
    info = (
        cli("discovery", "run", root)
        if driver == "deterministic"
        else advance("live", dict(iterations=1))
    )
    assert info["phase"] == "qualified" and info["live_iterations"] == 1
    live = info["results"]["live"]
    assert (
        live["updates"] == 1
        and live["start_checkpoint"] == screen["selected_checkpoint"]
    )
    assert live["checkpoint"] != live["start_checkpoint"]
    assert field.load(root, live["checkpoint"])
    with runtime._connect(root) as db:
        receipts = [
            json.loads(packet)
            for (packet,) in db.execute("SELECT packet FROM certificates ORDER BY id")
        ]
        public_target_keys = {
            key for (key,) in db.execute(
                "SELECT key FROM classes WHERE sealed=0 AND score>=?", (brief["target"],)
            )
        }
        assert {r["key"] for r in receipts} == public_target_keys
        for stage in ("pilot", "acquire", "screen", "capture", "live"):
            index, first = next(
                (i, r) for i, r in enumerate(receipts) if r["stage"] == stage
            )
            later = db.execute(
                "SELECT COUNT(*) FROM occurrences WHERE stage=? AND id>? AND sealed=0",
                (stage, first["occurrence"]),
            ).fetchone()[0]
            assert later > 0, stage
            assert cli("discovery", "verify", root, index)["verified"]
