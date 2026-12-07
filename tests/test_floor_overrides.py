"""Development campaigns may replace registered floors by a named or a user-supplied set."""
import json

import pytest

from agenticdd.__main__ import main
from agenticdd.core import runtime
from agenticdd.marvin import floor_profiles
from test_marvin_cube21_release import cube21


def stored(root):
    with runtime._connect(root) as db:
        return runtime._read(db)


def create(root, **options):
    runtime.create(root, cube21(), development=True, mode="qualification",
                   driver="deterministic", seed=1, device="cpu", **options)
    return stored(root)


def test_without_overrides_the_registered_floors_apply(tmp_path):
    state = create(tmp_path / "c")
    assert state["profile"]["training_min"] == 10000 and state["profile"]["live_iterations"] == 10000


def test_the_tutorial_floors_replace_the_named_values_only(tmp_path):
    state = create(tmp_path / "c", floors="tutorial")
    p = state["profile"]
    assert p["training_min"] == 512 and p["live_iterations"] == 100
    assert p["elite_fraction"] == 0.25 and p["alpha"] == 0.05  # not in the tutorial file: unchanged
    assert state["mode"] == "qualification"


def test_every_tutorial_histogram_has_at_least_512_samples():
    registered = floor_profiles.registered()
    f = floor_profiles.overlay(registered, floor_profiles.named("tutorial"))
    assert f["pilot"]["chance_valid_min"] >= 512
    assert f["data_nevergrad"]["training_min"] >= 512
    assert f["data_nevergrad"]["elite_reference_min"] >= 512
    assert f["capture"]["panel_draws"] >= 512
    assert f["sampling"]["step_check"]["draws_min"] >= 512
    assert f["flowttd"]["groups"] * f["flowttd"]["children"] * f["flowttd"]["block_default"] >= 512
    assert f["status"].startswith("Development floors")


def test_a_misspelt_floor_is_refused():
    registered = floor_profiles.registered()
    with pytest.raises(ValueError, match="fit_pases"):
        floor_profiles.overlay(registered, {"fit": {"fit_pases": 3}})
    with pytest.raises(ValueError, match="fitt"):
        floor_profiles.overlay(registered, {"fitt": {"fit_passes": 3}})


def test_notes_in_an_override_file_do_not_enter_the_floors():
    registered = floor_profiles.registered()
    f = floor_profiles.overlay(registered, {"_about": "x", "fit": {"_notes": {"fit_passes": "why"}, "fit_passes": 7}})
    assert f["fit"]["fit_passes"] == 7 and "_notes" not in f["fit"] and "_about" not in f


def test_a_rehearsal_may_run_under_other_floors_and_still_continues_past_gates(tmp_path):
    runtime.create(tmp_path / "c", cube21(), development=True, mode="rehearsal",
                   driver="deterministic", floors="tutorial")
    state = stored(tmp_path / "c")
    assert state["mode"] == "rehearsal" and state["profile"]["training_min"] == 512
    assert "rehearsal" in state["floors"]["status"].lower()


def test_overrides_are_for_development_campaigns_only(tmp_path):
    with pytest.raises(ValueError, match="development"):
        runtime.create(tmp_path / "d", cube21(), admission={"signed": True}, mode="qualification",
                       driver="deterministic", floors="tutorial")


def test_command_line_takes_tutorial_and_a_floors_file(tmp_path, capsys):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(cube21()))
    main(["create", str(tmp_path / "a"), "--contract", str(contract), "--tutorial", "--development", "--no-llm"])
    assert json.loads(capsys.readouterr().out)["mode"] == "qualification"
    assert stored(tmp_path / "a")["profile"]["training_min"] == 512
    mine = tmp_path / "floors.json"
    mine.write_text(json.dumps({"fit": {"fit_passes": 123}}))
    main(["create", str(tmp_path / "b"), "--contract", str(contract), "--floors", str(mine), "--development", "--no-llm"])
    capsys.readouterr()
    assert stored(tmp_path / "b")["profile"]["fit_passes"] == 123
    main(["create", str(tmp_path / "c"), "--contract", str(contract), "--rehearsal", "--floors", "tutorial",
          "--development", "--no-llm"])
    assert json.loads(capsys.readouterr().out)["mode"] == "rehearsal"
    assert stored(tmp_path / "c")["profile"]["training_min"] == 512
