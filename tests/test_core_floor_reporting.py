"""Reporting and representation contracts without paid verification or optimization."""

from types import SimpleNamespace

import pytest

from agenticdd.core import artifacts, profile


def task(symmetry="ordered", sizes=(3, 3, 3)):
    return SimpleNamespace(
        name="fixture",
        version="fixture-v1",
        verifier="count",
        symmetry=symmetry,
        shape=(1, 3),
        categorical_sizes=sizes,
        categorical_tokens=lambda raw: raw[0],
        categorical_raw=lambda ids: [list(ids)],
    )


def test_declared_set_selects_equivariant_attention_on_the_checkpoint_path(monkeypatch):
    import torch
    from agenticdd.core import field, flow

    torch.set_num_threads(1)
    monkeypatch.setattr(artifacts.problems, "get_task", lambda _: task())
    c = dict(design_type={"name": "fixture", "kind": "set"}, verifier={"name": "count"})
    adapter = artifacts.resolve(c)
    s = dict(
        profile=profile.floor_profile(),
        contract=c,
        results={
            "acquire": {
                "training": [{"key": str(i)} for i in range(2000)],
                "holdout": [],
            }
        },
    )
    cfg = flow.defaults("fit", s, adapter)
    assert cfg["model"] == "set_attention"
    assert adapter.symmetry == "set"
    assert "adjacent-differences-v1" not in getattr(adapter, "codecs", {})
    arch = field.architecture(adapter, cfg)
    assert arch["symmetry"] == "set" and "sequence_heads" not in arch
    model = field.make_field(arch, "cpu", seed=451).eval()
    with torch.no_grad():
        # A nonzero head prevents a zero field from satisfying equivariance trivially.
        model.network.token_out.weight.copy_(
            torch.linspace(-1, 1, model.network.token_out.weight.numel()).reshape_as(
                model.network.token_out.weight
            )
        )
        x = torch.tensor([[0, 1, 2]])
        t = torch.tensor([0.3])
        y = model(t, x)
        perm = [2, 0, 1]
        assert torch.any(y[:, 0] != y[:, 1])
        torch.testing.assert_close(
            model(t, x[:, perm]), y[:, perm], atol=2e-5, rtol=2e-5
        )


@pytest.mark.parametrize(
    "spec,symmetry,sizes,message",
    [
        ({"kind": "sequence"}, "set", (2, 2, 2), "sequence.*set"),
        ({"kind": "set", "type": "sequence"}, "ordered", (2, 2, 2), "conflicting"),
        ({"type": "set"}, "ordered", (2, 3, 2), "equal.*alphabet"),
    ],
)
def test_incompatible_signed_geometry_is_rejected_at_admission(
    monkeypatch, spec, symmetry, sizes, message
):
    monkeypatch.setattr(artifacts.problems, "get_task", lambda _: task(symmetry, sizes))
    with pytest.raises(ValueError, match=message):
        artifacts.resolve(
            {"design_type": {"name": "fixture", **spec}, "verifier": {"name": "count"}}
        )


def test_every_versioned_floor_reports_units_and_applicability_even_before_work():
    s = dict(
        profile=profile.floor_profile(),
        history=[],
        results={},
        observed_floors={},
        waivers=[],
        finite=True,
        phase="enumerate",
        dimension=3,
        cardinality_upper_bound=30,
    )
    report = profile.floor_report(s)
    assert set(report) == set(s["profile"]) - {"version"}
    assert all(
        r["unit"]
        and {
            "bound",
            "registered_bound",
            "selected",
            "observed",
            "used",
            "waiver",
            "applicability",
        }
        <= r.keys()
        for r in report.values()
    )
    assert report["fit_updates"]["applicability"] == "not_applicable"
    assert report["fit_updates"]["selected"] is None
    assert report["enumerate_multiple"]["applicability"] == "applicable"


def test_interrupted_fit_and_panel_keep_selected_and_observed_counts_separate():
    s = dict(
        profile=profile.floor_profile(),
        waivers=[],
        finite=False,
        phase="budget_review",
        observed_floors={
            "fit_updates": 247,
            "panel_draws": {"reserved": 2048, "observed": 64},
        },
        history=[
            {
                "action": "fit",
                "settings": {"updates": 5000, "batch_size": 64},
                "result": {
                    "updates": 247,
                    "training_rows": 2000,
                    "examples_processed": 15808,
                },
            },
            {"action": "capture", "settings": {"draws": 2048}, "result": {"draws": 64}},
        ],
        results={},
    )
    report = profile.floor_report(s)
    assert (report["fit_updates"]["selected"], report["fit_updates"]["observed"]) == (
        5000,
        247,
    )
    assert report["fit_updates"]["unit"] == "optimizer updates"
    assert (report["panel_draws"]["selected"], report["panel_draws"]["observed"]) == (
        2048,
        64,
    )
    assert report["panel_draws"]["used"] == {"reserved": 2048, "observed": 64}
    assert report["live_iterations"]["applicability"] == "unreached"


def test_data_report_compares_the_allocated_share_with_actual_spend_and_elite_quality():
    s = dict(
        profile=profile.floor_profile(),
        observed_floors={},
        waivers=[],
        contract={"budget": {"wall_seconds": 100}},
        dimension=3,
        finite=False,
        phase="learnability",
        history=[
            dict(
                action="acquire",
                settings={"share": 0.2},
                wall_seconds=6.0,
                protected_wall_seconds=50,
            )
        ],
        results={
            "acquire": {
                "training_median": 12,
                "training": [{"key": str(i)} for i in range(4)],
                "distinct_eligible": 16,
                "holdout": [],
            },
            "pilot": {"chance_score_counts": {"11": 9, "13": 1}},
        },
    )
    floors = profile.floor_report(s)
    assert (
        floors["source_share_min"]["selected"],
        floors["source_share_min"]["observed"],
    ) == (0.2, 0.06)
    assert floors["elite_fraction"]["observed"] == 0.25
    assert floors["chance_quantile"]["observed"] == 0.9
    assert floors["post_share_min"]["observed"] == 0.5


def test_floor_reports_replay_numeric_profiles_saved_by_an_already_running_reader():
    import copy
    import json
    from agenticdd.core.floor_reporting import PROFILE

    # Early v4 readers saved the whole floors.json object. A reader still running
    # when a checkout acquired reporting metadata could therefore save this shape.
    saved = json.loads(PROFILE.read_bytes())
    original = copy.deepcopy(saved)
    state = dict(
        profile=saved, registered_profile=saved, finite=True, phase="enumerate"
    )
    rows = profile.floor_report(state)
    assert rows.keys() == saved.keys() - {"version", "reporting"}
    assert rows["fit_updates"]["registered_bound"] == 5000
    assert saved == original
