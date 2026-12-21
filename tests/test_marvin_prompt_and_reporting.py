"""Public prompt budgets, recipe boundaries, and measured host figures."""

import csv
import math

import pytest


def test_prompt_files_bound_and_always_loaded_cap(tmp_path):
    from agenticdd.marvin import prompt
    import shutil

    for name in prompt.FILES:
        shutil.copy(prompt.ROOT / name, tmp_path / name)
    text, receipt = prompt.load(tmp_path)
    assert "## A3." in text and "## B17." not in text
    assert 0 < receipt["always_loaded_tokens"] <= 4000
    assert set(receipt["sha256"]) == set(prompt.FILES)
    with (tmp_path / "MARVIN.md").open("a") as out:
        out.write(" extra" * 4000)
    with pytest.raises(ValueError, match="4000"):
        prompt.load(tmp_path)


def test_histograms_share_bins_and_propagate_run_uncertainty(tmp_path):
    from agenticdd.marvin import figures

    ref = [
        {"score": value, "root": group}
        for group, value in [(0, 0), (1, 2)]
        for i in range(10)
    ]
    samples = [{"score": 0}] * 5 + [{"score": 2}] * 15
    figures.write(
        tmp_path,
        {
            "heldout_elite": ref,
            "capture": samples,
            "chance": samples,
            "training_elite": ref,
            "first": samples,
            "middle": samples,
            "last": samples,
        },
        target=4,
        best=2,
    )
    for name in ("capture", "boosting"):
        for suffix in ("pdf", "png", "csv"):
            assert (tmp_path / f"{name}.{suffix}").stat().st_size > 30
        assert (tmp_path / f"{name}-counts.pdf").is_file()
        assert (tmp_path / f"{name}-counts.png").is_file()
    rows = list(csv.DictReader((tmp_path / "capture.csv").open()))
    assert rows and int(rows[-1]["sample_count"]) == 15
    last = rows[-1]
    uncertainty = math.hypot(
        float(last["sample_sigma"]), float(last["reference_sigma"])
    )
    assert float(last["pull"]) == pytest.approx((0.75 - 0.5) / uncertainty)
    assert sum(int(row["sample_count"]) for row in rows) == 20
    assert sum(int(row["reference_count"]) for row in rows) == 20


def test_recipe_changes_only_on_commit_and_invalidates_frozen_capture():
    from agenticdd.marvin import lifecycle

    chosen = dict(radius=0.1, steps=64, sampler="midpoint", constraints={})
    state = dict(
        phase="live",
        launch_recipe=chosen.copy(),
        frozen_recipe=chosen.copy(),
        post_opened=True,
        results={
            "fit": {"checkpoint": "abc"},
            "capture": {"passed": True},
            "group_probe": {"passed": True},
        },
    )
    lifecycle.commit_recipe(state, {**chosen, "radius": 0.2})
    assert state["launch_recipe"]["radius"] == 0.2
    assert state["phase"] == "screen" and state["frozen_recipe"] is None
    assert state["results"]["fit"]["checkpoint"] == "abc"
    assert "capture" not in state["results"] and "group_probe" not in state["results"]


def test_smac_id_binds_action_and_current_campaign_revision(tmp_path):
    from agenticdd.marvin import lifecycle

    state = {"campaign": "a", "revision": 4}
    suggested = {"settings": {"lr": 0.0001}, "optimizer": "SMAC3"}
    first = lifecycle.advice_id(state, "fit", suggested)
    assert first != lifecycle.advice_id({**state, "revision": 5}, "fit", suggested)
    assert first != lifecycle.advice_id(state, "refit", suggested)
    assert first != lifecycle.advice_id({**state, "campaign": "b"}, "fit", suggested)


def test_campaign_references_stay_bound_after_resource_change(tmp_path):
    import shutil
    from agenticdd.marvin import prompt

    assets = tmp_path / "assets"
    shutil.copytree(prompt.ROOT, assets)
    _, receipt = prompt.load(assets)
    snap = prompt.freeze(tmp_path / "campaign", receipt, assets)
    (assets / "FLOWTTD_REFERENCE.md").write_text("future revision")
    assert "B5." in prompt.section("B5", snap)
    (snap / "FLOWTTD_REFERENCE.md").write_text("corrupted")
    with pytest.raises(ValueError, match="digest"):
        prompt.checked(tmp_path / "campaign", receipt, "FLOWTTD_REFERENCE.md")


def test_unattended_timeout_propagates_default_once(tmp_path):
    from agenticdd.core import runtime
    from agenticdd.marvin import session, tools
    from test_core_host import brief

    contract = {**brief(7), "discovery_protocol": 6}
    contract["budget"]["mathematician_timeout_seconds"] = 0.04
    runtime.create(tmp_path, contract, development=True)
    tools.ask_mathematician(
        tmp_path, "Proceed?", "A fixture", "Use the existing target"
    )
    answer = session.wait_for_operator(tmp_path)
    assert answer["default_applied"] and answer["answer"] == "Use the existing target"
    assert session.wait_for_operator(tmp_path) is None


def test_public_preview_prices_time_and_identifies_data_policy(tmp_path):
    from agenticdd.core import runtime
    from test_core_host import brief

    root = tmp_path / "campaign"
    state = runtime.create(
        root, {**brief(7), "discovery_protocol": 6}, development=True
    )
    view = runtime.preview(root, "prior", {}, state["revision"])
    assert view["budget"]["available_seconds"] > 0
    assert view["budget"]["unit"] == "seconds"
    assert view["budget"]["bucket"] == "other"
    assert view["floors"]["other_share"] == 0.02
    assert runtime.inspect(root)["revision"] == state["revision"]


def test_expected_counts_use_smaller_sample_exposure(tmp_path):
    from agenticdd.marvin import figures

    ref = [dict(score=n % 2, root=n % 4) for n in range(100)]
    figures.write(
        tmp_path,
        {"heldout_elite": ref, "capture": [{"score": 0}] * 6},
        target=4,
        best=None,
    )
    with (tmp_path / "capture.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 1
    assert (int(rows[0]["reference_count"]), int(rows[0]["sample_count"])) == (100, 6)


def test_new_weights_preserve_committed_geometry_but_withdraw_admission():
    from agenticdd.marvin import lifecycle

    chosen = {"radius": 0.15, "steps": 64, "sampler": "categorical", "constraints": {}}
    state = {
        "launch_recipe": chosen.copy(),
        "frozen_recipe": chosen.copy(),
        "results": {"screen": {}, "capture": {"passed": True}},
    }
    lifecycle.withdraw(state, weights=True)
    assert state["launch_recipe"] == chosen
    assert state["frozen_recipe"] is None and not state["results"]


def test_returning_to_a_stage_counts_all_previous_turns():
    from agenticdd.marvin.session import stage_turns

    def turns(stage, start, n):
        return [
            v
            for i in range(start, start + n)
            for v in (
                {"kind": "requested", "request_id": str(i), "discovery_stage": stage},
                {"kind": "assistant", "request_id": str(i)},
            )
        ]

    records = turns("screen", 0, 40) + turns("capture", 40, 1) + turns("screen", 41, 3)
    assert stage_turns(records, "screen") == 43
    assert (
        stage_turns(
            turns("FlowTTD", 0, 30) + turns("fit", 30, 10) + turns("FlowTTD", 40, 20),
            "FlowTTD",
        )
        == 50
    )


def test_summary_retains_decisive_screen_and_capture_evidence():
    from agenticdd.marvin.session import public_summary

    packet = dict(
        public_certificates=[],
        best_by_stage={},
        results={
            "screen": {
                "radius_sweep": {
                    "selected_radius": 0.1,
                    "criterion": "novel_best_child_at_least_parent",
                    "cells": [
                        {
                            "checkpoint": "key",
                            "radius": 0.1,
                            "arms": {
                                arm: {"novel_best_child_at_least_parent": v}
                                for arm, v in (
                                    ("learned", 0.7),
                                    ("zero_field", 0.3),
                                    ("random_edit", 0.2),
                                )
                            },
                        }
                    ],
                },
                "selected_checkpoint": "key",
                "probe_radius": 0.1,
                "sampler": {"steps": 64},
            },
            "capture": {
                "passed": False,
                "mmd": 0.4,
                "mmd_margin": 0.1,
                "validity": 0.99,
                "copy_fraction": 0.4,
                "guards_passed": False,
            },
        },
    )
    out = public_summary(packet)["results"]
    assert out["screen"]["selected_group_fractions"] == {
        "learned": 0.7,
        "zero_field": 0.3,
        "random_edit": 0.2,
    }
    assert (
        out["capture"]["mmd_margin"] == 0.1 and out["capture"]["copy_fraction"] == 0.4
    )


def test_marvin_floor_report_prints_selected_and_observed_settings(tmp_path):
    from test_core_host import brief
    from agenticdd.core import runtime

    root = tmp_path / "run"
    runtime.create(root, {**brief(7), "discovery_protocol": 6}, development=True)
    with runtime._connect(root) as db:
        state = runtime._read(db)
    state["history"].append(
        dict(
            action="fit",
            settings={
                "model": "sequence_attention",
                "width": 512,
                "depth": 4,
                "heads": 8,
            },
            result={"updates": 12, "training_rows": 12800, "examples_processed": 1536},
        )
    )
    reported = runtime.floor_report(state)
    assert reported["flow_model.width_min"]["selected"] == 512
    assert reported["fit.fit_passes"]["observed"] == 1536 / 12800
    assert (
        reported["marvin_llm.always_loaded_tokens_max"]["observed"]
        == state["prompt_receipt"]["always_loaded_tokens"]
    )


def test_stage_limit_reaches_operator_report_and_closes_numerical_spending(tmp_path):
    from test_core_host import brief
    from agenticdd.core import runtime
    from agenticdd.marvin import session

    runtime.create(tmp_path, {**brief(7), "discovery_protocol": 6}, development=True)
    records = [
        v
        for i in range(40)
        for v in (
            dict(kind="requested", request_id=i, discovery_stage="prior"),
            dict(kind="assistant", request_id=i),
        )
    ]

    def append(path, manifest, history, kind, **event):
        history.append(dict(kind=kind, **event))

    assert (
        session.turn_open(tmp_path / "host", {}, records, append, "awaiting_model")
        == "report"
    )
    state = runtime.inspect(tmp_path)
    assert (
        state["actions"] == [] and state["stop_reason"] == "marvin_stage_turn_limit"
    )


def test_campaign_turn_400_is_the_final_report(tmp_path):
    from test_core_host import brief
    from agenticdd.core import runtime
    from agenticdd.marvin import session

    runtime.create(tmp_path, {**brief(7), "discovery_protocol": 6}, development=True)
    records = [
        v
        for i in range(399)
        for v in (
            dict(kind="requested", request_id=i, discovery_stage="past"),
            dict(kind="assistant", request_id=i),
        )
    ]

    def append(path, manifest, history, kind, **event):
        history.append(dict(kind=kind, **event))

    assert (
        session.turn_open(tmp_path / "host", {}, records, append, "awaiting_model")
        == "report"
    )
    assert runtime.inspect(tmp_path)["stop_reason"] == "marvin_campaign_turn_limit"


def test_marvin_can_page_each_registered_floor_without_changing_revision(tmp_path):
    from test_core_host import brief
    from agenticdd.core import cli, runtime

    start = runtime.create(
        tmp_path, {**brief(7), "discovery_protocol": 6}, development=True
    )
    read = cli.handlers(tmp_path)["read_history"]
    page = read(stage="floors", offset=0, limit=20)
    fields = []
    while True:
        fields.extend(row["floor"] for row in page["rows"])
        if page["next_offset"] is None:
            break
        page = read(stage="floors", offset=page["next_offset"], limit=20)
    assert set(fields) == set(start["floors"])
    assert runtime.inspect(tmp_path)["revision"] == start["revision"]


def test_three_rejections_block_dispatch_of_unchanged_fourth_call():
    from agenticdd.marvin import session

    args = {"action": "fit", "settings": {"depth": 1}}
    receipt, key, _ = session.tool_receipt(
        "[error] below floor", "preview_discovery", args, [], 2000, 3
    )
    records = [dict(kind="tool", rejection=key) for _ in range(3)]
    assert session.rejection_limited("preview_discovery", args, records, 3)
    assert not session.rejection_limited(
        "preview_discovery", {**args, "settings": {"depth": 2}}, records, 3
    )


def test_long_yields_and_radius_evidence_have_read_only_cursors(tmp_path, monkeypatch):
    from test_core_host import brief
    from agenticdd.core import cli, runtime

    state = runtime.create(
        tmp_path, {**brief(7), "discovery_protocol": 6}, development=True
    )
    records = [
        dict(
            stage="screen",
            recipe="recipe-" + str(i),
            draws=i,
            description="fold " * 200,
        )
        for i in range(75)
    ]
    monkeypatch.setattr(runtime, "read_yields", lambda root: {"streams": records})
    handlers = cli.handlers(tmp_path)
    page = handlers["read_yields"]()
    assert page["streams"] == records[: len(page["streams"])] and 0 < page[
        "next_offset"
    ] < len(records)
    second = handlers["read_history"](
        stage="yields", offset=page["next_offset"], limit=20
    )
    assert second["rows"][0] == records[page["next_offset"]]
    cells = [
        dict(
            radius=0.05,
            checkpoint="id",
            arms={"learned": {"novel_best_child_at_least_parent": 0.6}},
        )
    ]
    with runtime._connect(tmp_path, write=True) as db:
        data = runtime._read(db)
        data["results"]["screen"] = {"radius_sweep": {"cells": cells}}
        runtime._save(db, data)
    result = handlers["read_history"](stage="radius_sweep", offset=0, limit=20)
    assert (
        result["rows"] == cells
        and runtime.inspect(tmp_path)["revision"] == state["revision"]
    )

def test_long_result_retains_publication_warning():
    from agenticdd.marvin import session, prompt
    snapshot = session.public_summary(dict(
        protocol=6, public_certificates=[], best_by_stage={}, results={}, report_warning="evidence withheld",
        exact=dict(checked=1, refuted=0, confirmed=1, best=None, owed=True)))
    snapshot["extra"] = "value " * 4000
    compact = prompt.bounded(snapshot, 400)
    assert compact["report_warning"] == "evidence withheld" and compact["exact"]["owed"]


def test_b11_consistent_with_deferred_checks_and_opening():
    import hashlib
    from pathlib import Path
    from agenticdd.marvin import prompt
    notes = prompt.section("B11")
    assert "After every action the backend runs" not in notes
    assert "The verifier is the contract's exact scorer." not in notes
    assert "pending" in notes and "numerical" in notes
    opening, receipt = prompt.load()
    assert receipt["always_loaded_tokens"] == 4000
    assert hashlib.sha256(opening.encode()).hexdigest() == "64a8e1fd16825dabe25f642d7cafb660c5b260a76eb6cc800dd956a39b67013f"
    draft = Path(__file__).resolve().parents[1] / "docs/marvin-drafts/FLOWTTD_REFERENCE.md"
    assert draft.read_bytes() == (prompt.ROOT / draft.name).read_bytes()

def test_an_existing_campaign_reads_its_frozen_b11(tmp_path):
    from agenticdd.marvin import prompt
    import shutil
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in prompt.FILES:
        shutil.copy(prompt.ROOT / name, assets)
    sheet = assets / "FLOWTTD_REFERENCE.md"
    sheet.write_text(sheet.read_text().replace("**Fast reward.**", "Frozen historical fixture"))
    _, receipt = prompt.load(assets)
    prompt.freeze(tmp_path, receipt, assets)
    old = prompt.checked(tmp_path, receipt, "FLOWTTD_REFERENCE.md")
    assert "Frozen historical fixture" in prompt.section("B11", old)
    assert "Frozen historical fixture" not in prompt.section("B11")
