"""Check which actions Marvin can learn from the generated stage reference."""

import json
from pathlib import Path
import re

from agenticdd.marvin import prompt


FIXTURE = (
    Path(__file__).resolve().parents[1] / "scripts/fixtures/protocol6-reference.json"
)


def test_walkthrough_shows_measured_stages_in_dependency_order():
    body = prompt.section("B16")
    stages = re.findall(r'advance_discovery\(action="([a-z_]+)"', body)
    expected = [
        "prior",
        "pilot",
        "acquire",
        "learnability",
        "fit",
        "screen",
        "recipe",
        "capture",
        "group_probe",
        "live",
    ]
    assert stages == expected
    assert body.index("read_certificate(index=") > body.index(
        'advance_discovery(action="live"'
    )
    assert "ValueError" not in body


def test_stage_sections_show_legal_calls_and_put_rejections_in_recovery():
    receipts = json.loads(FIXTURE.read_bytes())["calls"]
    recovery = prompt.section("B14")
    for record in receipts:
        if "error" in record["response"]:
            assert record["response"]["error"] in recovery
    for section, action in [
        ("B3", "acquire"),
        ("B4", "learnability"),
        ("B5", "fit"),
        ("B6", "screen"),
        ("B6", "recipe"),
        ("B7", "capture"),
    ]:
        page = prompt.section(section)
        candidates = [
            r
            for r in receipts
            if r["arguments"].get("action") == action
            and "error" not in r["response"]
            and r["tool"] in ("preview_discovery", "advance_discovery")
        ]
        assert candidates, f"{section} lacks a recorded legal {action} example"
        assert any(
            json.dumps(
                {"tool": r["tool"], "arguments": r["arguments"]},
                separators=(",", ":"),
                sort_keys=True,
            )
            in page
            for r in candidates
        )
        assert "ValueError" not in page


def test_b16_is_a_measured_noncertifying_cube21_campaign():
    body = prompt.section("B16")
    assert "cube21" in body and "rehearsal" in body
    assert "qualified" in body and "recover" in body and "buffer refit" in body.lower()
    assert "conditional instructions" not in body and "supplied screen" not in body
    assert "settings=…" not in body
    assert '"advice_id":' in body and "suggest_discovery_recipe" in body
    assert "Nevergrad" in body and "distinct" in body and "32" in body


def test_reference_replays_only_portable_tool_receipts_and_records_resampling_calibration():
    fixture = json.loads(FIXTURE.read_bytes())
    assert all(r["campaign"] != "prepared-live" for r in fixture["calls"])
    assert {"read_problem", "analyze"} <= {r["tool"] for r in fixture["calls"]}
    for heading in ["A1", "A4", "B10"]:
        text = (
            prompt.section(heading)
            if heading.startswith("B")
            else (prompt.ROOT / "FLOWTTD_REFERENCE.md")
            .read_text()
            .split("## " + heading + ".", 1)[1]
            .split("\n##", 1)[0]
        )
        assert "analyze" in text
    assert "Perfect model" in prompt.section(
        "B7"
    ) and "Half the spread" in prompt.section("B7")


def test_cross_machine_analysis_compares_output_and_allows_named_kernel_backend():
    from scripts.build_reference import compare
    from copy import deepcopy
    import pytest

    fixture = {
        "contracts": {},
        "schemas": [],
        "calls": [
            {
                "campaign": "census",
                "label": "size",
                "tool": "analyze",
                "response": {
                    "label": "computed, not certified",
                    "ok": True,
                    "output": "1\n",
                    "backend": "isolated Python / Seatbelt",
                },
            }
        ],
    }
    linux = deepcopy(fixture)
    linux["calls"][0]["response"]["backend"] = "isolated Python / Landlock and seccomp"
    compare(linux, fixture)
    linux["calls"][0]["response"]["output"] = "2\n"
    with pytest.raises(ValueError, match="drift"):
        compare(linux, fixture)


def test_structural_design_features_allow_only_roundoff_across_lapack_builds():
    import pytest
    from copy import deepcopy
    from scripts.build_reference import compare

    packet = {
        "contracts": {},
        "schemas": [],
        "calls": [
            {
                "campaign": "census",
                "label": "read",
                "tool": "read_buffer",
                "response": {"rows": [{"reward": 0, "features": [1.0, 7.17e-18]}]},
            }
        ],
    }
    other = deepcopy(packet)
    other["calls"][0]["response"]["rows"][0]["features"] = [
        0.9999999999999999,
        3.35e-17,
    ]
    compare(packet, other)
    other["calls"][0]["response"]["rows"][0]["features"][1] = 0.001
    with pytest.raises(ValueError, match="drift"):
        compare(packet, other)
