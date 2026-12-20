"""An unsigned protocol 6 contract opts in explicitly, including its frozen instructions."""

import hashlib
from pathlib import Path

import pytest

from agenticdd import contract_new
from agenticdd.core import profile, runtime, source
from agenticdd.marvin import lifecycle, prompt
from test_core_host import brief
from test_core_flow import BinarySites
from test_marvin_acceptance import campaign, cli
from test_marvin_numeric import state6


@pytest.mark.parametrize("extra", [
    {"capture": "gate"}, {"capture_margin": 0.1},
    {"capture": "default", "capture_margin": 0},
    {"capture": None, "capture_margin": 0},
    *[{"capture": "evidence", "capture_margin": x}
      for x in (False, None, "0.1", -0.01, 1, float("nan"), float("inf"))],
])
def test_bad_contract(extra):
    with pytest.raises(ValueError, match="capture"):
        profile.validate_contract(dict(brief(), discovery_protocol=6, **extra))


def test_absence_preserves_original_contract_and_prompt():
    contract = dict(brief(), discovery_protocol=6)
    assert profile.validate_contract(contract) == contract
    assert profile.mathematical_payload(contract) == {
        k: v for k, v in contract.items() if k != "discovery_protocol"
    }
    text, receipt = prompt.load()
    assert receipt["always_loaded_tokens"] == 4000
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "64a8e1fd16825dabe25f642d7cafb660c5b260a76eb6cc800dd956a39b67013f"
    )
    assert "capture_verdict" not in text


@pytest.mark.parametrize("version", [4, 5])
def test_no_legacy_opt_in(version):
    with pytest.raises(ValueError, match="protocol 6"):
        profile.validate_contract(dict(brief(), discovery_protocol=version, capture="gate",
                                       capture_margin=0.1))


@pytest.mark.parametrize("mode", ["gate", "evidence"])
def test_signed_settings_and_frozen_campaign_instructions(tmp_path, capsys, mode):
    extra = dict(capture=mode, capture_margin=0.25)
    contract = dict(brief(), discovery_protocol=6, **extra)
    profile.validate_contract(contract)
    assert extra.items() <= profile.mathematical_payload(contract).items()
    root = campaign(tmp_path, capsys, contract_overrides=extra)
    receipt = runtime.inspect(root)["prompt_receipt"]
    snapshot = prompt.checked(root, receipt, "FLOWTTD_REFERENCE.md")
    text, saved = prompt.load(snapshot)
    assert receipt == saved and saved["always_loaded_tokens"] <= 4000
    assert f"capture={mode}" in text
    assert "a failed capture is only recorded" not in text
    assert "capture passes" not in text
    request = cli(capsys, "request", root)
    assert f"capture={mode}" in str(request)
    b7 = prompt.section("B7", snapshot)
    assert prompt.STAGES["capture_verdict"] == "B7"
    assert all(word in b7 for word in ("capture_evidence", "with replacement", "capture_margin"))
    assert ("capture_verdict" in b7) == (mode == "evidence")
    assert "resampled p-values" not in prompt.section("B17", snapshot)
    assert (prompt.ROOT / "CAPTURE.md").read_bytes() == (
        Path(__file__).parents[1] / "docs/marvin-drafts/CAPTURE.md"
    ).read_bytes()


def test_price_of_diagnostic_arms(tmp_path):
    state = state6(tmp_path)
    state["contract"]["budget"] = {"wall_seconds": 100000, "cpu_count": 1, "gpu_count": 0}
    pilot = dict(calibration_id=source.calibration_id(state, BinarySites()), batch_size=128,
                 median_verify_seconds=0.1, median_fit_update_seconds=0.001,
                 median_nft_update_seconds=0.002, median_sample_seconds=0.2,
                 elapsed_seconds=1, distinct_fraction=1)
    old = source.feasibility_quote(state, BinarySites(), pilot)
    assert old["planned_capture_seconds"] == pytest.approx(512 * 0.3)
    state["contract"].update(capture="gate", capture_margin=0.1)
    pilot["calibration_id"] = source.calibration_id(state, BinarySites())
    quote = source.feasibility_quote(state, BinarySites(), pilot)
    price = 512 * (2 * 0.2 + 3 * 0.1)
    assert quote["planned_capture_seconds"] == pytest.approx(price)
    state["results"]["pilot"] = pilot
    state["floors"] = {"capture": {}}
    preview = lifecycle.price(state, "capture", {"draws": 512}, 500)
    assert preview["budget"]["pilot_kernel_estimate"] == pytest.approx(price)
    isolated = dict(quote, screen_seconds=1, source_seconds=0, suggested_wall_seconds=1)
    assert contract_new.clock_need(isolated, 1, contract_new.SHARES)["stage_seconds"] >= (
        price / contract_new.SHARES["capture_share"]
    )
    # Scale the empirical single-child panel cost too, even when it exceeds
    # the original pilot estimate on the full sweep.
    adjusted = contract_new.clock_need(dict(quote, source_seconds=0), 1, contract_new.SHARES)
    ratio = price / old["planned_capture_seconds"]
    assert adjusted["stage_seconds"] == pytest.approx(
        contract_new.SAFETY * contract_new.CAPTURE_PER_SWEEP * adjusted["sweep_seconds"]
        * ratio / contract_new.SHARES["capture_share"]
    )
