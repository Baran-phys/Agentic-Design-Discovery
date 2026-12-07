"""A v1 contract names its version with the field "agenticdd"."""
import json

import pytest

from agenticdd import public_contract
from agenticdd.__main__ import main
from agenticdd.core import runtime
from test_core_host import brief


def test_version_one_is_read_as_the_current_engine():
    assert public_contract.translate({"agenticdd": 1, "target": 3}) == {"discovery_protocol": 6, "target": 3}


def test_a_contract_without_the_field_is_unchanged():
    contract = {"discovery_protocol": 5, "target": 3}
    assert public_contract.translate(contract) == contract


@pytest.mark.parametrize("value", [0, 2, "1", True, 1.0, None])
def test_other_versions_are_refused(value):
    with pytest.raises(ValueError, match="agenticdd"):
        public_contract.translate({"agenticdd": value})


def test_both_fields_together_are_refused():
    with pytest.raises(ValueError, match="discovery_protocol"):
        public_contract.translate({"agenticdd": 1, "discovery_protocol": 6})


def test_the_command_line_creates_a_campaign_from_a_version_one_contract(tmp_path, capsys):
    contract = {**brief(7), "target": 48}
    contract.pop("discovery_protocol", None)
    contract["agenticdd"] = 1
    config = tmp_path / "contract.json"
    config.write_text(json.dumps(contract))
    root = tmp_path / "campaign"
    main(["create", str(root), "--contract", str(config), "--qualification", "--model", "external-qa", "--development"])
    capsys.readouterr()
    assert (root / runtime.DATABASE).is_file()


def test_an_unsupported_version_is_a_usage_error_not_a_traceback(tmp_path, capsys):
    contract = {**brief(7), "target": 48}
    contract.pop("discovery_protocol", None)
    contract["agenticdd"] = 2
    config = tmp_path / "contract.json"
    config.write_text(json.dumps(contract))
    with pytest.raises(SystemExit) as stop:
        main(["create", str(tmp_path / "campaign"), "--contract", str(config), "--model", "external-qa", "--development"])
    assert stop.value.code == 2
    assert '"agenticdd"' in capsys.readouterr().err


def test_the_shipped_example_contract_creates_a_campaign(tmp_path, capsys):
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "contracts" / "cube21.json"
    assert json.loads(example.read_text())["agenticdd"] == 1
    root = tmp_path / "campaign"
    main(["create", str(root), "--contract", str(example), "--rehearsal", "--development", "--no-llm"])
    capsys.readouterr()
    assert (root / runtime.DATABASE).is_file()


def test_the_recipe_study_says_that_it_is_not_part_of_this_release(tmp_path):
    from agenticdd import recipe_study

    with pytest.raises(ValueError, match="not part of this release"):
        recipe_study.registration(tmp_path / "registration.json")
