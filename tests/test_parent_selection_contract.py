"""The contract opts in to the lineage rule; without the key nothing changes."""

import pytest

from agenticdd.core import flow, profile
from agenticdd.sampling import parent_selection as ps
from agenticdd.contract import digest
from agenticdd.sampling.sampling import assert_launch, launcher
from test_core_flow import BinarySites, distinct_rows
from test_core_host import brief
from test_marvin_numeric import state6


def test_contract_accepts_the_rule_and_signs_it():
    contract = dict(brief(), discovery_protocol=6, parent_selection=ps.RULE)
    assert profile.validate_contract(contract) == contract
    assert profile.mathematical_payload(contract)["parent_selection"] == ps.RULE
    both = dict(contract, capture="gate", capture_margin=0.3)
    assert profile.validate_contract(both) == both
    assert {"capture", "parent_selection"} <= set(profile.mathematical_payload(both))


@pytest.mark.parametrize("value", [None, "", "puct", True, ["lineage-puct-v1"]])
def test_bad_value_is_refused(value):
    with pytest.raises(ValueError, match="parent_selection"):
        profile.validate_contract(dict(brief(), discovery_protocol=6, parent_selection=value))


@pytest.mark.parametrize("version", [4, 5])
def test_earlier_protocols_are_refused(version):
    with pytest.raises(ValueError, match="parent_selection.*protocol 6"):
        profile.validate_contract(dict(brief(), discovery_protocol=version, parent_selection=ps.RULE))


def test_absence_leaves_the_payload_alone():
    contract = dict(brief(), discovery_protocol=6)
    assert "parent_selection" not in profile.mathematical_payload(contract)


@pytest.mark.parametrize("rule", [None, ps.RULE])
def test_launch_receipt_names_the_rule(tmp_path, rule):
    state, task = state6(tmp_path), BinarySites()
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    training = distinct_rows(0, 8)
    state["results"]["fit"] = dict(complete=True, checkpoint="fixture",
                                   corpus=flow._store_corpus(state, training))
    if rule:
        state["contract"]["parent_selection"] = rule
    sampler = dict(steps=64, sampler="categorical", constraints={}, local_move="none")
    launch = launcher(state, sampler, dict(radius=0.25, children=8, groups=16), "fixture")
    assert launch["selector"] == (rule or "rank-visits-best-child-v4")


def test_a_capture_taken_under_one_rule_cannot_launch_the_other(tmp_path):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    state["results"]["fit"] = dict(complete=True, checkpoint="fixture",
                                   corpus=flow._store_corpus(state, distinct_rows(0, 8)))
    sampler = dict(steps=64, sampler="categorical", constraints={}, local_move="none")
    settings = dict(radius=0.25, children=8, groups=16)
    receipt = dict(launch_digest=digest(launcher(state, sampler, settings, "fixture")))
    assert_launch(receipt, launcher(state, sampler, settings, "fixture"))
    state["contract"]["parent_selection"] = ps.RULE
    with pytest.raises(ValueError):
        assert_launch(receipt, launcher(state, sampler, settings, "fixture"))
