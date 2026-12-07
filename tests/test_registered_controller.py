import copy
import pytest

cs = pytest.importorskip("ConfigSpace")
from agenticdd import development
from test_discovery_cycle import IntegerProblem, SEARCH


def test_controller_requires_legal_defaults_and_bounded_blocks():
    space = cs.ConfigurationSpace({"radius": (.1, .9)})
    spec = {"research": {"space": space.to_serialized_dict(), "default_recipe": {"radius": .3}, "horizon": 4,
                         "utility":"mean_score", "minimum_valid_fraction": 1, "max_live_iterations": 2,
                         "controllers": {"snapshot_trials": 4, "live_block": SEARCH, "snapshot_policy": "accept_smac",
                                         "default_policy":"fixed_recipe", "stopping_rule":"budget_or_registered_gate"}},
            "terminal_utility": {}, "constraints": {}}
    development.validate(spec, IntegerProblem())
    broken = copy.deepcopy(spec)
    broken["research"]["controllers"]["live_block"]["iterations"] = 3
    with pytest.raises(ValueError):
        development.validate(broken, IntegerProblem())
    broken = copy.deepcopy(spec)
    broken["research"]["controllers"]["snapshot_trials"] = -1
    with pytest.raises(ValueError):
        development.validate(broken, IntegerProblem())
