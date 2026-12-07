import pytest
pytest.importorskip("ConfigSpace")
from test_discovery_cycle import IntegerProblem, IntegerPolicy, specification, example_data
from agenticdd import cycle


def test_new_research_contract_cannot_silently_run_unsigned(tmp_path):
    import ConfigSpace as cs
    contract = specification(terminal_utility={"kind":"new_classes","arm":"nft","marginal_gain_threshold":0},
                             research={"space":cs.ConfigurationSpace({"radius":(.1,.2)}).to_serialized_dict(),
                                       "default_recipe":{"radius":.15},"horizon":2,"utility":"mean_score",
                                       "minimum_valid_fraction":1,"max_live_iterations":1})
    root = tmp_path / "run"
    with pytest.raises(ValueError,match="admission"):
        cycle.create(root,contract,example_data(),task=IntegerProblem(),policy=IntegerPolicy())
    assert not root.exists()
    result = cycle.create(root,contract,example_data(),task=IntegerProblem(),policy=IntegerPolicy(),development=True)
    assert result["approval_status"] == "unsigned_development"
