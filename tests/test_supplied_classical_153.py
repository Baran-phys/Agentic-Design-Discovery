from agenticdd import comparator
from test_discovery_cycle import IntegerProblem, specification


def test_supplied_corpus_gets_a_charged_independent_classical_stream():
    contract=specification(discovery_protocol=3,terminal_utility=dict(kind="best_score",target=100,arm="nft",marginal_gain_threshold=0))
    state=dict(contract=contract,contract_hash="hash", setup_cost=2,data={"train":[],"reference":[]},
               certificates=[],pending={"revision":1}, certified_classes={},certified_best=None)
    comparator.initialize(state,None)
    charge=comparator.continue_to_cost(state,8,IntegerProblem())
    assert 0<charge<=8 and len(state["nevergrad"]["rows"])>=1
    assert state["nevergrad"]["optimizer"]=="RestartRepair"
    assert state["nevergrad"]["rows"][0]["origin"]=="classical_restart"


def test_supplied_ng_compatible_task_continues_an_adaptive_optimizer():
    from agenticdd.problems import get_task, example_contract
    c=example_contract("sign-determinant")
    c.update(discovery_protocol=3,terminal_utility=dict(kind="best_score",target=10000,arm="nft",marginal_gain_threshold=0))
    task=get_task(c["task"])
    state=dict(contract=c,contract_hash="hash", setup_cost=2,data={"train":[],"reference":[]},
               certificates=[],pending={"revision":1}, certified_classes={},certified_best=None)
    comparator.initialize(state,None,task)
    assert state["nevergrad"]["optimizer"]=="OnePlusOne"
    comparator.continue_to_cost(state,4*c["costs"]["repair_verify"]+4*c["costs"]["verify"],task)
    assert len(state["nevergrad"]["rows"])>=2
