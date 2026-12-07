import json
import pytest
from agenticdd import cycle
from agenticdd.problems import example_contract, get_task
from test_discovery_cycle import IntegerPolicy


def test_stage_one_credits_verified_public_candidates_outside_retained_data(tmp_path):
    pytest.importorskip('nevergrad')
    c = example_contract('sign-determinant')
    c.update(capture_score=0, quality_bar=0, invalid_reward=-1, budget=20000,
             terminal_utility=dict(kind='new_classes', target=1, arm='nft', marginal_gain_threshold=0),
             source_plan=dict(train=1, reference=1, evaluations_per_root=8, max_evaluations=56,
                              optimizer='OnePlusOne', seed=17))
    task = get_task(c['task'])
    result = cycle.create(tmp_path, c, None, task=task, policy=IntegerPolicy(), development=True)
    state = cycle.state(tmp_path)
    known = {r['key'] for split in state['data'].values() for r in split}
    ledger = [json.loads(line) for line in (tmp_path/'nevergrad-source'/'evaluations.jsonl').read_text().splitlines()]
    public_new = {r['key'] for r in ledger if r['split'] == 'train' and r['admissible']} - known
    assert public_new
    assert result['phase'] == 'target_reached' and result['utility'] == len(public_new)
    assert {cert['key'] for cert in state['certificates']} == public_new
    assert all(cycle.replay_certificate(tmp_path, i, task=task)['stage'] == 'acquisition'
               for i in range(len(state['certificates'])))
    assert result['nevergrad_comparison']['nevergrad_utility'] == result['utility']


def test_rescore_uses_the_acquisition_contract_for_an_imported_generated_source(tmp_path):
    pytest.importorskip('nevergrad')
    from agenticdd import rescore, simulators
    c = example_contract('sign-determinant')
    c.update(capture_score=0, quality_bar=0, invalid_reward=-1, budget=20000,
             terminal_utility=dict(kind='new_classes', target=10, arm='nft', marginal_gain_threshold=0))
    task = get_task(c['task'])
    directory = tmp_path / 'inputs'
    simulators.simulate_nevergrad(directory, c, task, train=1, reference=1, evaluations_per_root=6,
                                  max_evaluations=40, seed=17, optimizer='OnePlusOne')
    bound = json.loads((directory / 'contract.json').read_text())
    population = json.loads((directory / 'data.json').read_text())
    receipt = simulators.read_receipt(directory / 'data.json', bound)
    root = tmp_path / 'run'
    cycle.create(root, bound, population, task=task, policy=IntegerPolicy(), source_receipt=receipt, development=True)
    view = rescore._native(root, bound)
    assert view['summary']['by_stage']['acquisition'] == len(receipt['public_candidates'])
