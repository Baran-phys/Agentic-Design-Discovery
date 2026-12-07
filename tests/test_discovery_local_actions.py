"""One signed choice is reproduced in a frozen trial, a live block and its witness replay."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import subprocess

import pytest

from agenticdd import cycle, development
from agenticdd.contract import seed_for
from test_discovery_admission import wheels, signing_key
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification


class MoveProblem(IntegerProblem):
    @property
    def local_moves(self):
        return {'jump': lambda parent, raw, seed: parent + 2 * raw}

    def validate(self, repair, constraints):
        assert repair in ({'increment': 1}, {'increment': 3})
        assert set(constraints) == {'minimum'}

    def repair(self, raw, config, seed):
        return abs(raw) + config['increment']


class GroupPolicy(IntegerPolicy):
    def __init__(self, contract):
        super().__init__()
        self.draws = {seed_for(contract, 'action', it, group, i): 105 + (i if group else 0)
                      for it in (0, 1) for group in range(2) for i in range(4)}

    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
        if parent is not None:
            return self.draws.get(seed, 105)
        return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)


def register(root):
    CS = pytest.importorskip('ConfigSpace')
    space = CS.ConfigurationSpace({'radius': (.1, .9), 'group_size': (2, 4), 'local_action': ['default', 'jump-deep']})
    c = specification(terminal_utility={'kind': 'best_score', 'arm': 'nft', 'target': 1000,
                                        'marginal_gain_threshold': .01},
                      comparison_arms=['frozen', 'shuffled'],
                      local_actions={'jump-deep': {'move': 'jump', 'repair': {'increment': 3}, 'cost': 7}},
                      research={'space': space.to_serialized_dict(), 'horizon': 4, 'utility': 'contract_gain',
                                'minimum_valid_fraction': 1., 'max_live_iterations': 1,
                                'default_recipe': {'radius': .25, 'group_size': 4, 'local_action': 'default'}})
    task, policy = MoveProblem(), GroupPolicy(c)
    cycle.create(root, c, example_data(), task=task, policy=policy, development=True)
    def tick(action, settings, mode='live'):
        return cycle.advance(root, action, settings, mode=mode, task=task, policy=policy,
                             expected_revision=cycle.inspect(root)['revision'],
                             forecast={'expected_gain': 0, 'rationale': 'measure the registered move'})
    for action, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        tick(action, settings)
    return task, policy, tick


def test_frozen_local_action_price_and_live_signal_probe(tmp_path):
    root = tmp_path / 'campaign'
    task, policy, tick = register(root)
    selected = {'radius': .25, 'group_size': 4, 'local_action': 'jump-deep'}
    before = cycle.inspect(root)
    quote = cycle.preview(root, 'search', selected, mode='snapshot', expected_revision=before['revision'],
                          task=task, policy=policy)
    assert quote['reservation_upper_bound'] == 4 * (7 + CAPTURE['steps'])
    tick('search', selected, 'snapshot')
    state = cycle.state(root)
    trial = state['history'][-1]
    assert trial['charged'] == quote['reservation_upper_bound']
    assert len({r['parent_key'] for r in trial['result']['receipts']}) == 1
    for row in trial['result']['receipts']:
        parent = next(p['object'] for p in state['development_snapshot']['parents'] if p['key'] == row['parent_key'])
        assert row['local_action'] == 'jump-deep' and row['local_action_cost'] == 7
        assert row['move_output'] == parent + 2 * row['raw']
        assert row['verified_score'] == abs(row['move_output']) + 3
    assert development.predict(root, selected)['observations'] == 1
    assert selected.keys() == development.advice(root)['recipe'].keys()
    block = dict(SEARCH, iterations=1, **selected)
    prior = cycle.inspect(root)
    with pytest.raises(ValueError):
        tick('search', dict(block, local_action='undeclared'))
    assert cycle.inspect(root)['spent'] == prior['spent']
    def reserve(settings):
        return cycle.preview(root, 'search', settings, expected_revision=prior['revision'], task=task,
                             policy=policy)['reservation_upper_bound']
    assert reserve(block) - reserve(dict(block, learn=False)) == 2  # NFT and shuffled have an update tariff of one.
    status = tick('search', dict(block, learn=False))
    assert status['arms']['nft']['last_collection']['mixed_groups'] == 1
    assert status['arms']['nft']['last_collection']['update_status'] == 'probe_only'
    assert not policy.updates
    tick('search', block)
    assert policy.updates and all({row['group'] for row in batch} == {1} for _, batch, _ in policy.updates)
    for arm in ('nft', 'frozen', 'shuffled'):
        records = cycle.action_page(root, arm, 0, 16)['rows']
        assert len(records) == 16 and {r['local_action_cost'] for r in records} == {7}
        assert {r['local_action'] for r in records} == {'jump-deep'}
    for row in cycle.action_page(root, 'nft', 0, 16)['rows']:
        assert row['local_action'] == 'jump-deep'
        assert row['move_output'] == row['parent'] + 2 * row['raw']
        assert row['verified_score'] == abs(row['move_output']) + 3
    certificates = cycle.evidence(root)['certificates']
    index = next(i for i, cert in enumerate(certificates) if cert['stage'] == 'search')
    assert cycle.replay_certificate(root, index, task=task)['verified']
    with sqlite3.connect(root / 'discovery.sqlite3') as db:
        row_id, raw = db.execute('SELECT id,body FROM actions WHERE arm=? ORDER BY id LIMIT 1 OFFSET ?',
                                 (certificates[index]['arm'], certificates[index]['offset'])).fetchone()
        corrupt = json.loads(raw)
        corrupt['local_action'] = 'default'
        db.execute('UPDATE actions SET body=? WHERE id=?', (json.dumps(corrupt), row_id))
    with pytest.raises(ValueError, match='local action'):
        cycle.replay_certificate(root, index, task=task)


def test_hvector_corner_move_changes_at_most_one_standard_monomial(tmp_path, monkeypatch, wheels):
    from agenticdd import admission
    from agenticdd.contract import encoded

    package = Path(__file__).resolve().parents[1] / 'examples/discovery/packages/h-vector'
    c = json.loads((package / 'contract.json').read_text())
    c['task'].update(width=3, height=3, degree=1)
    c.update(quality_bar=2, capture_score=1, terminal_utility=dict(kind='best_score', arm='nft', target=2,
                                                                   marginal_gain_threshold=0),
             local_actions={'corner': {'move': 'one-box', 'cost': 5, 'repair': {}}})
    wheel = next(w for w in wheels if 'h_vector' in w.name)
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv('AGENTICDD_ALLOWED_SIGNERS', str(allowed))
    packet = tmp_path / 'approval'
    packet.write_bytes(encoded(admission.approval_payload(wheel, c)))
    subprocess.run(['ssh-keygen', '-q', '-Y', 'sign', '-f', str(key), '-n', admission.NAMESPACE, str(packet)], check=True)
    receipt = admission.admit(wheel, c, packet.with_suffix('.sig'), tmp_path / 'registry')
    task = admission.resolve(c, receipt)
    parent = {'heights': [2, 1, 0]}
    for raw, expected in [([[3, 1, 0]], [3, 1, 0]), ([[0, 1, 0]], [1, 1, 0]),
                          ([[2, 1, 0]], [2, 1, 0])]:
        proposal = task.local_moves['one-box'](deepcopy(parent), raw, 17)
        checked = task.verify(task.repair(proposal, {}, 17))
        assert checked['valid'] and checked['object']['heights'] == expected


def test_undeclared_or_unpriced_move_rejected_before_registration(tmp_path):
    for i, option in enumerate([{'move': 'arbitrary_method', 'repair': {'increment': 3}, 'cost': 5},
                                {'move': 'jump', 'repair': {'increment': 3}, 'cost': 0}]):
        root = tmp_path / str(i)
        c = specification(terminal_utility={'kind': 'best_score', 'arm': 'nft', 'target': 1000,
                                            'marginal_gain_threshold': .01},
                          local_actions={'bad-choice': option})
        with pytest.raises(ValueError, match='move|tariff'):
            cycle.create(root, c, example_data(), task=MoveProblem(), policy=IntegerPolicy(), development=True)
        assert not (root / 'discovery.sqlite3').exists()
