import pytest
from agenticdd import success


@pytest.mark.parametrize('kind,current,expected', [('new_classes', 1, 1), ('best_score', 10, 4), ('first_witness', 0, 1)])
def test_frozen_gain_uses_the_registered_public_incumbent_and_counts_classes_once(kind, current, expected):
    contract = {'terminal_utility': {'kind': kind, 'target': 15 if kind == 'best_score' else 1}, 'quality_bar': 9}
    snapshot = {'utility_before': current, 'known_class_hashes': [success.digest('known')]}
    rows = [dict(admissible=ok, verified_score=score, key=key) for ok, score, key in (
        (True, 14, 'known'), (True, 11, 'new'), (True, 13, 'new'), (False, 99, 'inadmissible'), (True, 8, 'weak'))]
    result = success.frozen_gain(contract, snapshot, rows)
    assert result['gain'] == expected
    assert result['target_reached'] == (current + expected >= contract['terminal_utility']['target'])


def test_target_forecast_measures_mathematical_gain_without_a_frozen_arm(tmp_path):
    from test_discovery_b_integration import create_case
    from agenticdd import cycle
    _, advance, _ = create_case(tmp_path, 'new_classes', 4, quality_bar=1, capture_score=1)
    result = advance('baseline', {}, expected_revision=0, forecast={'expected_gain': 2, 'rationale': 'two classes'})
    assert result['utility'] == 1
    assert cycle.state(tmp_path)['history'][-1]['forecast_outcome']['observed_minus_predicted'] == -1


def test_host_derives_a_custom_strategys_forecast_reward_from_checked_witnesses():
    from agenticdd import cycle
    from test_discovery_cycle import IntegerProblem, specification

    class Strategy:
        def evaluate(self, *args, **kwargs):
            return dict(utility=999, gate_pass=False, cost=1, receipts=[dict(repaired=11, valid=True,
                        key='11', verified_score=11, witness={'magnitude': 11}, admissible=True)])

    task = IntegerProblem()
    task.development_strategy = Strategy()
    contract = specification(terminal_utility=dict(kind='best_score', arm='nft', target=11, marginal_gain_threshold=0),
                             research=dict(minimum_valid_fraction=1))
    state = dict(contract=contract, development_snapshot=dict(utility_before=10, known_class_hashes=[]))
    event = dict(effective_recipe={}, context=dict(horizon=1), reserved=2)
    result = cycle._snapshot(state, event, task, None, {})
    assert result['utility'] == 1 and result['target_reached']
    assert result['gate_pass'] is False
    assert result['cost'] == 2


def test_frozen_development_follows_the_designated_archive_and_checkpoint():
    from agenticdd import development
    from test_discovery_cycle import IntegerProblem, specification
    task = IntegerProblem()
    c = specification(terminal_utility=dict(kind='new_classes', target=2, arm='frozen'),
                      research={'utility':'contract_gain','horizon':4})
    s = dict(contract=c, contract_hash='contract', data={'train':[], 'reference':[]}, certificates=[], fits=2,
             sampler={}, policy_version='v', device='cpu', arms={'frozen':{'checkpoint':'frozen-ckpt','archive':{}},
             'nft':{'checkpoint':'nft-ckpt','archive':{}}})
    development.freeze(s, task)
    assert s['development_snapshot']['checkpoint'] == 'frozen-ckpt'


def test_independent_checker_rechecks_source_equivalence_for_class_claims(monkeypatch):
    from agenticdd import admission
    from agenticdd.contract import digest
    task = {'name':'fixture'}
    raw = {'train':[{'root':'r','object':12}], 'reference':[]}
    state = {'contract': {'terminal_utility': {'kind':'new_classes'}, 'task':task}, 'data_hash':digest(raw),
             'data': {'train':[dict(root='r', repaired_input=12, object=12, valid=True, score=12, key='12')], 'reference':[]},
             'admission':{'installation':'example'}}
    candidate = dict(object=1, key='1', valid=True, score=1)
    def conflicting_checker(spec, path, objects):
        return [dict(valid=True, score=v, key='1') for v in objects]
    monkeypatch.setattr(admission, 'independent_replay', conflicting_checker)
    with pytest.raises(ValueError, match='Independent checker'):
        success.independent_membership(state, candidate, [])
