"""Independent checks of the public, versioned discovery campaign interface."""

from importlib import import_module

import pytest


def cycle_module():
    try:
        return import_module('agenticdd.cycle')
    except ModuleNotFoundError as error:
        if error.name in ('agenticdd', 'agenticdd.cycle'):
            pytest.fail('The host-owned discovery cycle is unavailable through the public package.')
        raise


def test_reading_unknown_campaign_does_not_create_one(tmp_path):
    root = tmp_path / 'unregistered'
    with pytest.raises((FileNotFoundError, ValueError)):
        cycle_module().inspect(root)
    assert not root.exists()


class IntegerProblem:
    """Signed encodings ±x are equivalent. Repair adds one to the magnitude."""

    name = 'integer-fixture'
    version = 'integer-fixture-v1'
    verifier = 'integer magnitude v1'
    equivalence = 'negation'

    def __init__(self):
        self.repairs = []

    def validate(self, repair, constraints):
        assert repair == {'increment': 1}
        assert set(constraints) == {'minimum'}

    def random_start(self, seed):
        return 0

    def admissible(self, obj, constraints):
        return abs(obj) >= constraints['minimum']

    def repair(self, raw, config, seed):
        assert config == {'increment': 1}
        self.repairs.append(raw)
        return abs(raw) + config['increment']

    def verify(self, obj):
        return dict(valid=True, score=abs(obj), key=str(abs(obj)), object=obj,
                    witness={'magnitude': abs(obj)})


class IntegerPolicy:
    """Distinct actions per parent via a reproducible seed; records numerical inputs."""

    version = 'integer-policy-v1'

    def __init__(self, capture_draw=9):
        self.capture_draw = capture_draw
        self.fits = []
        self.samples = []
        self.updates = []

    def fit(self, task, objects, settings, seed, previous=None):
        self.fits.append(tuple(objects))
        return f'fit-{len(self.fits)}'

    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps,
               constraints, *, zero=False):
        if zero:
            raw = 0
        elif parent is None:
            raw = self.capture_draw
        else:
            raw = 103 + seed % 19
        self.samples.append((checkpoint, parent, radius, seed, zero, raw))
        return raw

    def update(self, task, checkpoint, reference, rows, settings, seed, *, zero_grad=False):
        from copy import deepcopy
        self.updates.append((checkpoint, deepcopy(rows), zero_grad))
        return checkpoint if zero_grad else f'{checkpoint}-update{len(self.updates)}'


def specification(**changes):
    contract = dict(version='v1', task={'name': 'integer-fixture'}, objective='maximize integer magnitude',
                    hard_constraints='finite integer', verifier='integer magnitude v1',
                    equivalence='negation', known_bounds={'upper': 1000}, repair={'increment': 1},
                    constraints={'minimum': 0}, quality_bar=100, capture_score=10, invalid_reward=-1,
                    budget=20000, baseline_trials=160, cheap_trials=8, capture_trials=8,
                    source_tolerance=0., costs=dict(repair_verify=1, verify=1, sample_step=1,
                                                   fit_update=1, nft_update=1))
    contract.update(changes)
    return contract


def example_data():
    return {'train': [{'root': 't1', 'object': 12}, {'root': 't2', 'object': -18}],
            'reference': [{'root': 'r1', 'object': 15}, {'root': 'r2', 'object': 27}]}


FIT = dict(updates=2, batch_size=2, width=8, depth=1, lr=0.001)
CAPTURE = dict(sampler='midpoint', steps=2)
SEARCH = dict(radius=.25, group_size=4, groups=2, iterations=2, lr=.001,
              nft_beta=1., nft_reference_coefficient=.01)


def start(root, *, task=None, policy=None, data=None, **contract_changes):
    from functools import partial
    api = cycle_module()
    task = task if task is not None else IntegerProblem()
    policy = policy if policy is not None else IntegerPolicy()
    api.create(root, specification(**contract_changes), data or example_data(), task=task, policy=policy)
    return partial(api.advance, root, task=task, policy=policy), task, policy


def step(root, advance, phase, settings=None):
    return advance(phase, settings or {}, expected_revision=cycle_module().inspect(root)['revision'])


def test_a_phase_cannot_be_skipped_and_stale_request_cannot_spend_again(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, _ = start(root)
    before = cycle_module().inspect(root)
    with pytest.raises(ValueError):
        advance('search', SEARCH, expected_revision=before['revision'])
    assert cycle_module().inspect(root) == before
    result = step(root, advance, 'baseline')
    assert result['phase'] == 'fit'
    with pytest.raises(ValueError):
        advance('baseline', {}, expected_revision=before['revision'])
    assert cycle_module().inspect(root) == result


def test_equivalent_objects_in_different_splits_are_rejected(tmp_path):
    data = example_data()
    data['reference'][0]['object'] = -data['train'][0]['object']
    with pytest.raises(ValueError):
        start(tmp_path / 'campaign', data=data)


def test_capture_depends_on_repaired_quality_and_controls(tmp_path):
    root = tmp_path / 'campaign'
    advance, task, _ = start(root)
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    assert step(root, advance, 'capture', CAPTURE)['phase'] == 'search'
    # The policy always draws 9 in capture, one below the source threshold.
    assert 9 in task.repairs


def test_equal_zero_field_and_random_start_controls_close_the_gate(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, _ = start(root, policy=IntegerPolicy(capture_draw=0), capture_score=1)
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    phase = step(root, advance, 'capture', CAPTURE)['phase']
    assert phase != 'search'
    with pytest.raises(ValueError):
        step(root, advance, 'search', SEARCH)


def test_single_inadmissible_training_object_blocks_pcfm_before_sampling(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, policy = start(root, constraints={'minimum': 13})
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    try:
        result = step(root, advance, 'capture', {'sampler': 'pcfm', 'steps': 2})
    except ValueError:
        pass
    else:
        assert result['phase'] != 'search'
    assert not policy.samples


def test_cheap_reference_baseline_ends_instance_before_fitting(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, policy = start(root, capture_score=1, quality_bar=1)
    result = step(root, advance, 'baseline')
    assert result['phase'] not in {'fit', 'refit', 'capture', 'search'}
    assert not policy.fits
    with pytest.raises(ValueError):
        step(root, advance, 'fit', FIT)


def test_logged_action_and_reward_belong_to_same_repair_and_group(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, policy = start(root)
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    step(root, advance, 'capture', CAPTURE)
    step(root, advance, 'search', SEARCH)
    assert policy.updates
    assert any(zero_grad for _, _, zero_grad in policy.updates)
    seen_draws = {(parent, seed, raw) for _, parent, _, seed, _, raw in policy.samples}
    group_size = SEARCH['group_size']
    for _, rows, _ in policy.updates:
        assert len(rows) == group_size * SEARCH['groups']
        for start_index in range(0, len(rows), group_size):
            group = rows[start_index:start_index + group_size]
            assert all(row['parent'] == group[0]['parent'] for row in group)
            assert all(row['reward'] == abs(row['raw']) + 1 for row in group)
            assert all(row['repaired'] == row['reward'] for row in group)
            assert all((row['parent'], row['seed'], row['raw']) in seen_draws for row in group)
            assert all(0 <= row['label'] <= 1 for row in group)
            assert sum(row['label'] for row in group) == pytest.approx(group_size / 2)


def test_agency_cannot_replace_the_frozen_repair_or_change_the_budget(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, _ = start(root)
    before = cycle_module().inspect(root)
    with pytest.raises(ValueError):
        step(root, advance, 'baseline', {'repair': {'increment': 100}, 'budget': 10**8})
    assert cycle_module().inspect(root) == before


def test_frozen_search_reuses_its_own_archive_and_only_learners_refit(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, policy = start(root)
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        step(root, advance, phase, settings)
    expect_fit = cycle_module().evidence(root)['arms']['frozen']['checkpoint']
    assert step(root, advance, 'search', SEARCH)['phase'] == 'refit'
    saved = cycle_module().evidence(root)
    trials = SEARCH['iterations'] * SEARCH['groups'] * SEARCH['group_size']
    frozen, sham = saved['arms']['frozen'], saved['arms']['zero_gradient']
    assert frozen['checkpoint'] == sham['checkpoint'] == expect_fit
    assert len(frozen['rows']) == len(sham['rows']) == trials
    assert [(r['seed'], r['parent_key'], r['raw'], r['reward']) for r in frozen['rows']] == [
        (r['seed'], r['parent_key'], r['raw'], r['reward']) for r in sham['rows']]
    assert any(r['parent'] not in {12, -18} for r in frozen['rows'])
    assert all(c['score'] >= 100 and c['cost'] < c['baseline_cost_bound'] for c in saved['certificates'])
    assert saved['certificates']
    assert step(root, advance, 'refit', FIT)['phase'] == 'capture'
    after = cycle_module().evidence(root)
    assert after['arms']['frozen']['checkpoint'] == after['arms']['zero_gradient']['checkpoint'] == expect_fit
    assert len(policy.fits) == 3  # bootstrap once and continue two learning arms
    for rows in policy.fits[1:]:
        assert {12, -18} <= set(rows)
        assert {15, 27}.isdisjoint(rows)
        assert any(obj >= 100 for obj in rows)
    with pytest.raises(ValueError):
        step(root, advance, 'search', SEARCH)  # recapture is mandatory for each grown data version


def test_failed_and_expensive_witnesses_cannot_receive_certificates(tmp_path):
    root = tmp_path / 'campaign'
    advance, _, _ = start(root, baseline_trials=8, cheap_trials=1)
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        step(root, advance, phase, settings)
    saved = cycle_module().evidence(root)
    assert not saved['certificates']
    assert saved['baseline']['right_censored'] and saved['baseline']['cost_bound'] == 8
    assert any(row['valid'] and row['reward'] >= 100 for row in saved['arms']['nft']['rows'])


def test_repeated_group_maxima_and_large_integer_offsets_preserve_bounded_credit():
    from agenticdd.learning import labels
    baseline = 10**60
    for scores in ([0, 0, 2, 2], [0, 1, 2, 3, 5], [2, 2], [0, 1, 1, 1]):
        actual = labels(scores)
        assert labels([s + baseline for s in scores]) == pytest.approx(actual)
        assert all(0 <= x <= 1 for x in actual)
        assert sum(actual) == pytest.approx(len(scores) / 2)
        assert all(x <= y for x, y in zip(actual, actual[1:]))


def test_failed_first_fit_can_be_replaced_before_search_controls_are_frozen(tmp_path):
    class ImprovingBootstrap(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps,
                   constraints, *, zero=False):
            self.capture_draw = 0 if checkpoint == 'fit-1' else 9
            return super().sample(task, checkpoint, parent, radius, seed, sampler, steps,
                                  constraints, zero=zero)

    root = tmp_path / 'campaign'
    advance, _, _ = start(root, policy=ImprovingBootstrap())
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    failed = step(root, advance, 'capture', CAPTURE)
    assert failed['phase'] == 'capture_failed'
    advice = cycle_module().suggest_refit(root, failed['revision'])
    step(root, advance, 'refit', advice['settings'])
    assert step(root, advance, 'capture', advice['capture_settings'])['phase'] == 'search'
    arms = cycle_module().evidence(root)['arms']
    assert len({a['checkpoint'] for a in arms.values()}) == 1
    assert len({a['reference'] for a in arms.values()}) == 1


def test_interrupted_fit_reservation_survives_reopen_and_needs_explicit_recovery(tmp_path):
    class Interrupted(IntegerPolicy):
        def fit(self, task, objects, settings, seed, previous=None):
            raise KeyboardInterrupt('worker lost before writing its checkpoint')

    root = tmp_path / 'campaign'
    advance, task, _ = start(root, policy=Interrupted())
    baseline = step(root, advance, 'baseline')
    with pytest.raises(KeyboardInterrupt):
        step(root, advance, 'fit', FIT)
    pending = cycle_module().inspect(root)
    assert pending['available_actions'] == ['recover']
    assert pending['spent'] == baseline['spent'] + FIT['updates']
    assert not cycle_module().evidence(root)['arms']
    recovered = step(root, advance, 'recover')
    assert recovered['phase'] == 'fit' and recovered['spent'] == pending['spent']
    with pytest.raises(ValueError):
        advance('recover', {}, expected_revision=pending['revision'])
    retry = cycle_module().advance(root, 'fit', FIT, task=task, policy=IntegerPolicy(),
                                   expected_revision=recovered['revision'])
    assert retry['phase'] == 'capture' and retry['spent'] == recovered['spent'] + FIT['updates']


def test_budget_exhaustion_cannot_perform_unfunded_repairs(tmp_path):
    root = tmp_path / 'campaign'
    advance, task, _ = start(root, budget=10)
    before = cycle_module().inspect(root)
    with pytest.raises(ValueError):
        step(root, advance, 'baseline')
    assert not task.repairs
    assert cycle_module().inspect(root) == before


def test_baseline_slower_hit_of_the_same_novel_class_does_not_disqualify_a_witness(tmp_path):
    class SlowBaseline(IntegerProblem):
        def random_start(self, seed):
            return 103 if len(self.repairs) == 149 else 0

    class SingleChild(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps,
                   constraints, *, zero=False):
            if parent is not None:
                return 103
            return super().sample(task, checkpoint, parent, radius, seed, sampler, steps,
                                  constraints, zero=zero)

    root = tmp_path / 'campaign'
    advance, _, _ = start(root, task=SlowBaseline(), policy=SingleChild())
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        step(root, advance, phase, settings)
    state = cycle_module().evidence(root)
    assert state['baseline']['first_novel_quality_trial'] == 150
    assert any(c['key'] == '104' and c['cost'] < 150 for c in state['certificates'])


def test_concurrent_marvin_calls_share_one_reservation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    root = tmp_path / 'campaign'
    advance, task, _ = start(root, baseline_trials=8, cheap_trials=1)
    before = cycle_module().inspect(root)
    barrier = Barrier(2)

    def submit():
        barrier.wait(timeout=3)
        try:
            return advance('baseline', {}, expected_revision=before['revision'])['phase']
        except ValueError:
            return 'rejected'

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(submit) for _ in range(2)]
        assert sorted(job.result(timeout=5) for job in jobs) == ['fit', 'rejected']
    state = cycle_module().inspect(root)
    assert len(task.repairs) == 8 and state['spent'] == before['spent'] + 8


def test_all_invalid_draws_remain_in_gate_denominator(tmp_path):
    class FailureAware(IntegerProblem):
        def verify(self, obj):
            if obj == 10:
                return {'valid': False, 'witness': {'error': 'forbidden integer'}}
            return super().verify(obj)

    root = tmp_path / 'campaign'
    advance, _, _ = start(root, task=FailureAware())
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        last = step(root, advance, phase, settings)
    assert last['phase'] == 'capture_failed'
    assert last['capture']['arms']['nft']['rate'] == 0
    capture = cycle_module().evidence(root)['capture'][-1]
    learned = next(iter(capture['by_policy'].values()))
    assert len(learned['rows']) == 8 and not any(row['valid'] for row in learned['rows'])
    assert sum(learned['diagnostics']['counts']) == 8


def test_exact_score_offsets_do_not_hide_differences_in_capture_diagnostics():
    from agenticdd.learning import distribution

    def compare(offset):
        def rows(scores):
            return [dict(score=offset + s, object=s, valid=True) for s in scores]
        return distribution(rows([3,5,8,11]), rows([1,3,5,8]), IntegerProblem(), offset - 1)

    original = compare(0)
    assert original['histogram_tv'] > 0 and original['mmd_squared'] > 0
    for shifted in (10**18, 10**40):
        changed = compare(shifted)
        assert changed['histogram_tv'] == pytest.approx(original['histogram_tv'])
        assert changed['mmd_squared'] == pytest.approx(original['mmd_squared'])


def test_exact_rational_rewards_go_through_capture_archive_and_cost_certificate(tmp_path):
    from fractions import Fraction

    def as_json(q):
        return q.numerator if q.denominator == 1 else str(q)

    # Nearby rationals beyond double resolution have a strict ordering. In
    # particular B must never be scored as meeting the capture threshold.
    offset = 10**50
    scale = 10**31
    def score(i):
        return Fraction(offset * scale + abs(i), scale)

    class RationalProblem(IntegerProblem):
        def verify(self, obj):
            value = super().verify(obj)
            value['score'] = as_json(score(obj))
            return value

    root = tmp_path / 'campaign'
    advance, _, _ = start(root, task=RationalProblem(), invalid_reward=-1,
                          capture_score=as_json(score(10)), quality_bar=as_json(score(100)))
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        current = step(root, advance, phase, settings)
    assert current['capture']['baseline_rate'] == current['capture']['zero_rate'] == 0
    assert current['capture']['arms']['nft']['rate'] == 1
    saved = cycle_module().evidence(root)
    assert saved['certificates']
    for r in saved['arms']['nft']['rows']:
        assert Fraction(r['reward']) == score(r['repaired'])
    for cert in saved['certificates']:
        assert Fraction(cert['score']) == score(cert['object']) >= score(100)


def test_failed_control_cannot_commit_other_arms_partial_search_rows(tmp_path):
    class BrokenSham(IntegerPolicy):
        def update(self, task, checkpoint, reference, rows, settings, seed, *, zero_grad=False):
            if zero_grad:
                return checkpoint + '-moved'
            return super().update(task, checkpoint, reference, rows, settings, seed, zero_grad=False)

    root = tmp_path / 'campaign'
    advance, _, _ = start(root, policy=BrokenSham())
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        step(root, advance, phase, settings)
    before = cycle_module().evidence(root)
    with pytest.raises(ValueError, match='[Zz]ero-gradient'):
        step(root, advance, 'search', SEARCH)
    after = cycle_module().evidence(root)
    for field in ('phase', 'fits', 'iterations', 'certificates', 'comparison', 'data', 'capture', 'sampler'):
        assert after[field] == before[field]
    charged = after['spent'] - before['spent']
    event = after['history'][-1]
    assert event['outcome'] == 'failed' and charged == event['reserved'] == event['charged'] > 0
    for name, old_arm in before['arms'].items():
        arm = after['arms'][name]
        assert arm['cost'] >= old_arm['cost'] + SEARCH['groups'] * SEARCH['group_size']
        assert {k:v for k,v in arm.items() if k != 'cost'} == {k:v for k,v in old_arm.items() if k != 'cost'}


def test_first_hit_after_batched_generation_pays_for_all_draws_before_any_repair(tmp_path):
    root = tmp_path / 'campaign'
    # 7 units for acquiring data + 4 exact source checks + 2 updates +
    # 2 x 8 x (2 sampling + 1 repair/check) for capture = 61.
    # All four archive proposals already exist before the first repair, so
    # the earliest possible verified radius costs 61 + 8 + 1 = 70.
    advance, _, _ = start(root, source_cost=7, baseline_trials=69, cheap_trials=1)
    for phase, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        step(root, advance, phase, settings)
    state = cycle_module().evidence(root)
    assert state['arms']['nft']['cost'] == 61
    step(root, advance, 'search', dict(SEARCH, iterations=1, groups=1))
    state = cycle_module().evidence(root)
    assert state['arms']['nft']['rows'][0]['reward'] >= 100
    assert state['arms']['nft']['rows'][0]['cost'] == 70
    assert state['baseline']['cost_bound'] == 69 and not state['certificates']


def test_cheap_baseline_returns_unspent_reservation_after_first_hit(tmp_path):
    root = tmp_path / 'campaign'
    advance, task, _ = start(root, capture_score=1, quality_bar=1)
    before = cycle_module().inspect(root)
    after = step(root, advance, 'baseline')
    assert after['phase'] == 'baseline_sufficient'
    assert after['spent'] == before['spent'] + 1 and len(task.repairs) == 1
    assert after['baseline']['first_quality_trial'] == 1


def test_new_contract_version_freezes_parent_and_reverifies_its_own_splits(tmp_path):
    api = cycle_module()
    root = tmp_path / 'campaign'
    advance, task, policy = start(root)
    parent = step(root, advance, 'baseline')
    data = example_data()
    data['train'][0]['object'] = 22
    with pytest.raises(ValueError):
        api.create(tmp_path/'same', specification(), data, task=task, policy=policy, previous_campaign=root)
    revised = tmp_path/'revised'
    api.create(revised, specification(version='v2', quality_bar=110), data, task=task,
               policy=policy, previous_campaign=root)
    child = api.evidence(revised)
    assert api.inspect(root) == parent
    assert child['previous_campaign'] == {k: parent[k] for k in ('contract_hash','data_hash','revision')}
    assert child['phase'] == 'baseline' and child['spent'] == 4
    assert child['data_hash'] != parent['data_hash'] and child['data']['train'][0]['score'] == 22


def test_marvin_can_select_only_an_admissible_registered_pcfm_constraint(tmp_path):
    root = tmp_path/'campaign'
    advance, _, _ = start(root, constraint_options=[{'minimum':0},{'minimum':10},{'minimum':13}])
    step(root, advance, 'baseline')
    before = step(root, advance, 'fit', FIT)
    for excluded in [4,13]:  # unsupported option, and an option excluding one training object
        with pytest.raises(ValueError):
            step(root, advance, 'capture', dict(CAPTURE, sampler='pcfm',constraints={'minimum':excluded}))
        assert cycle_module().inspect(root) == before
    accepted = step(root, advance, 'capture', dict(CAPTURE,sampler='pcfm',constraints={'minimum':10}))
    assert accepted['phase'] == 'search'
    state = cycle_module().evidence(root)
    assert state['sampler']['constraints'] == {'minimum':10} and state['contract']['constraints'] == {'minimum':0}


@pytest.mark.parametrize('tampered', ['raw','reward','cost'])
def test_certificate_replays_repair_recorded_outcome_and_baseline(tmp_path, tampered):
    import json
    import sqlite3

    root=tmp_path/'campaign'
    advance,task,_=start(root)
    for phase,settings in [('baseline',{}),('fit',FIT),('capture',CAPTURE),('search',SEARCH)]:
        step(root,advance,phase,settings)
    api=cycle_module()
    assert api.replay_certificate(root,0,task=task)['verified'] is True
    cert=api.evidence(root)['certificates'][0]
    with sqlite3.connect(root/'discovery.sqlite3') as db:
        for rowid,body in db.execute('SELECT id,body FROM actions WHERE arm=? ORDER BY id',(cert['arm'],)):
            record=json.loads(body)
            if all(cert[k]==record[k] for k in ('iteration','group','occurrence')):
                record[tampered] += 500
                db.execute('UPDATE actions SET body=? WHERE id=?',(json.dumps(record),rowid))
                break
        else:
            pytest.fail('real certificate had no matching archive-parent occurrence')
    with pytest.raises(ValueError):
        api.replay_certificate(root,0,task=task)


def test_certificate_replay_reproduces_baseline_draws_from_their_declared_seeds(tmp_path):
    import json
    import sqlite3

    root=tmp_path/'campaign'
    advance,task,_=start(root)
    for phase,settings in [('baseline',{}),('fit',FIT),('capture',CAPTURE),('search',SEARCH)]:
        step(root,advance,phase,settings)
    api=cycle_module()
    assert api.replay_certificate(root,0,task=task)['verified']
    # Replace the same RNG draw and all its reported consequences coherently;
    # internal score consistency alone would accept a fabricated baseline.
    with sqlite3.connect(root/'discovery.sqlite3') as db:
        state=json.loads(db.execute('SELECT body FROM campaign WHERE id=1').fetchone()[0]);trial=state['baseline']['rows'][0]
        trial['raw']=8
        trial.update(task.verify(task.repair(trial['raw'],state['contract']['repair'],trial['repair_seed'])))
        db.execute('UPDATE campaign SET body=? WHERE id=1',(json.dumps(state),))
    with pytest.raises(ValueError):
        api.replay_certificate(root,0,task=task)


def test_siblings_keep_the_parent_that_generated_their_raw_actions(tmp_path):
    class DecadeProblem(IntegerProblem):
        def verify(self, obj):
            row = super().verify(obj)
            row['key'] = str(abs(obj) // 10)
            return row

    class LocalPolicy(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            if parent is None:
                return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)
            return parent + 1

    root = tmp_path / 'campaign'
    advance, _, policy = start(root, task=DecadeProblem(), policy=LocalPolicy(), data={
        'train': [{'root': 'a', 'object': 12}], 'reference': [{'root': 'b', 'object': 25}]})
    step(root, advance, 'baseline')
    step(root, advance, 'fit', FIT)
    step(root, advance, 'capture', CAPTURE)
    step(root, advance, 'search', dict(SEARCH, iterations=1, groups=2, group_size=3))
    rows = cycle_module().action_page(root, 'nft', 0, 6)['rows']
    assert [r['raw'] for r in rows] == [13] * 3 + [15] * 3
    assert [r['parent'] for r in rows] == [12] * 3 + [14] * 3
    assert all(r['parent_at_draw'] is True and r['parent_score'] == r['parent'] for r in rows)
    # The two parents differ, but every sibling group is tied.
    assert policy.updates == []


def test_preview_matches_the_actual_reservation_and_never_charges(tmp_path):
    root = tmp_path / 'campaign'
    advance, task, policy = start(root)
    api = cycle_module()
    def quote(action, cfg):
        return api.preview(root, action, cfg, task=task, policy=policy, expected_revision=api.inspect(root)['revision'])
    before = api.inspect(root)
    with pytest.raises(ValueError):
        quote('search', SEARCH)
    q = quote('baseline', {})
    assert q['reservation_upper_bound'] == 160 and q['affordable'] is True
    assert task.repairs == [] and api.inspect(root) == before
    step(root, advance, 'baseline')
    assert api.state(root)['history'][-1]['reserved'] == q['reservation_upper_bound']
    q = quote('fit', dict(FIT, updates=100000))
    assert q['reservation_upper_bound'] == 100000 and q['affordable'] is False
    with pytest.raises(ValueError):
        api.preview(root, 'fit', FIT, task=task, policy=policy, expected_revision=before['revision'])
    with pytest.raises(ValueError, match='only'):
        step(root, advance, 'fit', q['settings'])
    assert policy.fits == []
    step(root, advance, 'fit', FIT)
    step(root, advance, 'capture', CAPTURE)
    q = quote('search', SEARCH)
    assert q['controls'] == ['frozen', 'shuffled', 'zero_gradient']
    assert q['settings'] == SEARCH
    step(root, advance, 'search', q['settings'])
    assert api.state(root)['history'][-1]['reserved'] == q['reservation_upper_bound']


def test_forecast_is_durable_before_the_update_and_uses_the_registered_endpoint(tmp_path):
    api = cycle_module()
    root = tmp_path / 'campaign'
    forecast = {'nft_minus_frozen_classes': -1.5, 'rationale': 'Short steps may revisit a repaired class.'}

    class WatchingPolicy(IntegerPolicy):
        def update(self, *args, **kwargs):
            assert api.state(root)['pending']['forecast'] == forecast
            return super().update(*args, **kwargs)

    advance, _, _ = start(root, policy=WatchingPolicy())
    for action, cfg in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        step(root, advance, action, cfg)
    before = api.inspect(root)
    for invalid in [dict(forecast, nft_minus_frozen_classes=True), dict(forecast, rationale='  '),
                    dict(forecast, nft_minus_frozen_classes=float('nan')), {'wrong': 1}]:
        with pytest.raises(ValueError):
            advance('search', SEARCH, expected_revision=before['revision'], forecast=invalid)
    with pytest.raises(ValueError):
        advance('stop', {}, expected_revision=before['revision'], forecast=forecast)
    assert api.inspect(root) == before

    after = advance('search', SEARCH, expected_revision=before['revision'], forecast=forecast)
    row = api.state(root)['history'][-1]
    obs = after['comparison']
    observed = obs['nft_quality_keys'] - obs['frozen_quality_keys']
    assert row['forecast'] == forecast
    assert row['forecast_outcome'] == {
        'common_cost_horizon': obs['common_cost_horizon'], 'observed_nft_minus_frozen_classes': observed,
        'observed_minus_predicted': observed + 1.5}


def test_interrupted_and_failed_search_preserve_unevaluated_forecast(tmp_path):
    api = cycle_module()
    forecast = {'nft_minus_frozen_classes': 0, 'rationale': 'Null prediction.'}
    for fail in (RuntimeError, KeyboardInterrupt):
        class FailingPolicy(IntegerPolicy):
            def update(self, *args, **kwargs):
                raise fail('injected during search')
        root = tmp_path / fail.__name__
        advance, _, _ = start(root, policy=FailingPolicy())
        for action, cfg in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
            step(root, advance, action, cfg)
        with pytest.raises(fail):
            advance('search', SEARCH, expected_revision=api.inspect(root)['revision'], forecast=forecast)
        if fail is KeyboardInterrupt:
            assert api.state(root)['pending']['forecast'] == forecast
            step(root, advance, 'recover')
        row = api.state(root)['history'][-1]
        assert row['outcome'] in ('failed', 'interrupted') and row['forecast'] == forecast
        assert 'forecast_outcome' not in row
