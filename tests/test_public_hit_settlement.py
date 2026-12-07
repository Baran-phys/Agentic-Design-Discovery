"""Public-hit settlement must preserve each method's own witness and cost ledger."""
from contextlib import closing

import pytest

from agenticdd import admission, cycle
from agenticdd.contract import digest, seed_for
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, IntegerProblem, example_data, specification


def contract_for(target=120, **fields):
    return specification(terminal_utility=dict(kind='best_score', arm='nft', target=target,
                         marginal_gain_threshold=0, stop_scope='any_public_hit'),
                         baseline_trials=4, cheap_trials=1, **fields)


def signed_fixture(monkeypatch, task):
    # The wheel signature and subprocess checker have separate integration tests.
    task.admission = {'installation': 'integer-checker'}
    monkeypatch.setattr(admission, 'resolve', lambda contract, receipt: task)
    checked = []

    def independent(spec, site, objects):
        checked.extend(objects)
        return [dict(valid=True, key=str(abs(x)), score=abs(x)) for x in objects]

    monkeypatch.setattr(admission, 'independent_replay', independent)
    return checked


def advance(root, task, policy, action, settings, mode='live'):
    revision = cycle.inspect(root)['revision']
    forecast = None if action == 'recover' else {'expected_gain': 0, 'rationale': 'test the contracted policy'}
    return cycle.advance(root, action, settings, task=task, policy=policy, mode=mode,
                         expected_revision=revision, forecast=forecast)


def test_sealed_source_never_reaches_public_checker_and_training_hit_does(tmp_path, monkeypatch):
    task, policy = IntegerProblem(), IntegerPolicy()
    checked = signed_fixture(monkeypatch, task)
    sealed = cycle.create(tmp_path / 'sealed', contract_for(20), example_data(), task=task, policy=policy)
    assert sealed['phase'] == 'baseline' and checked == []
    root = tmp_path / 'public'
    hit = cycle.create(root, contract_for(16), example_data(), task=task, policy=policy)
    assert checked == [-18]
    assert hit['phase'] == 'target_reached'
    reason = hit['stop_reason']
    assert (reason['stage'], reason['arm'], reason['ledger'], reason['certificate_index']) == (
        'source', 'source', 'campaign', 1)
    assert cycle.replay_certificate(root, 1, task=task)['score'] == 18


def test_any_public_hit_requires_independent_checker_even_in_development(tmp_path):
    with pytest.raises(ValueError, match='signed admission'):
        cycle.create(tmp_path, contract_for(), example_data(), task=IntegerProblem(), policy=IntegerPolicy(),
                     development=True)


class ControlWinner(IntegerPolicy):
    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
        if parent is not None:
            # NFT changes checkpoint after the first iteration. The frozen control keeps its own model.
            if seed == self.second_iteration_seed and checkpoint == 'fit-1':
                return 200
            return 25 + seed % 10
        return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints, zero=zero)


def test_live_control_stop_preserves_designated_utility_and_archive(tmp_path, monkeypatch):
    c = contract_for(comparison_arms=['frozen'])
    task, policy = IntegerProblem(), ControlWinner()
    checked = signed_fixture(monkeypatch, task)
    policy.second_iteration_seed = seed_for(c, 'action', 1, 0, 0)
    cycle.create(tmp_path, c, example_data(), task=task, policy=policy)
    for action, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE), ('search', SEARCH)]:
        summary = advance(tmp_path, task, policy, action, settings)
    assert checked == [201] and summary['phase'] == 'target_reached'
    assert summary['utility'] < 120
    reason = summary['stop_reason']
    assert (reason['ledger'], reason['arm'], reason['stage']) == ('frozen', 'frozen', 'search')
    assert cycle.replay_certificate(tmp_path, reason['certificate_index'], arm='frozen', task=task)['score'] == 201
    assert '201' not in cycle.state(tmp_path)['arms']['nft']['archive']


def test_signed_checker_disagreement_blocks_designated_live_stop(tmp_path, monkeypatch):
    c = contract_for(104)
    task, policy = IntegerProblem(), IntegerPolicy()
    signed_fixture(monkeypatch, task)
    cycle.create(tmp_path, c, example_data(), task=task, policy=policy)
    for action, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        advance(tmp_path, task, policy, action, settings)
    monkeypatch.setattr(admission, 'independent_replay', lambda *args: [{'valid': False}])
    with pytest.raises(ValueError, match='Independent checker'):
        advance(tmp_path, task, policy, 'search', SEARCH)
    state = cycle.evidence(tmp_path)
    assert state['phase'] == 'search' and state['history'][-1]['outcome'] == 'failed'
    assert state['arms']['nft']['rows'] == []
    assert max(r['score'] for r in state['certificates']) == 18


def test_frozen_trial_hit_recovers_original_charge_and_replays_its_receipt(tmp_path, monkeypatch):
    CS = pytest.importorskip('ConfigSpace')
    pytest.importorskip('smac')
    research = dict(space=CS.ConfigurationSpace({'radius': (.1, .5)}).to_serialized_dict(), horizon=3,
                    default_recipe={'radius': .25}, max_live_iterations=2, utility='contract_gain',
                    minimum_valid_fraction=1.)
    c = contract_for(104, research=research)
    task, policy = IntegerProblem(), IntegerPolicy()
    signed_fixture(monkeypatch, task)
    cycle.create(tmp_path, c, example_data(), task=task, policy=policy)
    for action, settings in [('baseline', {}), ('fit', FIT), ('capture', CAPTURE)]:
        advance(tmp_path, task, policy, action, settings)
    before = cycle.state(tmp_path)
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise KeyboardInterrupt
        m.setattr(admission, 'independent_replay', interrupt)
        with pytest.raises(KeyboardInterrupt):
            advance(tmp_path, task, policy, 'search', {'radius': .25}, 'snapshot')
    pending = cycle.state(tmp_path)['pending']
    summary = advance(tmp_path, task, policy, 'recover', {})
    state = cycle.state(tmp_path)
    reason, event = summary['stop_reason'], state['history'][-1]
    assert event['recovered'] and event['id'] == pending['id'] and state['pending'] is None
    assert state['spent'] - before['spent'] == event['charged'] == event['result']['cost'] + c['costs']['verify']
    assert state['arms'] == before['arms'] and state['certificates'] == before['certificates']
    assert (reason['ledger'], reason['arm'], reason['stage']) == ('snapshot', 'snapshot', 'snapshot')
    report = cycle.replay_certificate(tmp_path, reason['certificate_index'], arm='snapshot', task=task)
    assert report['verified'] and report['score'] >= 104
    assert report['snapshot_hash'] == event['context']['snapshot_hash']
    with pytest.raises(ValueError):
        advance(tmp_path, task, policy, 'recover', {})
    assert cycle.inspect(tmp_path) == summary
    with closing(cycle._db(tmp_path)) as db:
        state = cycle._load(db)
        state['history'][-1]['result']['receipts'][report['offset']]['raw'] += 3
        cycle._save(db, state)
    with pytest.raises(ValueError):
        cycle.replay_certificate(tmp_path, reason['certificate_index'], arm='snapshot', task=task)


def test_continuing_optimizer_can_close_from_its_own_public_training_draw(tmp_path, monkeypatch):
    pytest.importorskip('nevergrad')
    plan = dict(train=1, reference=1, seed=17, evaluations_per_root=1, max_evaluations=3, optimizer='OnePlusOne')
    c = contract_for(100, source_plan=plan)
    train = 'nevergrad:train:' + digest([c['task'], IntegerProblem.version, plan['seed'], 'train', 0])
    reference = 'nevergrad:reference:' + digest([c['task'], IntegerProblem.version, plan['seed'], 'reference', 0])

    class OptimizerTask(IntegerProblem):
        def nevergrad_space(self, ng, root_seed):
            return ng.p.Scalar(init=0.), round

        def repair(self, raw, config, seed):
            if seed == seed_for(plan, train, 'repair', 1):
                return 180
            if seed == seed_for(plan, reference, 'repair', 0):
                return 290
            return 2

    task, policy = OptimizerTask(), IntegerPolicy()
    checked = signed_fixture(monkeypatch, task)
    initial = cycle.create(tmp_path, c, None, task=task, policy=policy)
    assert initial['phase'] == 'baseline' and checked == []
    summary = advance(tmp_path, task, policy, 'baseline', {})
    state = cycle.state(tmp_path)
    assert checked == [180] and summary['phase'] == 'target_reached' and summary['utility'] == 2
    reason = summary['stop_reason']
    assert (reason['ledger'], reason['arm'], reason['stage']) == ('nevergrad', 'nevergrad', 'nevergrad')
    public = cycle.inspect(tmp_path, include_report_certificate=True)['report_certificate']
    assert (public['ledger'], public['certificate_index'], public['score'], public['object']) == (
        reason['ledger'], reason['certificate_index'], 180, 180)
    report = cycle.replay_certificate(tmp_path, reason['certificate_index'], arm='nevergrad', task=task)
    assert report['score'] == 180 and report['verified']
    event = state['history'][-1]
    assert event['charged'] == event['flow_charge'] + event['nevergrad_charge'] + c['costs']['verify']


def test_terminal_checker_must_return_a_boolean_validity_and_exact_score(tmp_path, monkeypatch):
    task = IntegerProblem()
    signed_fixture(monkeypatch, task)
    # A numerical one cannot authenticate a boolean validity verdict.
    monkeypatch.setattr(admission, 'independent_replay',
                        lambda spec, site, objs: [dict(valid=1, key=str(abs(x)), score=abs(x)) for x in objs])
    with pytest.raises(ValueError, match='Independent checker'):
        cycle.create(tmp_path, contract_for(16), example_data(), task=task, policy=IntegerPolicy())


def test_generated_target_records_first_real_optimizer_draw_even_if_same_class_later_improves(tmp_path, monkeypatch):
    pytest.importorskip('nevergrad')
    plan = dict(train=1, reference=1, seed=17, evaluations_per_root=3, max_evaluations=6, optimizer='OnePlusOne')
    c = contract_for(100, source_plan=plan)
    train = 'nevergrad:train:' + digest([c['task'], IntegerProblem.version, plan['seed'], 'train', 0])
    scores = {seed_for(plan, train, 'repair', i): score for i, score in enumerate([8, 130, 140])}

    class SameClass(IntegerProblem):
        def nevergrad_space(self, ng, root_seed):
            return ng.p.Scalar(init=0.), round

        def repair(self, raw, config, seed):
            return scores.get(seed, 999)

        def verify(self, obj):
            row = super().verify(obj)
            if obj in (130, 140):
                row['key'] = 'one-class'
            return row

    task, policy = SameClass(), IntegerPolicy()
    signed_fixture(monkeypatch, task)
    monkeypatch.setattr(admission, 'independent_replay', lambda spec, site, objs: [
        dict(valid=True, key='one-class' if x in (130, 140) else str(x), score=x) for x in objs])
    result = cycle.create(tmp_path, c, None, task=task, policy=policy)
    reason = result['stop_reason']
    assert (reason['stage'], reason['arm'], reason['verified_score']) == ('acquisition', 'nevergrad_source', 130)
    witness = cycle.replay_certificate(tmp_path, reason['certificate_index'], arm=reason['ledger'], task=task)
    assert (witness['root'], witness['step'], witness['repair_seed']) == (train, 1, seed_for(plan, train, 'repair', 1))
    with closing(cycle._db(tmp_path)) as db:
        state = cycle._load(db)
        state['certificates'][reason['certificate_index']]['step'] = 2
        cycle._save(db, state)
    with pytest.raises(ValueError, match='attribution'):
        cycle.replay_certificate(tmp_path, reason['certificate_index'], task=task)


@pytest.mark.parametrize('boundary', ['unreserved', 'pending', 'pending_failure', 'settled'])
def test_public_only_recovery_identifies_whether_bound_numerical_stage_was_rerun(tmp_path, monkeypatch, boundary):
    import json
    from agenticdd import cli
    from agenticdd.llm import host

    task, policy = IntegerProblem(), IntegerPolicy()
    signed_fixture(monkeypatch, task)
    cycle.create(tmp_path, contract_for(), example_data(), task=task, policy=policy)
    cli.attach(tmp_path, 'known-answer-qualification', None, 4)
    monkeypatch.setattr(cli, '_runtime', lambda path: (task, policy))
    session = tmp_path / 'host'
    request = host.request_turn(session)
    call = dict(id='paid', name='advance_discovery', arguments=dict(
        action='baseline', expected_revision=0, settings={}, mode='live',
        forecast={'expected_gain': 0, 'rationale': 'Check durable numerical recovery.'}))
    with monkeypatch.context() as m:
        if boundary.startswith('pending'):
            def interrupt(*args):
                raise KeyboardInterrupt
            m.setattr(cycle, '_execute', interrupt)

        def worker(**arguments):
            if boundary != 'unreserved':
                cli.handlers(tmp_path)['advance_discovery'](**arguments)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            host.submit_turn(session, request_id=request['request_id'], response=dict(content='', tool_calls=[call]),
                             handlers={'advance_discovery': worker})
    if boundary == 'pending_failure':
        def fail(*args):
            raise ValueError('fixture worker failure on retry')
        monkeypatch.setattr(cycle, '_execute', fail)
    cli.recover_campaign(tmp_path, cycle.inspect(tmp_path)['revision'])
    recovered = json.loads(host.request_turn(session)['messages'][-1]['content'])
    assert recovered['executed_again'] is boundary.startswith('pending')
    if boundary == 'pending_failure':
        assert recovered['recorded_stage']['outcome'] == 'failed' and recovered['recorded_stage']['recovered']
    state = cycle.state(tmp_path)
    assert len(state['history']) == (1 if boundary == 'unreserved' else 2) and state['pending'] is None
    if boundary != 'unreserved':
        assert state['spent'] == state['source_charge'] + state['history'][-1]['charged']
