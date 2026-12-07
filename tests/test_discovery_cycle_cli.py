"""Exercise the normal v2 Marvin interface and its restricted action set."""

import json
from pathlib import Path

import pytest

from agenticdd.__main__ import main


@pytest.mark.parametrize('canonical', [False, True])
def test_external_marvin_cannot_reconfigure_contract_or_skip_baseline(tmp_path, capsys, canonical):
    def cli(*args):
        prefix = [] if canonical and args[0] in ('inspect', 'request', 'respond') else ['discovery']
        main([*prefix, *map(str, args)])
        return json.loads(capsys.readouterr().out)

    files = cli('example', 'sign-determinant', tmp_path / 'inputs', '--train', 2, '--reference', 2)
    contract_file = Path(files['contract'])
    contract = json.loads(contract_file.read_text())
    contract.update(baseline_trials=3, cheap_trials=1, capture_trials=2)
    contract_file.write_text(json.dumps(contract))
    root = tmp_path / 'campaign'
    if canonical:
        main(['create', str(root), '--contract', str(contract_file), '--data', files['data'],
              '--model', 'test-external-marvin', '--max-steps', '5'])
        capsys.readouterr()
        state = cli('inspect', root)
    else:
        state = cli('create', root, contract_file, files['data'])
        cli('attach', root, '--model', 'test-external-marvin', '--max-steps', 5)

    def marvin_call(action, revision):
        request = cli('request', root)
        declared = {tool['name'] for tool in request['tools']}
        assert declared == {'inspect_discovery', 'advance_discovery', 'read_discovery_evidence',
                            'preview_discovery', 'diagnose_discovery', 'suggest_capture_refit'}
        packet = {'request_id': request['request_id'], 'response': {'content': '', 'tool_calls': [
            {'id': 'action', 'name': 'advance_discovery', 'arguments': {'action': action,
             'expected_revision': revision, 'settings': {}}}]}}
        file = tmp_path / 'external-response.json'
        file.write_text(json.dumps(packet))
        return cli('respond', root, file)

    marvin_call('search', state['revision'])
    assert cli('inspect', root) == state
    marvin_call('baseline', state['revision'])
    observed = cli('inspect', root)
    assert observed['revision'] > state['revision'] and observed['spent'] > state['spent']
    assert len(cli('evidence', root)['baseline']['rows']) == 3


def test_operator_and_model_can_preview_without_a_numerical_stage(tmp_path, capsys):
    def cli(*args):
        main(['discovery', *map(str, args)])
        return json.loads(capsys.readouterr().out)

    files = cli('example', 'sign-determinant', tmp_path / 'inputs', '--train', 2, '--reference', 2)
    root = tmp_path / 'run'
    state = cli('create', root, files['contract'], files['data'])
    q = cli('preview', root, 'baseline', '--revision', state['revision'])
    assert q['affordable'] and q['reservation_upper_bound'] > 0
    cli('attach', root, '--model', 'test-external-marvin', '--max-steps', 4)
    request = cli('request', root)
    tool = next(t for t in request['tools'] if t['name'] == 'preview_discovery')
    assert set(tool['input_schema']['required']) == {'action', 'settings', 'expected_revision'}
    response = {'request_id': request['request_id'], 'response': {'content': '', 'tool_calls': [
        {'id': 'probe', 'name': 'preview_discovery',
         'arguments': {'action': 'baseline', 'settings': {}, 'expected_revision': state['revision']}}]}}
    packet = tmp_path / 'reply.json'
    packet.write_text(json.dumps(response))
    cli('respond', root, packet)
    request = cli('request', root)
    assert 'reservation_upper_bound' in json.dumps(request['messages'])
    assert cli('inspect', root) == state


def sign_problem_probe(root):
    """Functional, single-witness positive control through the normal numerical CLI."""
    from contextlib import redirect_stdout
    from io import StringIO
    from agenticdd.problems import example_contract, get_task

    def cli(*args):
        output = StringIO()
        with redirect_stdout(output):
            main(['discovery', *map(str, args)])
        return json.loads(output.getvalue())

    proto = example_contract('sign-determinant')
    spec = {'name': 'sign-determinant', 'order': 2, 'equivalence': 'labelled'}
    problem = get_task(spec)
    contract = dict(proto, task=spec, verifier=problem.verifier, equivalence=problem.equivalence,
                    known_bounds={'upper_score': 2}, objective='absolute two by two determinant',
                    hard_constraints='four sign entries', repair={'steps': 0}, capture_score=2,
                    quality_bar=2, seed=1, baseline_trials=128, cheap_trials=1,
                    capture_trials=64, source_tolerance=0., budget=10**6)
    # Seed 1 is the first nonnegative seed for which the one-trial cheap baseline
    # does not already solve order two. This tests the admitted control path.
    data = {'train': [{'root': 'labelled-H', 'object': {'matrix': [[1,1],[1,-1]]}}],
            'reference': [{'root': 'labelled-J', 'object': {'matrix': [[1,1],[-1,1]]}}]}
    root.mkdir(exist_ok=True)
    for key, value in [('contract', contract), ('data', data)]:
        (root / f'{key}.json').write_text(json.dumps(value))
    campaign = root / 'state'
    current = cli('create', campaign, root/'contract.json', root/'data.json')
    controls = [('baseline', {}), ('fit', {'updates':128, 'batch_size':32, 'lr':.003,
                                          'width':32,'depth':2}),
                ('capture', {'sampler':'midpoint','steps':8})]
    for name, settings in controls:
        current = cli('step', campaign, name, '--settings', json.dumps(settings),
                      '--revision', current['revision'])
    while current['phase'] == 'capture_failed':
        retry = cli('suggest-refit', campaign, '--revision', current['revision'])
        assert 'settings' in retry, retry
        current = cli('step', campaign, 'refit', '--settings', json.dumps(retry['settings']), '--revision', current['revision'])
        current = cli('step', campaign, 'capture', '--settings', json.dumps(retry['capture_settings']), '--revision', current['revision'])
    assert current['phase'] == 'search', current['capture']
    settings = {'groups': 2, 'group_size': 4, 'iterations': 2, 'radius': .65,
                'lr': .001, 'nft_beta': 1., 'nft_reference_coefficient': .1}
    expected = {'nft_minus_frozen_classes': 1.5, 'rationale': 'The learned flow could favor new sign patterns.'}
    finished = cli('step', campaign, 'search', '--settings', json.dumps(settings), '--revision', current['revision'],
                   '--forecast', json.dumps(expected))
    assert finished['latest_search_forecast']['forecast'] == expected
    observed = finished['comparison']['nft_quality_keys'] - finished['comparison']['frozen_quality_keys']
    assert finished['latest_search_forecast']['forecast_outcome']['observed_minus_predicted'] == observed - 1.5
    return cli('evidence', campaign)


def test_real_cfm_repair_capture_and_controlled_search_in_public_cli(tmp_path):
    saved = sign_problem_probe(tmp_path / 'exact-determinant')
    capture = saved['capture'][-1]
    assert capture['source_rate'] == 1 and all(capture['passes'].values())
    frozen, trained = saved['arms']['frozen'], saved['arms']['nft']
    assert frozen['checkpoint'] == frozen['reference'] and frozen['updates'] == 0
    mixed_collections = set()
    for iteration in range(2):
        for group in range(2):
            rewards = {r['reward'] for r in trained['rows'] if (r['iteration'], r['group']) == (iteration, group)}
            if len(rewards) > 1:
                mixed_collections.add(iteration)
    assert trained['updates'] == len(mixed_collections)
    assert (trained['checkpoint'] != trained['reference']) == bool(mixed_collections)
    for name, arm in saved['arms'].items():
        assert len(arm['rows']) == 16
        for row in arm['rows']:
            signs = [[1 if coordinate >= 0 else -1 for coordinate in vector] for vector in row['raw']]
            assert signs == row['repaired']['matrix']
            (a,b), (c,d) = signs
            assert row['reward'] == abs(a*d-b*c)
