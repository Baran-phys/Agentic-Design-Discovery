"""Restart the public campaign creator on either side of a source-result ledger write."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agenticdd.problems import example_contract


@pytest.mark.parametrize('point', ['reserved', 'observed', 'registration', 'exhausted'])
def test_default_source_restart_preserves_the_optimizer_stream_and_single_charge(tmp_path, point):
    pytest.importorskip('nevergrad')
    contract = example_contract('sign-determinant')
    contract.update(terminal_utility=dict(kind='best_score', target=1000, arm='nft', marginal_gain_threshold=0),
                    source_plan=dict(train=1, reference=1, evaluations_per_root=3, max_evaluations=12,
                                     optimizer='OnePlusOne', seed=17))
    if point == 'reserved':
        contract['terminal_utility']['kind'] = 'new_classes'
        contract.update(capture_score=0, quality_bar=0, invalid_reward=-1, baseline_trials=16, cheap_trials=1)
    if point == 'exhausted':
        contract['source_plan'].update(evaluations_per_root=1, max_evaluations=2)
    path, root = tmp_path / 'contract.json', tmp_path / 'run'
    path.write_text(json.dumps(contract))
    script = '''
import os, sys
from agenticdd import simulators
from agenticdd.__main__ import main
if sys.argv[3] in ('reserved', 'exhausted'):
    save = simulators._save
    def fail(path, value):
        save(path, value)
        interrupt_call = 1 if sys.argv[3] == 'exhausted' else 2
        if path.name == 'source.json' and value.get('evaluations') == interrupt_call and 'pending' in value:
            os._exit(73)
    simulators._save = fail
elif sys.argv[3] == 'registration':
    from agenticdd import stages
    stages.bind_data = lambda *args: os._exit(73)
else:
    build = simulators.solver_for
    def with_fault(*args):
        solver, decode = build(*args)
        tell = solver.tell
        def fail(candidate, loss):
            if solver.num_ask == 2:
                os._exit(73)
            return tell(candidate, loss)
        solver.tell = fail
        return solver, decode
    simulators.solver_for = with_fault
main(['discovery','create',sys.argv[1],sys.argv[2],'--development'])
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[1] / 'src'),
                                                        os.environ.get('PYTHONPATH', ''))))
    first = subprocess.run([sys.executable, '-c', script, str(root), str(path), point], env=env, capture_output=True)
    assert first.returncode == 73, first.stderr
    directory = root / 'nevergrad-source'
    entries = directory / 'evaluations.jsonl'
    prefix = entries.read_bytes()
    interrupted = json.loads((directory / 'source.json').read_text())
    if point == 'registration':
        assert interrupted['status'] == 'complete' and (root / 'discovery.sqlite3').exists()
    else:
        observed_count = {'reserved': 1, 'observed': 2, 'exhausted': 0}[point]
        assert len(prefix.splitlines()) == observed_count
        pending = interrupted['pending']
    cli = [sys.executable, '-m', 'agenticdd', 'discovery', 'create', str(root), str(path), '--development']
    result = subprocess.run(cli, env=env, capture_output=True)
    final = json.loads((directory / 'source.json').read_text())
    rows = [json.loads(line) for line in entries.read_text().splitlines()]
    if point == 'exhausted':
        assert result.returncode == 1 and b'budget exhausted' in result.stderr.lower()
        assert final['status'] == 'failed' and final['evaluations'] == len(rows) == 2
        assert final['source_cost'] == 2 * contract['costs']['repair_verify']
        assert rows[0]['disposition'] == 'interrupted' and rows[0].get('witness') is None
        assert not (root / 'discovery.sqlite3').exists()
        return
    assert result.returncode == 0, result.stderr
    assert entries.read_bytes().startswith(prefix)
    assert final['evaluations'] == len(rows) <= contract['source_plan']['max_evaluations']
    assert final['source_cost'] == len(rows) * contract['costs']['repair_verify']
    assert len({(r['root'],r['step']) for r in rows}) == len(rows)
    if point == 'registration':
        assert interrupted == final and prefix == entries.read_bytes()
    else:
        assert rows[1]['root'] == pending['root'] and rows[1]['step'] == pending['step']
    if point == 'reserved':
        assert rows[1]['disposition'] == 'interrupted' and not rows[1]['admissible']
        assert rows[1].get('witness') is None
    train = final['continuation_roots'][0]
    if point == 'reserved':
        assert train['prefix'][1] == dict(raw=pending['raw'], loss=rows[1]['loss'], disposition='interrupted')
    import nevergrad as ng
    from agenticdd.problems import get_task
    task = get_task(contract['task'])
    parameter, decode = task.nevergrad_space(ng, train['root_seed'])
    parameter.random_state.seed(train['optimizer_seed'])
    solver = ng.optimizers.OnePlusOne(parametrization=parameter, budget=final['train_solver_budget'], num_workers=1)
    for row in [r for r in rows if r['root'] == train['root']]:
        candidate = solver.ask()
        assert decode(candidate.value) == row['raw']
        solver.tell(candidate, row['loss'])
    assert json.loads(result.stdout)['nevergrad_comparison']['draws'] == 0
    if point == 'reserved':
        from agenticdd import cycle
        from agenticdd.__main__ import main
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()):
            main(['discovery', 'step', str(root), 'baseline', '--revision', '0'])
        certificates = cycle.evidence(root)['nevergrad']['certificates']
        index = next(i for i, cert in enumerate(certificates) if cert['stage'] == 'nevergrad')
        verified = StringIO()
        with redirect_stdout(verified):
            main(['discovery','verify', str(root), str(index), '--arm','nevergrad'])
        assert json.loads(verified.getvalue())['verified']
