"""Installed task registration, direct instance binding and source constraints."""
from importlib import metadata

import pytest

from agenticdd import problems


GROUP = 'agenticdd.discovery_tasks'


def test_installed_adapter_factory_can_be_reopened(tmp_path, monkeypatch):
    info = tmp_path / 'orbit_example-1.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: orbit-example\nVersion: 1\n')
    (info / 'entry_points.txt').write_text(f'[{GROUP}]\norbit-example = orbit_test_module:make\n')
    (tmp_path / 'orbit_test_module.py').write_text(
        'class Task:\n'
        '    __slots__ = ()\n'
        '    name = "orbit-example"\n'
        '    version = "math-v1"\n'
        'def make(spec):\n'
        '    return Task()\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = {'name': 'orbit-example', 'dimension': 3}
    task = problems.get_task(spec)
    spec['dimension'] = 7
    assert task.version == 'math-v1'
    assert problems.task_specification(task) == {'name': 'orbit-example', 'dimension': 3}
    assert problems.task_specification(problems.get_task(spec))['dimension'] == 7
    with pytest.raises(ValueError):
        problems.get_task({'name': 'orbit_test_module:make'})


def test_duplicate_entry_points_fail_before_loading(monkeypatch):
    a = metadata.EntryPoint('collision', 'missing_module:factory', GROUP)
    monkeypatch.setattr(metadata, 'entry_points', lambda: {GROUP: [a, a]})
    with pytest.raises(ValueError, match='[Aa]mbiguous|[Dd]uplicate'):
        problems.get_task({'name': 'collision'})
    with pytest.raises(ValueError, match='[Aa]mbiguous|[Dd]uplicate'):
        problems.register_task('collision', lambda spec: None)
    builtin = metadata.EntryPoint('unit-cube-packing', 'missing_module:factory', GROUP)
    class Listing:
        def select(self, *, group):
            return [builtin] if group == GROUP else []
    monkeypatch.setattr(metadata, 'entry_points', lambda: Listing())
    with pytest.raises(ValueError, match='[Aa]mbiguous|[Dd]uplicate'):
        problems.get_task({'name': 'unit-cube-packing'})


def test_cannot_substitute_different_packing_size_in_programmatic_create(tmp_path):
    from agenticdd.cycle import create
    from agenticdd.policy import FlowPolicy
    contract = problems.example_contract('cube21')
    task = problems.UnitCubePacking(dict(contract['task'], count=2))
    data = problems.generate_data(task, contract['repair'], train=2, reference=2, seed=9)
    with pytest.raises(ValueError, match='[Ss]pecification|[Pp]arameter|contract task'):
        create(tmp_path/'campaign', contract, data, task=task, policy=FlowPolicy())


def test_source_checks_provided_constraints_for_every_example():
    task = problems.get_task(dict(name='unit-cube-packing', count=2, dimension=2,
                                  equivalence='cube-isometries-and-relabeling'))
    repair = {'steps': 2, 'step_size': .02}
    constraint = {'min_radius_ticks': 100000000}
    data = problems.generate_data(task, repair, train=4, reference=4, seed=4, constraints=constraint)
    assert all(task.admissible(row['object'], constraint) for pop in data.values() for row in pop)
    with pytest.raises(ValueError, match='orbit|constraint'):
        problems.generate_data(task, repair, train=1, reference=1, seed=4,
                               constraints={'min_radius_ticks': 500000000})


def test_active_campaign_rechecks_task_size_and_implementation_version(tmp_path):
    from agenticdd.cycle import advance, create, inspect
    from agenticdd.policy import FlowPolicy
    contract = problems.example_contract('sign-determinant')
    contract.update(baseline_trials=1, cheap_trials=1)
    task = problems.get_task(contract['task'])
    policy = FlowPolicy()
    data = problems.generate_data(task, contract['repair'], train=2, reference=2, seed=10)
    root = tmp_path / 'campaign'
    create(root, contract, data, task=task, policy=policy)
    changed = problems.SignDeterminant(dict(contract['task'], order=2))
    with pytest.raises(ValueError, match='[Ss]pecification|[Pp]arameter|contract task'):
        advance(root, 'baseline', {}, task=changed, policy=policy, expected_revision=0)
    task.version = 'unexpected-version'
    with pytest.raises(ValueError, match='version'):
        advance(root, 'baseline', {}, task=task, policy=policy, expected_revision=0)
    assert inspect(root)['revision'] == 0
