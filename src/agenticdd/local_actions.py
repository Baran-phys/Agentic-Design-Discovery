"""Signed choices of parent-conditioned move, repair settings and per-draw tariff."""
from copy import deepcopy

from agenticdd.contract import integer, keys


def option(contract, name):
    if name == 'default':
        return {'move': 'flow', 'repair': contract['repair'], 'cost': contract['costs']['repair_verify']}
    menu = contract.get('local_actions', {})
    if not isinstance(name, str) or name not in menu:
        raise ValueError('Unknown contract local action')
    return menu[name]


def validate(contract, task):
    if 'local_actions' not in contract:
        return
    if 'target' not in contract.get('terminal_utility', {}):
        raise ValueError('Local actions require an explicit campaign target')
    menu = contract['local_actions']
    if not isinstance(menu, dict) or not menu or 'default' in menu:
        raise ValueError('Declare a local action menu with distinct names other than default')
    moves = getattr(task, 'local_moves', {})
    for name, spec in menu.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Give each local action a nonempty name')
        keys(spec, {'move', 'repair', 'cost'})
        move = spec['move']
        if not isinstance(move, str) or (move != 'flow' and not callable(moves.get(move))):
            raise ValueError('Unknown package move in local action')
        if not isinstance(spec['repair'], dict):
            raise ValueError('Local action repair settings must be an object')
        integer(spec['cost'], 'local action tariff', 1)
        task.validate(spec['repair'], contract['constraints'])


def prepare(task, contract, parent, raw, seed, name):
    """Apply the approved move to a copy; the original FlowTTD action remains the training sample."""
    spec = option(contract, name)
    moved = deepcopy(raw)
    if spec['move'] != 'flow':
        if parent is None:
            raise ValueError('A package local move requires a verified parent')
        moved = task.local_moves[spec['move']](deepcopy(parent), moved, seed)
    return moved, deepcopy(spec['repair'])
