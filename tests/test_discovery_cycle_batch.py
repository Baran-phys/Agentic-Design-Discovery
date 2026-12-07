"""Seedwise reproducibility and pre-spend validation for the registered backend."""

import pytest
import torch

from agenticdd.policy import FlowPolicy
from agenticdd.problems import get_task


RECIPE = dict(updates=2, width=8, depth=1, batch_size=2, lr=.001)


@pytest.fixture(params=['ordered', 'set'])
def fitted(request):
    if request.param == 'ordered':
        task = get_task(dict(name='sign-determinant', order=2, equivalence='labelled'))
        parent = {'matrix': [[1, -1], [1, 1]]}
    else:
        task = get_task(dict(name='unit-cube-packing', dimension=2, count=2, equivalence='relabeling'))
        parent = {'centers_ticks': [[180000000, 500000000], [810000000, 510000000]]}
    policy = FlowPolicy()
    model = policy.fit(task, [parent], RECIPE, 17)
    return task, parent, policy, model


def test_shared_parent_midpoint_batch_preserves_seed_order_and_single_draw(fitted):
    task, parent, policy, model = fitted
    seeds = [23, 7, 136, 23]
    result = policy.sample_many(task, model, parent, .3, seeds, 'midpoint', 2, {})
    singles = [policy.sample(task, model, parent, .3, s, 'midpoint', 2, {}) for s in seeds]
    assert result == singles and result[0] == result[-1] and result[0] != result[1]
    assert policy.sample_many(task, model, parent, .3, list(reversed(seeds)), 'midpoint', 2, {}) == result[::-1]


def test_from_prior_zero_and_projected_batches_preserve_controls(fitted):
    task, _, policy, model = fitted
    seeds = [23, 136, 7]
    result = policy.sample_many(task, model, None, 1., seeds, 'midpoint', 2, {}, zero=True)
    assert result == [task.prior(s) for s in seeds]
    for zero in (True, False):
        results = policy.sample_many(task, model, None, 1., seeds, 'pcfm', 2, {}, zero=zero)
        assert results == [policy.sample(task, model, None, 1., s, 'pcfm', 2, {}, zero=zero) for s in seeds]


def test_preflight_validates_architecture_and_reward_recipe_without_training(fitted):
    task, _, policy, model = fitted
    policy.preflight(task, 'fit', RECIPE)
    policy.preflight(task, 'refit', RECIPE, previous=model)
    with pytest.raises(ValueError):
        policy.preflight(task, 'refit', dict(RECIPE, width=16), previous=model)
    if task.symmetry == 'ordered':
        with pytest.raises(ValueError):
            policy.preflight(task, 'fit', dict(RECIPE, heads=3))
    with pytest.raises(ValueError):
        policy.preflight(task, 'search', dict(lr=.1, nft_beta=0, nft_reference_coefficient=.01), previous=model, reference=model)
    with pytest.raises(ValueError):
        policy.preflight(task, 'capture', dict(steps=4097, sampler='midpoint'))


def test_midpoint_collects_seventeen_proposals_with_two_minibatches(fitted):
    task, parent, policy, model = fitted
    calls = []
    def record(module, inputs, output):
        calls.append(inputs[1].shape[0])
    handle = policy._read(task, model)[0].register_forward_hook(record)
    try:
        result = policy.sample_many(task, model, parent, .4, range(17), 'midpoint', 3, {})
    finally:
        handle.remove()
    assert len(result) == 17 and calls == [16] * (2 * 3 * 2)


def test_exact_fractional_score_offset_leaves_registered_label_update_unchanged(fitted):
    from fractions import Fraction
    task, parent, policy, model = fitted
    seeds = [8, 24]
    draws = policy.sample_many(task, model, parent, .4, seeds, 'midpoint', 2, {})
    rows = [dict(parent=parent, raw=draw, radius=.4, label=i, reward=str(Fraction(i+1, 3)))
            for i, draw in enumerate(draws)]
    shifted = [dict(r, reward=str(10**400 + Fraction(r['reward']))) for r in rows]
    opts = dict(lr=.001, nft_beta=1., nft_reference_coefficient=.01)
    assert policy.update(task, model, model, rows, opts, 115) == policy.update(task, model, model, shifted, opts, 115)
