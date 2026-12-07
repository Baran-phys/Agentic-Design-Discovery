"""Numerical regression tests for sampling and the explicit NFT supervision path."""

import inspect

import pytest
import torch

from agenticdd.flow.nft import nft_objective


def test_exact_soft_labels_reach_the_reflected_nft_loss_without_recentering():
    # Equal rewards would give all-neutral labels in the old batch fallback.
    # The supplied labels instead give opposite gradients for the first two
    # otherwise identical samples and exactly zero for the last two.
    assert 'soft_labels' in inspect.signature(nft_objective).parameters
    prediction = torch.zeros(4, 1, 1, requires_grad=True)
    observed = torch.ones_like(prediction)
    frozen = torch.zeros_like(prediction)
    labels = torch.tensor([1., 0., .5, .5])
    loss, stats = nft_objective(prediction, frozen, frozen, frozen, observed,
                                torch.full((4,), .5), torch.zeros(4),
                                {'nft_beta': 1., 'nft_reference_coefficient': 0.},
                                soft_labels=labels)
    (grad,) = torch.autograd.grad(loss, (prediction,))
    grad = grad.flatten()
    assert grad[0] != 0
    torch.testing.assert_close(grad[1], -grad[0])
    torch.testing.assert_close(grad[2:], torch.zeros_like(grad[2:]), rtol=0, atol=0)
    assert stats['nft_label_mean'] == pytest.approx(.5)


def integrate_policy(*args, **kwargs):
    try:
        from agenticdd.policy import integrate
    except ModuleNotFoundError as e:
        if e.name in {'agenticdd', 'agenticdd.policy'}:
            pytest.fail('The shared midpoint/PCFM flow integrator is missing.')
        raise
    return integrate(*args, **kwargs)


def test_midpoint_advects_only_over_the_selected_partial_noise_interval():
    prior = torch.tensor([[.8, .4]], dtype=torch.float64)
    times = []

    def velocity(t, state):
        times.append(t)
        return torch.full_like(state, t)

    result = integrate_policy(prior, .4, velocity, 'midpoint', 5, None)
    # Reverse-time integral of v(t)=t from 0.4 to 0 is -0.08.
    torch.testing.assert_close(result, prior - .08, atol=1e-8, rtol=0)
    assert all(0 <= t <= .4 for t in times)


def test_pcfm_final_projection_honors_equality_and_preserves_free_coordinate():
    prior = torch.tensor([[.75, .0]], dtype=torch.float64)
    v = lambda t, state: torch.tensor([[.25, -.5]], dtype=state.dtype)
    residual = lambda point: point.flatten()[:1] - .25
    result = integrate_policy(prior, .5, v, 'pcfm', 4, residual)
    # The first coordinate must satisfy the equality; the second integrates
    # the unconstrained constant velocity over the half-time interval.
    torch.testing.assert_close(result, torch.tensor([[.25, .25]], dtype=result.dtype),
                               rtol=0, atol=2e-6)


def test_pcfm_repairs_a_nearly_singular_sign_constraint_without_diverging():
    result = integrate_policy(torch.tensor([[.001]], dtype=torch.float64), 1.,
                              lambda t, state: torch.zeros_like(state), 'pcfm', 4,
                              lambda x: (x.square() - 1).flatten())
    assert torch.isfinite(result).all() and (result.square() - 1).abs().max() <= 1e-8


def test_real_policy_reuses_parent_and_leaves_zero_gradient_checkpoint_exactly_frozen():
    from agenticdd.policy import FlowPolicy
    from agenticdd.problems import get_task

    task = get_task({'name': 'sign-determinant', 'order': 2, 'equivalence': 'labelled'})
    parent = {'matrix': [[1, 1], [1, -1]]}
    other = {'matrix': [[-1, 1], [-1, -1]]}
    policy = FlowPolicy()
    model = policy.fit(task, [parent, other], {'updates': 2, 'batch_size': 2, 'depth': 1,
                                               'width': 8, 'lr': .001}, 31)
    radius = .25
    initial = torch.tensor(policy.sample(task, model, parent, radius, 172, 'midpoint', 2, {}, zero=True), dtype=torch.float64)
    prior = torch.tensor(task.prior(172), dtype=torch.float64)
    expected = (1 - radius) * torch.tensor(task.encode(parent), dtype=torch.float64) + radius * prior
    torch.testing.assert_close(initial, expected, rtol=0, atol=8e-8)
    rows = []
    for i, label in enumerate([0., 1.]):
        raw = policy.sample(task, model, parent, radius, 126+i, 'midpoint', 2, {})
        repaired = task.repair(raw, {'steps': 1}, i)
        rows.append(dict(raw=raw, parent=parent, radius=radius,
                         label=label, reward=task.verify(repaired)['score']))
    settings = {'lr': .01, 'nft_beta': 1., 'nft_reference_coefficient': .1}
    assert policy.update(task, model, model, rows, settings, 334, zero_grad=True) == model
    learned = policy.update(task, model, model, rows, settings, 334)
    # A huge common offset in an exact objective cannot change an explicit-label
    # update. Keep raw scientific scores in the ledger without narrowing them.
    shifted = [dict(row, reward=10**400 + row['reward']) for row in rows]
    assert policy.update(task, model, model, shifted, settings, 334) == learned
    args = (parent, radius, 172, 'midpoint', 2, {})
    before = torch.tensor(policy.sample(task, model, *args))
    after = torch.tensor(policy.sample(task, learned, *args))
    assert torch.isfinite(after).all() and (before - after).abs().max() > 0
