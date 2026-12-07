"""Versioned full-parameter CondOT adaptation of DiffusionNFT.

The loss follows ``scripts/train_nft_sd3.py`` at upstream commit
``cbb14f84b8312b620390dfcbe2fab69c1383b104``.  Data are at model time zero,
and the adapter's prior is at time one.  This module retains the upstream
positive/reflected predictions, *separate detached* endpoint-error weights,
advantage-clip/beta scaling, and velocity-MSE reference penalty.  The latter
is not an evaluated distributional KL divergence.

This mathematical-search variant standardizes rewards across the current
batch, as in upstream's no-prompt fallback (population standard deviation
plus 1e-4).  It does not estimate conditional group advantages.  Its labels
in [0, 1] are training weights, not calibrated probabilities.  Old-policy
collection, frozen base-reference ownership, and old-policy updates belong
to the controller; this loss neither samples a collection nor updates a
snapshot.  Repaired samples must retain their collection provenance there.
"""
from __future__ import annotations

import copy
import math

import torch

from agenticdd.flow.path import conditional_path, sample_time


NFT_VARIANT_VERSION = 'diffusion_nft_cfm_v1'
NFT_SOURCE_COMMIT = 'cbb14f84b8312b620390dfcbe2fab69c1383b104'
NFT_REWARD_STD_EPSILON = 1e-4


def _number(config, name, default, *, positive=True):
    value = config.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        qualifier = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be finite and {qualifier}')
    return value


def _finite_tensor(value, name, *, shape=None, device=None):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ValueError(f'{name} must be a floating-point tensor')
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f'{name} must have shape {tuple(shape)}')
    if device is not None and value.device != device:
        raise ValueError(f'{name} must be on {device}')
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'nonfinite NFT {name}')


def _data_and_rewards(data, rewards):
    _finite_tensor(data, 'data')
    if data.ndim != 3 or any(size == 0 for size in data.shape):
        raise ValueError('NFT data must have nonempty (batch, features, tokens) shape')
    _finite_tensor(rewards, 'rewards', shape=(data.shape[0],), device=data.device)


def nft_objective(prediction, old_prediction, reference_prediction, state,
                  data, time, rewards, config, *, soft_labels=None):
    """Return the NFT loss and scalar diagnostics for already evaluated fields.

    This public algebraic entry point permits independent loss/gradient tests.
    Only ``prediction`` receives gradients; observations, rewards, old/base
    predictions, and both adaptive denominator tensors are stop-gradient.
    A caller that owns calibrated group credit can pass detached bounded
    ``soft_labels``. Other callers retain the original batch reward transform.
    It is the caller's responsibility to preserve the CondOT relation between
    ``state``, ``data``, and ``time``.  :func:`nft_loss` constructs that path.
    """
    if config.get('method', 'diffusion_nft') != 'diffusion_nft':
        raise ValueError('NFT loss requires reward method diffusion_nft')
    beta = _number(config, 'nft_beta', 1.0)
    clip = _number(config, 'nft_advantage_clip', 5.0)
    coefficient = _number(config, 'nft_reference_coefficient', 1e-4, positive=False)
    floor = _number(config, 'nft_denominator_floor', 1e-5)
    _data_and_rewards(data, rewards)
    for name, tensor in (('prediction', prediction), ('old_prediction', old_prediction),
                         ('reference_prediction', reference_prediction), ('state', state)):
        _finite_tensor(tensor, name, shape=data.shape, device=data.device)
    _finite_tensor(time, 'time', shape=(data.shape[0],), device=data.device)
    if torch.any((time < 0) | (time > 1)):
        raise ValueError('NFT time must lie in [0, 1]')
    if soft_labels is not None:
        _finite_tensor(soft_labels, 'soft labels', shape=rewards.shape, device=data.device)
        if torch.any((soft_labels < 0) | (soft_labels > 1)):
            raise ValueError('NFT soft labels must lie in [0, 1]')
        soft_labels = soft_labels.detach()

    # Metal has no float64 kernels. Only the loss algebra and reductions
    # run on CPU in that case. Autograd propagates through prediction.cpu()
    # back to the trainable device field.
    if data.device.type == 'mps':
        prediction, old_prediction, reference_prediction, state, data, time, rewards = (
            tensor.cpu() for tensor in (prediction, old_prediction, reference_prediction,
                                         state, data, time, rewards))

    # Upstream uses NumPy float64 batch statistics.  A singleton or tied batch
    # has zero advantage, hence a neutral label of exactly one half.
    detached_rewards = rewards.detach().double()
    if (detached_rewards == detached_rewards[0]).all():
        reward_mean = detached_rewards[0]
        reward_std = detached_rewards.new_zeros(())
    else:
        reward_mean = detached_rewards.mean()
        reward_std = detached_rewards.std(correction=0)
    if soft_labels is None:
        advantage = (detached_rewards - reward_mean) / (reward_std + NFT_REWARD_STD_EPSILON)
        clipped = advantage.clamp(-clip, clip)
        labels = (0.5 + 0.5 * clipped / clip).clamp(0.0, 1.0)
        clipped_count = int((advantage.abs() > clip).sum())
        normalization = 'batch_population_std_plus_1e-4'
    else:
        labels = soft_labels.to(detached_rewards)
        clipped_count = 0
        normalization = 'registered_group_soft_labels'
    old = old_prediction.detach()
    reference = reference_prediction.detach()
    observed = data.detach()
    position = state.detach()
    clock = time.detach()[:, None, None]

    positive = beta * prediction + (1.0 - beta) * old
    negative = (1.0 + beta) * old - beta * prediction
    positive_endpoint = position - clock * positive
    negative_endpoint = position - clock * negative
    positive_error = positive_endpoint - observed
    negative_error = negative_endpoint - observed
    axes = tuple(range(1, data.ndim))
    # The weights are branch-specific and computed in float64 exactly as in
    # upstream.  Differentiating through them would define a different loss.
    with torch.no_grad():
        positive_weight = (positive_endpoint.double() - observed.double()).abs().mean(
            dim=axes, keepdim=True).clamp_min(floor)
        negative_weight = (negative_endpoint.double() - observed.double()).abs().mean(
            dim=axes, keepdim=True).clamp_min(floor)
    positive_loss = (positive_error.square() / positive_weight).mean(dim=axes)
    negative_loss = (negative_error.square() / negative_weight).mean(dim=axes)
    policy = (clip / beta) * (labels * positive_loss + (1.0 - labels) * negative_loss).mean()
    reference_loss = (prediction - reference).square().mean()
    old_loss = (prediction - old).square().mean()
    old_reference_loss = (old - reference).square().mean()
    loss = policy + coefficient * reference_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite DiffusionNFT loss')
    metrics = {
        'reward_training_method': 'diffusion_nft',
        'nft_variant': NFT_VARIANT_VERSION,
        'nft_source_commit': NFT_SOURCE_COMMIT,
        'nft_reward_normalization': normalization,
        'nft_beta': beta,
        'nft_advantage_clip': clip,
        'nft_reference_coefficient': coefficient,
        'nft_denominator_floor': floor,
        'nft_policy_loss': float(policy.detach()),
        'nft_positive_loss': float(positive_loss.mean().detach()),
        'nft_negative_loss': float(negative_loss.mean().detach()),
        'reference_loss': float(reference_loss.detach()),
        'nft_old_prediction_loss': float(old_loss.detach()),
        'nft_old_reference_loss': float(old_reference_loss.detach()),
        'loss': float(loss.detach()),
        'reward_mean': float(reward_mean),
        'reward_max': float(detached_rewards.max()),
        'reward_std': float(reward_std),
        'nft_label_mean': float(labels.mean()),
        'nft_label_min': float(labels.min()),
        'nft_label_max': float(labels.max()),
        'nft_positive_labels': int((labels > 0.5).sum()),
        'nft_negative_labels': int((labels < 0.5).sum()),
        'nft_neutral_labels': int((labels == 0.5).sum()),
        'nft_clipped_advantages': clipped_count,
        'nft_positive_denominator_min': float(positive_weight.min()),
        'nft_positive_denominator_max': float(positive_weight.max()),
        'nft_negative_denominator_min': float(negative_weight.min()),
        'nft_negative_denominator_max': float(negative_weight.max()),
        'nft_time_mean': float(time.detach().mean()),
    }
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError('nonfinite DiffusionNFT diagnostic')
    return loss, metrics


def nft_loss(adapter, model, old, reference, data, rewards, condition, config, *, generator=None):
    """Evaluate the versioned NFT objective on fresh adapter-prior corruption.

    All three models see the same time, transformed state, and condition.  Old
    and reference forwards use ``no_grad``; the controller must supply frozen,
    evaluation-mode snapshots.  Both forwards remain accounted even when the
    base-reference coefficient is zero.  No collection or snapshot is mutated.
    """
    _data_and_rewards(data, rewards)
    if model is old or model is reference:
        raise ValueError('NFT current model must be distinct from old and reference snapshots')
    small_time = _number(config, 'small_t_weight', 0.5, positive=False)
    if small_time > 1:
        raise ValueError('small_t_weight must lie in [0, 1]')
    gamma = _number(config, 'small_t_gamma', 2.0)
    # Dataset targets and prior corruption are observations, not optimizable
    # parameters.  Preserve the adapter prior instead of assuming Gaussianity.
    with torch.no_grad():
        observed = data.detach()
        prior_condition = condition.detach().clone() if condition is not None else None
        prior_config = copy.deepcopy(config)
        prior = adapter.prior(data.shape[0], device=data.device, dtype=data.dtype,
                              generator=generator, condition=prior_condition, config=prior_config)
        if prior_condition is not None and not torch.equal(prior_condition, condition):
            raise ValueError('NFT prior mutated the scored condition')
        if prior_config != config:
            raise ValueError('NFT prior mutated the scored configuration')
        _finite_tensor(prior, 'prior', shape=data.shape, device=data.device)
        time = sample_time(data.shape[0], data.device, generator=generator,
                           small_t_weight=small_time, gamma=gamma, dtype=data.dtype)
        path = conditional_path(observed, prior.detach(), time)
        # An adapter may transform its model input; endpoint reconstruction
        # must retain the unmodified ambient interpolation.
        transformed = adapter.training_state(path.x_t.clone())
        _finite_tensor(transformed, 'training_state', shape=data.shape, device=data.device)
    # The three fields must use the same values, and the ambient time must
    # survive unchanged for endpoint reconstruction. Protect them from field
    # implementations that write to a caller-owned input or one of its views.
    field_time, field_state = time.clone(), transformed.clone()
    field_condition = condition.clone() if condition is not None else None

    def checked_forward(network):
        result = network(field_time, field_state, cond=field_condition)
        if (not torch.equal(field_time, time) or not torch.equal(field_state, transformed)
                or (condition is not None and not torch.equal(field_condition, condition))):
            raise ValueError('NFT policy forward mutated the time, transformed state or scored condition')
        return result

    prediction = checked_forward(model)
    with torch.no_grad():
        old_prediction = checked_forward(old)
        reference_prediction = checked_forward(reference)
    loss, metrics = nft_objective(prediction, old_prediction, reference_prediction,
                                  path.x_t, observed, time, rewards, config)
    prior_stats = prior.detach()
    if prior_stats.device.type == 'mps':
        prior_stats = prior_stats.cpu()
    prior_stats = prior_stats.double()
    metrics.update({
        'nft_current_forward_calls': 1,
        'nft_old_forward_calls': 1,
        'nft_reference_forward_calls': 1,
        'nft_training_forward_calls': 3,
        'nft_training_field_evaluations': 3 * data.shape[0],
        'nft_prior_draw_calls': 1,
        'nft_corruption_candidates': data.shape[0],
        'nft_prior_mean': float(prior_stats.mean()),
        'nft_prior_square_mean': float(prior_stats.square().mean()),
    })
    if not math.isfinite(metrics['nft_prior_square_mean']):
        raise FloatingPointError('nonfinite DiffusionNFT prior second moment')
    return loss, metrics
