"""The reference CondOT path: data at zero, prior at one."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PathSample:
    x_t: torch.Tensor
    velocity: torch.Tensor
    t: torch.Tensor


def sample_time(batch_size, device, *, generator=None, small_t_weight=0.5,
                gamma=2.0, dtype=torch.float32):
    """Original mixture of uniform time and a small-time-biased power law."""
    s = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
    choose = torch.rand(batch_size, device=device, dtype=dtype,
                        generator=generator) < small_t_weight
    return torch.where(choose, s.pow(gamma), s)


def conditional_path(data, prior, t):
    if data.shape != prior.shape or data.ndim != 3:
        raise ValueError('data and prior must have the same (batch, features, tokens) shape')
    if t.shape != (data.shape[0],):
        raise ValueError('time must contain one scalar per candidate')
    time = t[:, None, None]
    return PathSample((1.0 - time) * data + time * prior, prior - data, t)


def data_from_prior_velocity(prior, velocity):
    """CF-003: exact CondOT endpoint algebra; remains differentiable in velocity."""
    return prior - velocity


def data_from_state_velocity(state, velocity, model_time):
    """CF-004: extrapolate towards model time zero, never towards the prior."""
    if isinstance(model_time, torch.Tensor) and model_time.ndim == 1:
        model_time = model_time[:, None, None]
    return state - model_time * velocity


def reward_weights(rewards, temperature=1.0, weight_clip=1e6):
    """Original unbiased standardization, with a defined singleton extension."""
    if rewards.ndim != 1 or rewards.numel() == 0:
        raise ValueError('rewards must be a nonempty vector')
    if not torch.isfinite(rewards).all():
        raise ValueError('rewards must be finite')
    std = rewards.std() if rewards.numel() > 1 else rewards.new_zeros(())
    standardized = (rewards - rewards.mean()) / std.clamp_min(1e-8)
    # Clamping the exponent first prevents infinity while being equivalent to
    # exp(...).clamp(max=weight_clip) for finite intermediate values.
    cap = rewards.new_tensor(float(weight_clip)).log()
    weights = torch.exp((float(temperature) * standardized).clamp(max=cap))
    return weights / (weights.mean().detach() + 1e-8)
