"""Persistent AdamW phase policy and verified NFT collection accounting."""

from copy import deepcopy
import math

import torch


ADAMW_POLICY = {
    "version": "persistent_adamw_v1",
    "algorithm": "torch.optim.AdamW",
    "lifetime": "one instance per independent start, shared by supervised and reward phases",
    "phase_rate": "exact configured supervised or reward learning rate; no warmup",
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0.0,
    "implementation_flags": {"amsgrad": False, "maximize": False, "capturable": False,
                             "differentiable": False, "fused": None,
                             "decoupled_weight_decay": True, "foreach": False},
    "parameter_coordinate": "ordinary parameters; no train/eval weight averaging",
}


class PersistentAdamW(torch.optim.AdamW):
    """AdamW with checkpointed phase rates and update counts in ordinary coordinates."""

    policy = ADAMW_POLICY

    def __init__(self, parameters, *, lr):
        self._valid_rate(lr)
        super().__init__(parameters, lr=float(lr), betas=(0.9, 0.999),
                         eps=1e-8, weight_decay=0.0, foreach=False)
        for group in self.param_groups:
            group.update(agenticdd_optimizer=self.policy['version'], decoupled_weight_decay=True,
                         phase='supervised', scheduled_lr=0.0,
                         completed_calls=0, phase_calls={'supervised': 0, 'reward': 0})
        self._install_phase_hooks()

    @staticmethod
    def _valid_rate(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('AdamW requires a finite positive phase learning rate')

    def set_phase(self, phase, learning_rate):
        if phase not in ('supervised', 'reward'):
            raise ValueError('unknown AdamW optimizer phase')
        self._valid_rate(learning_rate)
        for group in self.param_groups:
            group.update(phase=phase, lr=float(learning_rate))

    def _install_phase_hooks(self):
        # A public post-step hook records only calls that actually completed.
        # Inheriting AdamW.step also lets PyTorch install its standard profiling
        # wrapper without replacing a method owned by AgenticDD's guard.
        if not getattr(self, '_has_phase_hooks', False):
            self.register_step_pre_hook(self._check_phase_step)
            self.register_step_post_hook(self._record_phase_step)
            self._has_phase_hooks = True

    def __setstate__(self, state):
        super().__setstate__(state)
        self._install_phase_hooks()

    @staticmethod
    def _check_phase_step(optimizer, args, kwargs):
        for group in optimizer.param_groups:
            optimizer._valid_rate(group['lr'])

    @staticmethod
    def _record_phase_step(optimizer, args, kwargs):
        for group in optimizer.param_groups:
            group['scheduled_lr'] = float(group['lr'])
            group['completed_calls'] += 1
            group['phase_calls'][group['phase']] += 1

    @classmethod
    def validate_state_groups(cls, state_dict):
        groups = state_dict.get('param_groups', [])
        if not groups:
            raise ValueError('missing AdamW optimizer parameter groups')
        for group in groups:
            calls = group.get('phase_calls')
            scheduled = group.get('scheduled_lr')
            if (group.get('agenticdd_optimizer') != cls.policy['version']
                    or group.get('phase') not in ('supervised', 'reward')
                    or type(group.get('completed_calls')) is not int
                    or group['completed_calls'] < 0
                    or not isinstance(calls, dict) or set(calls) != {'supervised', 'reward'}
                    or any(type(value) is not int or value < 0 for value in calls.values())
                    or sum(calls.values()) != group['completed_calls']
                    or tuple(group.get('betas', ())) != (0.9, 0.999)
                    or group.get('eps') != 1e-8 or group.get('weight_decay') != 0.0
                    or any(name not in group or group[name] is not expected
                           for name, expected in cls.policy['implementation_flags'].items())
                    or isinstance(scheduled, bool) or not isinstance(scheduled, (int, float))
                    or not math.isfinite(scheduled) or scheduled < 0
                    or (group['completed_calls'] > 0 and scheduled <= 0)):
                raise ValueError('incompatible AdamW optimizer checkpoint policy')
            cls._valid_rate(group.get('lr'))
        registered = {i for group in groups for i in group['params']}
        states = state_dict.get('state')
        if not isinstance(states, dict) or not set(states).issubset(registered):
            raise ValueError('incompatible AdamW optimizer moment indices')
        for moments in states.values():
            if (set(moments) != {'step', 'exp_avg', 'exp_avg_sq'}
                    or not torch.is_tensor(moments['step']) or moments['step'].numel() != 1
                    or not torch.is_tensor(moments['exp_avg']) or not torch.is_tensor(moments['exp_avg_sq'])
                    or moments['exp_avg'].shape != moments['exp_avg_sq'].shape):
                raise ValueError('incompatible AdamW optimizer moments')
        return groups

    def validate_checkpoint(self, state_dict):
        groups = self.validate_state_groups(state_dict)
        if len(groups) != len(self.param_groups):
            raise ValueError('incompatible AdamW optimizer parameter groups')
        for saved, live in zip(groups, self.param_groups):
            if len(saved['params']) != len(live['params']):
                raise ValueError('incompatible AdamW optimizer parameter count')
            for index, parameter in zip(saved['params'], live['params']):
                moments = state_dict['state'].get(index)
                if moments is not None and moments['exp_avg'].shape != parameter.shape:
                    raise ValueError('incompatible AdamW optimizer moment shape')

    def load_state_dict(self, state_dict):
        self.validate_checkpoint(state_dict)
        return super().load_state_dict(deepcopy(state_dict))


def set_optimizer_phase(optimizer, phase, rate):
    optimizer.set_phase(phase, rate)


def record_reward_step(context, optimizer, metrics):
    group = optimizer.param_groups[0]
    if metrics['scheduled_learning_rate'] <= 0 or metrics['scheduled_learning_rate'] != group['lr']:
        raise ValueError('reward optimizer did not apply the positive configured phase learning rate')
    context.count('reward_positive_rate_steps')
    if metrics['any_parameter_changed']:
        context.count('reward_steps_with_any_parameter_change')
    metrics['optimizer_policy'] = group['agenticdd_optimizer']
    metrics['optimizer_completed_calls'] = group['completed_calls']
    metrics['optimizer_phase_calls'] = dict(group['phase_calls'])


def record_nft_contrast(context, candidate_ids, rewards, metrics):
    """Bind one post-exploration reward vector and its labels to a fresh collection."""
    positive = metrics['nft_positive_labels']
    negative = metrics['nft_negative_labels']
    neutral = metrics['nft_neutral_labels']
    if len(candidate_ids) != positive + negative + neutral:
        raise ValueError('NFT labels do not cover the fresh collection')
    context.count('nft_preference_collections' if positive and negative else 'nft_no_preference_collections')
    context.emit('nft_reward_contrast', scored_batch=metrics['scored_batch'],
                 scored_batch_sha256=metrics['nft_score_receipt_sha256'], collection=metrics['collection'], stage_scored='rg_explored',
                 candidate_ids=candidate_ids, search_rewards=rewards.detach().cpu().tolist(),
                 positive_labels=positive, negative_labels=negative, neutral_labels=neutral)
