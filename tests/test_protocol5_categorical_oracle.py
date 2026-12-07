"""Check the real discrete sampler against an exactly enumerable two-site clean posterior."""

import math
from collections import Counter

import pytest
import torch

from agenticdd.discrete_policy import sample_many


class TwoSites:
    categorical_sizes = (2, 2)

    @staticmethod
    def prior(seed):
        return (seed % 2, 1 - seed % 2)

    categorical_tokens = staticmethod(tuple)
    categorical_raw = staticmethod(tuple)
    encode = staticmethod(tuple)


class CleanPosterior(torch.nn.Module):
    """Uniform clean 00/11, noise 01/10. Each pair differs at exactly one site."""

    def __init__(self):
        super().__init__()
        self.times = []

    def forward(self, time, state):
        self.times.append(float(time[0]))
        # If both observed bits agree, the clean object is known. When they
        # disagree, either clean object has posterior probability one half.
        same = (state[:, 0] == state[:, 1])[:, None, None]
        identity = torch.nn.functional.one_hot(state, 2).double()
        return torch.where(same, identity, 0.5).log()


def test_real_partial_sampler_matches_exact_parallel_draw_law_with_dependent_prior():
    radius = 0.65
    steps = 16
    amount = 4096
    oracle = CleanPosterior()
    counts = Counter(
        sample_many(
            TwoSites(), oracle, (0, 0), radius, range(amount), steps, False, "cpu", 128
        )
    )
    expected_times = [radius * j / steps for j in range(steps, 0, -1)]
    for start in range(0, len(oracle.times), steps):
        assert oracle.times[start : start + steps] == pytest.approx(expected_times)

    # A mixed pair survives step j exactly when neither or both sites
    # flip. The per-site flip probability is 1/(2j) under this posterior.
    mixed = radius * math.prod(
        (1 - 1 / (2 * j)) ** 2 + (1 / (2 * j)) ** 2 for j in range(1, steps + 1)
    )
    expected = {
        (0, 0): 1 - radius + (radius - mixed) / 2,
        (1, 1): (radius - mixed) / 2,
        (0, 1): mixed / 2,
        (1, 0): mixed / 2,
    }
    for state, p in expected.items():
        standard_error = math.sqrt(p * (1 - p) / amount)
        assert abs(counts[state] / amount - p) <= 5 * standard_error + 1 / amount
