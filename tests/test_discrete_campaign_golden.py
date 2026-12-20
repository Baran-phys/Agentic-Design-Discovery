"""Categorical campaign losses on the fixed transformer from test_discrete_golden.

Reference values computed on CPU with PyTorch 2.15.0, macOS 27.2.1 arm64.
"""

import pytest
import torch

from agenticdd.core import field
from agenticdd.marvin import numeric_fit
from agenticdd.sampling.fit import HeldOutPaths
from test_discrete_golden import ARCH, Toy, single_thread, written


OBJECTS = [(0, 0, 0), (1, 2, 1), (0, 1, 2), (1, 1, 1), (0, 2, 2), (1, 0, 2)]


def test_categorical_campaign_fit_loss_is_unchanged():
    task, model = Toy(), written(0.0)
    selected = torch.tensor(OBJECTS)
    rng = torch.Generator().manual_seed(21)
    with torch.no_grad():
        losses = [float(numeric_fit.fit_loss(task, model, selected, rng, "cpu")) for _ in range(3)]
    assert losses == pytest.approx([1.0175484, 1.0169237, 1.0176583], abs=1e-5)


def test_categorical_held_out_loss_and_clustered_error_are_unchanged():
    held = [dict(object=obj, root=i // 2) for i, obj in enumerate(OBJECTS)]
    paths = HeldOutPaths(Toy(), held, 777, "cpu")
    assert paths.evaluate(written(0.0)) == pytest.approx((1.0198123, 0.1005084), abs=1e-5)


def test_categorical_checkpoint_validation_loss_is_unchanged():
    model, ema = written(0.5), written(0.0)
    optimizer = field.Policy._optimizer(model, 1e-3, "supervised")
    checkpoint = field.pack(ARCH, model, ema, optimizer)
    # The last four rows form a shorter second validation batch.
    loss = field.Policy("cpu").validation_loss(Toy(), checkpoint, OBJECTS * 6, 19)
    assert loss == pytest.approx(1.0165321, abs=1e-5)
