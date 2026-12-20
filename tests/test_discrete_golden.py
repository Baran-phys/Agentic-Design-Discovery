"""Reference values of the discrete path as campaigns run it today.

The network is the sequence transformer that the campaign protocol selects,
with weights written from a formula, so that no value below depends on
training or on the initialisation of the random generator. A change to the
discrete model must leave these values unchanged unless a new option is
switched on.
"""

import math
import random

import pytest
import torch

from agenticdd import discrete_policy
from agenticdd.core import field

SIZES = (2, 3, 3)
ARCH = dict(
    shape=[1, 3],
    symmetry="ordered",
    width=8,
    depth=1,
    categorical_sizes=list(SIZES),
    categorical_codec="golden-toy-v1",
    backend="transformer",
    sequence_heads=2,
    positional_encoding=True,
)
NFT = dict(nft_beta=1.0, nft_reference_coefficient=0.05)
MISSING = -math.inf

LOGITS = [
    [[0.17071, -0.532547, MISSING], [0.137013, -0.499395, 0.138709], [0.172234, -0.533718, 0.171006]],
    [[0.178953, -0.540372, MISSING], [0.159928, -0.519858, 0.156047], [0.180492, -0.541569, 0.178192]],
    [[0.172035, -0.534, MISSING], [0.153032, -0.513631, 0.150694], [0.19057, -0.550073, 0.184842]],
]
FIT_LOSSES = [1.0247037, 0.9232082, 0.9718518]
LOCAL = [[[0, 1, 0]], [[1, 0, 2]], [[0, 0, 0]], [[0, 0, 1]], [[1, 2, 2]], [[0, 1, 0]], [[0, 0, 0]], [[0, 1, 2]]]
GLOBAL = [[[1, 1, 2]], [[1, 0, 0]], [[1, 2, 0]], [[1, 0, 0]], [[0, 0, 0]], [[0, 0, 0]]]
CORRUPTION_ONLY = [[[0, 2, 0]], [[0, 2, 1]], [[1, 2, 2]], [[1, 2, 0]], [[0, 2, 0]], [[1, 2, 0]], [[1, 2, 2]], [[1, 2, 2]]]
NFT_LOSS = 0.5424299434206461
NFT_GRADIENT_NORM = 0.37525619949731254


class Toy:
    shape = (1, 3)
    symmetry = "ordered"
    version = "golden-toy-v1"
    categorical_sizes = SIZES

    def prior(self, seed):
        draw = random.Random(seed)
        return [[draw.randrange(size) for size in SIZES]]

    def encode(self, obj):
        return [list(obj)]

    def categorical_tokens(self, raw):
        return raw[0]

    def categorical_raw(self, tokens):
        return [list(tokens)]


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def written(offset):
    model = field.make_field(ARCH, "cpu", seed=0)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            angles = torch.arange(parameter.numel(), dtype=torch.float64) * 0.37 + index + offset
            parameter.copy_((torch.sin(angles) * 0.3).reshape(parameter.shape).float())
    return model.eval()


def test_campaign_protocol_selects_the_sequence_transformer_for_categorical_sites():
    settings = dict(backend="transformer", model="sequence_attention", updates=8, batch_size=8,
                    width=8, depth=1, heads=2, lr=1e-3)
    arch = field.architecture(Toy(), settings)
    assert arch == ARCH
    model = field.make_field(arch, "cpu")
    assert type(model) is field.SequenceField
    assert model.position is not None


def test_transformer_logits_are_unchanged_and_illegal_symbols_are_excluded():
    state = torch.tensor([[0, 0, 0], [1, 2, 1], [0, 1, 2]])
    time = torch.tensor([0.05, 0.5, 1.0])
    with torch.no_grad():
        logits = written(0.0)(time, state)
    expected = torch.tensor(LOGITS)
    legal = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(logits), legal)
    assert torch.allclose(logits[legal], expected[legal], atol=1e-4, rtol=0)


def test_supervised_loss_of_the_mixture_path_is_unchanged():
    data = torch.tensor([[0, 0, 0], [1, 2, 1], [0, 1, 2], [1, 1, 1], [0, 2, 2], [1, 0, 2]])
    rng = torch.Generator().manual_seed(21)
    model = written(0.0)
    with torch.no_grad():
        losses = [float(discrete_policy.fit_loss(Toy(), model, data, 5, rng)) for _ in range(3)]
    assert losses == pytest.approx(FIT_LOSSES, abs=1e-5)


def test_samples_around_a_parent_and_from_the_prior_are_unchanged():
    task, model = Toy(), written(0.0)
    with torch.no_grad():
        local = discrete_policy.sample_many(task, model, (1, 2, 0), 0.5, list(range(100, 108)), 6, False, "cpu", 3)
        from_prior = discrete_policy.sample_many(task, model, None, 1.0, list(range(200, 206)), 6, False, "cpu", 4)
        corruption = discrete_policy.sample_many(task, model, (1, 2, 0), 0.5, list(range(100, 108)), 6, True, "cpu", 3)
    assert local == LOCAL
    assert from_prior == GLOBAL
    assert corruption == CORRUPTION_ONLY


def test_flowttd_loss_and_its_gradient_are_unchanged():
    rows = [
        dict(raw=[[1, 2, 1]], parent=(1, 2, 0), radius=0.5, label=0.875),
        dict(raw=[[0, 2, 0]], parent=(1, 2, 0), radius=0.5, label=0.125),
        dict(raw=[[1, 0, 2]], parent=(0, 0, 2), radius=0.25, label=0.5),
        dict(raw=[[0, 1, 1]], parent=None, radius=1.0, label=1.0),
    ]
    model, collecting, reference = written(0.0), written(0.5), written(1.0)
    loss = discrete_policy.update_loss(Toy(), model, collecting, reference, rows, NFT, 5, "cpu")
    loss.backward()
    squares = sum(float(p.grad.double().square().sum()) for p in model.parameters() if p.grad is not None)
    assert float(loss.detach()) == pytest.approx(NFT_LOSS, abs=1e-6)
    assert math.sqrt(squares) == pytest.approx(NFT_GRADIENT_NORM, abs=1e-5)
    assert all(p.grad is None for m in (collecting, reference) for p in m.parameters())
