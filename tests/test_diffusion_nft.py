"""Independent algebraic controls for the explicitly versioned NFT variant."""
import copy

import pytest
import torch

from agenticdd.flow import nft


def _config(**overrides):
    return dict(method='diffusion_nft', nft_beta=0.37, nft_advantage_clip=2.3,
                nft_reference_coefficient=0.27, nft_denominator_floor=1e-5,
                **overrides)


def _inputs(dtype=torch.float64):
    data = torch.tensor([[[0.1, -0.3], [0.2, 0.6]],
                         [[-0.2, 0.4], [0.8, 0.1]],
                         [[0.7, -0.1], [0.2, 0.3]]], dtype=dtype)
    prior = torch.flip(data, dims=(2,)) * 0.6 + 0.8
    time = torch.tensor([0.12, 0.56, 0.89], dtype=dtype)
    state = (1-time[:, None, None])*data + time[:, None, None]*prior
    prediction = (data * 0.3 + 0.04).detach().requires_grad_(True)
    old = (data * 0.8 - 0.2).detach().requires_grad_(True)
    reference = (data * -0.1 + 0.4).detach().requires_grad_(True)
    rewards = torch.tensor([-0.01, 0.3, 0.1], dtype=dtype, requires_grad=True)
    return prediction, old, reference, state, data, time, rewards


def _independent_upstream_expression(prediction, old, reference, state, data, time,
                                     rewards, config, *, detach_denominators=True):
    # Do not invoke the implementation's path, label, or objective helpers.
    reward_values = rewards.detach().double()
    variance = ((reward_values-reward_values.mean())**2).mean()
    advantages = (reward_values-reward_values.mean()) / (variance.sqrt()+0.0001)
    bound = config['nft_advantage_clip']
    labels = ((advantages.clamp(-bound, bound)/bound)/2+0.5).clamp(0, 1)
    beta = config['nft_beta']
    plus = beta*prediction+(1-beta)*old.detach()
    minus = (1+beta)*old.detach()-beta*prediction
    plus_endpoint = state.detach()-time.detach()[:, None, None]*plus
    minus_endpoint = state.detach()-time.detach()[:, None, None]*minus
    plus_weight = (plus_endpoint.double()-data.detach().double()).abs().mean((1, 2), keepdim=True)
    minus_weight = (minus_endpoint.double()-data.detach().double()).abs().mean((1, 2), keepdim=True)
    plus_weight = plus_weight.clamp(min=config['nft_denominator_floor'])
    minus_weight = minus_weight.clamp(min=config['nft_denominator_floor'])
    if detach_denominators:
        plus_weight, minus_weight = plus_weight.detach(), minus_weight.detach()
    plus_loss = ((plus_endpoint-data.detach())**2/plus_weight).mean((1, 2))
    minus_loss = ((minus_endpoint-data.detach())**2/minus_weight).mean((1, 2))
    policy = (labels*plus_loss/beta+(1-labels)*minus_loss/beta)*bound
    return policy.mean()+config['nft_reference_coefficient']*((prediction-reference.detach())**2).mean()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('beta', [0.1, 0.37, 1.0, 1.7])
def test_loss_and_gradient_match_independent_upstream_reconstruction(dtype, beta):
    args = _inputs(dtype)
    config = _config()
    config['nft_beta'] = beta
    actual, metrics = nft.nft_objective(*args, config)
    expected = _independent_upstream_expression(*args, config)
    tolerance = 2e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    actual_gradient = torch.autograd.grad(actual, args[0])[0]
    expected_gradient = torch.autograd.grad(expected, args[0])[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=tolerance, atol=tolerance)
    assert metrics['nft_source_commit'] == 'cbb14f84b8312b620390dfcbe2fab69c1383b104'
    assert metrics['nft_positive_labels'] + metrics['nft_negative_labels'] + metrics['nft_neutral_labels'] == 3


def test_positive_negative_and_neutral_update_directions_at_collection_policy():
    prediction = torch.zeros(3, 1, 1, dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(prediction, requires_grad=True)
    reference = torch.zeros_like(prediction, requires_grad=True)
    data = torch.zeros_like(prediction)
    # Prior=1, time=1/2, true velocity=1.  Each sample has an independent
    # parameter; a negative gradient therefore updates toward its target.
    state = torch.full_like(prediction, 0.5)
    time = torch.full((3,), 0.5, dtype=torch.float64)
    rewards = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64, requires_grad=True)
    config = _config()
    config['nft_reference_coefficient'] = 0.0
    loss, metrics = nft.nft_objective(prediction, old, reference, state, data, time, rewards, config)
    loss.backward()
    assert prediction.grad[0].item() < 0
    assert prediction.grad[1].item() > 0
    assert prediction.grad[2].item() == pytest.approx(0.0, abs=1e-14)
    assert old.grad is None and reference.grad is None and rewards.grad is None
    assert metrics['nft_positive_labels'] == 1
    assert metrics['nft_negative_labels'] == 1
    assert metrics['nft_neutral_labels'] == 1


@pytest.mark.parametrize('count', [1, 4])
def test_tied_rewards_are_neutral_and_finite_including_singleton(count):
    prediction = torch.zeros(count, 1, 1, dtype=torch.float64, requires_grad=True)
    data = torch.zeros_like(prediction)
    loss, metrics = nft.nft_objective(prediction, data, data, data+0.5, data,
        torch.full((count,), 0.5, dtype=torch.float64),
        torch.full((count,), 7.0, dtype=torch.float64), _config())
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
    assert metrics['nft_neutral_labels'] == count
    assert metrics['nft_label_mean'] == 0.5 and metrics['reward_std'] == 0.0


def test_branch_specific_denominators_are_detached_and_not_shared():
    args = _inputs()
    config = _config()
    actual, metrics = nft.nft_objective(*args, config)
    expected = _independent_upstream_expression(*args, config)
    differentiable_weight = _independent_upstream_expression(*args, config, detach_denominators=False)
    actual_gradient = torch.autograd.grad(actual, args[0])[0]
    torch.testing.assert_close(actual_gradient, torch.autograd.grad(expected, args[0])[0])
    assert not torch.allclose(actual_gradient, torch.autograd.grad(differentiable_weight, args[0])[0])
    assert metrics['nft_positive_denominator_min'] != metrics['nft_negative_denominator_min']


def test_time_zero_has_no_endpoint_policy_gradient_but_reference_still_acts():
    args = list(_inputs())
    args[3] = args[4].clone()
    args[5] = torch.zeros_like(args[5])
    config = _config()
    loss, metrics = nft.nft_objective(*args, config)
    expected = config['nft_reference_coefficient']*(args[0]-args[2].detach()).square().mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, args[0])[0],
                               torch.autograd.grad(expected, args[0])[0])
    assert metrics['nft_policy_loss'] == 0.0
    assert metrics['nft_positive_denominator_min'] == config['nft_denominator_floor']
    assert metrics['nft_negative_denominator_min'] == config['nft_denominator_floor']


def test_exact_condot_velocity_recovers_data_at_intermediate_and_endpoint_times():
    data = torch.tensor([[[2.0]], [[2.0]], [[2.0]]], dtype=torch.float64)
    prior = torch.full_like(data, 5.0)
    time = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)
    state = (1-time[:, None, None])*data+time[:, None, None]*prior
    velocity = (prior-data).detach().requires_grad_(True)
    loss, metrics = nft.nft_objective(velocity, velocity.detach(), velocity.detach(), state,
                                     data, time, torch.tensor([-1., 0., 1.]), _config())
    assert metrics['nft_policy_loss'] == pytest.approx(0.0, abs=1e-25)
    assert loss.item() == pytest.approx(0.0, abs=1e-25)
    torch.testing.assert_close(torch.autograd.grad(loss, velocity)[0], torch.zeros_like(velocity), atol=1e-10, rtol=0)


def test_beta_and_reference_coefficient_have_separate_roles():
    args = _inputs()
    config = _config()
    config['nft_reference_coefficient'] = 0.0
    no_reference, metrics0 = nft.nft_objective(*args, config)
    config['nft_reference_coefficient'] = 0.7
    with_reference, metrics1 = nft.nft_objective(*args, config)
    torch.testing.assert_close(with_reference-no_reference, 0.7*(args[0]-args[2].detach()).square().mean())
    assert metrics0['nft_policy_loss'] == metrics1['nft_policy_loss']
    config['nft_beta'] = 1.4
    _, metrics2 = nft.nft_objective(*args, config)
    assert metrics1['nft_policy_loss'] != metrics2['nft_policy_loss']
    assert metrics1['reference_loss'] == metrics2['reference_loss']


class RecordingAdapter:
    def __init__(self, *, in_place=False):
        self.prior_calls = []
        self.training_inputs = []
        self.in_place = in_place

    def prior(self, count, *, device, dtype, generator, condition, config):
        self.prior_calls.append((count, condition, config))
        # A bounded non-Gaussian prior shows that nft_loss honors the adapter.
        return 2.0 + torch.rand((count, 1, 2), device=device, dtype=dtype, generator=generator)

    def training_state(self, state):
        self.training_inputs.append(state.clone())
        return state.add_(3.0) if self.in_place else state+3.0


class RecordingModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))
        self.calls = []

    def forward(self, time, state, cond=None):
        self.calls.append((time.detach().clone(), state.detach().clone(), cond, torch.is_grad_enabled()))
        return self.value*state+time[:, None, None]+cond[:, None, :1]


@pytest.mark.parametrize('in_place', [False, True])
def test_adapter_prior_transform_and_frozen_forwards_preserve_ambient_path(monkeypatch, in_place):
    adapter = RecordingAdapter(in_place=in_place)
    model, old, reference = RecordingModel(.2), RecordingModel(.3), RecordingModel(-.1)
    data = torch.tensor([[[.1, .4]], [[.7, .2]]], dtype=torch.float64, requires_grad=True)
    rewards = torch.tensor([.4, .7], dtype=torch.float64, requires_grad=True)
    condition = torch.tensor([[.3], [.8]], dtype=torch.float64)
    time = torch.tensor([.25, .8], dtype=torch.float64)
    monkeypatch.setattr(nft, 'sample_time', lambda *args, **kwargs: time)
    generator = torch.Generator().manual_seed(753)
    prior = 2+torch.rand(data.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(753))
    ambient = (1-time[:, None, None])*data.detach()+time[:, None, None]*prior
    before = [copy.deepcopy(network.state_dict()) for network in (old, reference)]
    config = _config()
    loss, metrics = nft.nft_loss(adapter, model, old, reference, data, rewards, condition, config, generator=generator)
    assert len(adapter.prior_calls) == 1
    assert adapter.prior_calls[0][1].data_ptr() != condition.data_ptr()
    torch.testing.assert_close(adapter.prior_calls[0][1], condition, rtol=0, atol=0)
    torch.testing.assert_close(adapter.training_inputs[0], ambient)
    for network, grad_enabled in ((model, True), (old, False), (reference, False)):
        assert len(network.calls) == 1
        call_time, call_state, call_condition, call_grad = network.calls[0]
        torch.testing.assert_close(call_time, time)
        torch.testing.assert_close(call_state, ambient+3)
        assert call_condition.data_ptr() != condition.data_ptr() and call_grad is grad_enabled
        torch.testing.assert_close(call_condition, condition, rtol=0, atol=0)
    predictions = [network.value*(ambient+3)+time[:, None, None]+condition[:, None, :1]
                   for network in (model, old, reference)]
    expected = _independent_upstream_expression(*predictions, ambient, data, time, rewards, config)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.value.grad is not None and model.value.grad.isfinite()
    assert old.value.grad is None and reference.value.grad is None
    assert data.grad is None and rewards.grad is None
    for network, state_dict in zip((old, reference), before):
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, state_dict[name], rtol=0, atol=0)
    assert metrics['nft_training_forward_calls'] == 3
    assert metrics['nft_training_field_evaluations'] == 6
    assert metrics['nft_prior_draw_calls'] == 1 and metrics['nft_corruption_candidates'] == 2
    assert metrics['nft_prior_mean'] == pytest.approx(float(prior.mean()))


def test_seeded_loss_and_gradients_are_reproducible():
    data = torch.zeros(2, 1, 2, dtype=torch.float64)
    condition = torch.zeros(2, 1, dtype=torch.float64)
    models = [RecordingModel(value) for value in (.2, .3, -.1)]
    rewards = torch.tensor([-.1, .2], dtype=torch.float64)
    results = []
    for _ in range(2):
        loss, metrics = nft.nft_loss(RecordingAdapter(), *models, data, rewards, condition,
                                    _config(), generator=torch.Generator().manual_seed(31))
        results.append((loss.detach(), torch.autograd.grad(loss, models[0].value)[0], metrics))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    assert results[0][2] == results[1][2]


@pytest.mark.parametrize('key,value', [
    ('method', 'weighted'), ('nft_beta', 0), ('nft_beta', -1), ('nft_beta', True),
    ('nft_beta', float('nan')), ('nft_advantage_clip', 0),
    ('nft_advantage_clip', float('inf')), ('nft_reference_coefficient', -0.1),
    ('nft_denominator_floor', 0), ('nft_denominator_floor', '1e-5'),
])
def test_invalid_nft_configuration_is_rejected(key, value):
    config = _config()
    config[key] = value
    with pytest.raises(ValueError):
        nft.nft_objective(*_inputs(), config)


@pytest.mark.parametrize('slot,mutation,error', [
    (0, lambda value: torch.full_like(value, float('inf')), FloatingPointError),
    (1, lambda value: torch.full_like(value, float('nan')), FloatingPointError),
    (2, lambda value: value[:1], ValueError),
    (3, lambda value: value[:, :, :1], ValueError),
    (4, lambda value: value[:0], ValueError),
    (4, lambda value: value.long(), ValueError),
    (5, lambda value: value+2.0, ValueError),
    (5, lambda value: value[:, None], ValueError),
    (6, lambda value: value[:1], ValueError),
    (6, lambda value: value*float('nan'), FloatingPointError),
])
def test_invalid_observations_and_predictions_fail_closed(slot, mutation, error):
    args = list(_inputs())
    args[slot] = mutation(args[slot])
    with pytest.raises(error):
        nft.nft_objective(*args, _config())


@pytest.mark.parametrize('key,value', [('small_t_weight', 1.1), ('small_t_weight', -0.1),
                                      ('small_t_gamma', 0.0)])
def test_invalid_time_sampling_configuration_fails_closed(key, value):
    config = _config()
    config[key] = value
    models = [RecordingModel(value) for value in (.2, .3, -.1)]
    with pytest.raises(ValueError):
        nft.nft_loss(RecordingAdapter(), *models, torch.zeros(2, 1, 2, dtype=torch.float64),
                     torch.zeros(2, dtype=torch.float64), torch.zeros(2, 1), config)


def test_current_model_cannot_be_its_own_collection_snapshot():
    model = RecordingModel(.2)
    with pytest.raises(ValueError, match='distinct'):
        nft.nft_loss(RecordingAdapter(), model, model, RecordingModel(.3),
                     torch.zeros(2, 1, 2, dtype=torch.float64), torch.zeros(2),
                     torch.zeros(2, 1), _config())


def test_nonfinite_adapter_prior_fails_before_model_evaluation():
    class BrokenPrior(RecordingAdapter):
        def prior(self, count, **kwargs):
            return torch.full((count, 1, 2), float('nan'), dtype=kwargs['dtype'])
    models = [RecordingModel(value) for value in (.2, .3, -.1)]
    with pytest.raises(FloatingPointError, match='prior'):
        nft.nft_loss(BrokenPrior(), *models, torch.zeros(2, 1, 2, dtype=torch.float64),
                     torch.zeros(2), torch.zeros(2, 1), _config())
    assert all(not model.calls for model in models)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires a native Metal device')
def test_mps_float32_objective_preserves_float64_statistics_and_device_gradient():
    cpu_args = _inputs(torch.float32)
    metal_args = [x.detach().to('mps').requires_grad_(x.requires_grad) for x in cpu_args]
    expected, expected_metrics = nft.nft_objective(*cpu_args, _config())
    actual, actual_metrics = nft.nft_objective(*metal_args, _config())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert expected_metrics == actual_metrics
    actual.backward()
    expected.backward()
    torch.testing.assert_close(metal_args[0].grad.cpu(), cpu_args[0].grad, rtol=0, atol=0)
