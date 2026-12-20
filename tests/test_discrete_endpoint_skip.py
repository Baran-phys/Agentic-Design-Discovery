"""The optional source posterior on the protocol 6 sequence transformer."""

import hashlib
import itertools
from collections import Counter

import pytest
import torch

from agenticdd import discrete_policy, own_problem
from agenticdd.contract import digest
from agenticdd.core import field, flow, posttraining, runtime, source_codecs
from agenticdd.core.profile import floor_profile
from agenticdd.marvin import numeric_fit, prompt
from test_core_flow import BinarySites, Vector, distinct_rows
from test_discrete_golden import ARCH, SIZES, Toy, single_thread, written
from test_marvin_numeric import state6


class UniformToy(Toy):
    categorical_source = "independent-uniform"


FIT = dict(backend="transformer", model="sequence_attention", updates=8, batch_size=8,
           width=8, depth=1, heads=2, lr=1e-3)
SKIP = "source-posterior-v1"


def transformer():
    arch = field.architecture(UniformToy(), dict(FIT, endpoint_skip=SKIP))
    assert arch == dict(ARCH, endpoint_skip=SKIP)
    return field.make_field(arch, "cpu").eval()


def test_zero_output_gives_the_source_posterior_even_at_time_zero():
    model = transformer()
    state = torch.tensor([[0, 0, 1], [1, 2, 0], [1, 1, 2], [0, 2, 2]])
    times = torch.tensor([0.0, 1e-4, 0.1, 1.0])
    logits = model(times, state)
    assert torch.isneginf(logits[:, 0, 2]).all()
    probabilities = logits.softmax(-1)
    for row, t in enumerate(times.tolist()):
        t = max(t, 1e-12)
        for site, size in enumerate(SIZES):
            expected = torch.zeros(max(SIZES))
            expected[:size] = t / size
            expected[state[row, site]] += 1 - t
            # Zero absolute tolerance distinguishes the capped mass from zero.
            torch.testing.assert_close(probabilities[row, site], expected, atol=0, rtol=4e-6)


def test_time_one_and_checkpoint_state_are_unchanged():
    plain, model = written(0.0), transformer()
    model.load_state_dict(plain.state_dict(), strict=True)
    assert model.state_dict().keys() == plain.state_dict().keys()
    assert list(dict(model.named_parameters())) == list(dict(plain.named_parameters()))
    state = torch.tensor([[0, 0, 0], [1, 2, 1], [0, 1, 2]])
    assert torch.equal(model(torch.ones(3), state), plain(torch.ones(3), state))
    time = torch.full((3,), 0.1)
    expected = plain(time, state).clone()
    for site, size in enumerate(SIZES):
        expected[torch.arange(3), site, state[:, site]] += torch.log(torch.tensor(1.0 + 9 * size))
    torch.testing.assert_close(model(time, state), expected)


def test_zero_time_is_finite_for_the_campaign_fit_and_flowttd(monkeypatch):
    def zero_time(batch_size, device, *, generator):
        return torch.zeros(batch_size, device=device)

    monkeypatch.setattr(numeric_fit, "sample_time", zero_time)
    monkeypatch.setattr(discrete_policy, "sample_time", zero_time)
    task, model = UniformToy(), transformer()
    clean = torch.tensor([[1, 2, 1], [0, 2, 0]])
    fit = numeric_fit.fit_loss(task, model, clean, torch.Generator().manual_seed(21), "cpu")
    rows = [dict(raw=[tokens], parent=(1, 2, 0), radius=0.5, label=label)
            for tokens, label in zip(clean.tolist(), [0.875, 0.125])]
    update = discrete_policy.update_loss(
        task, model, transformer(), transformer(), rows,
        dict(nft_beta=1.0, nft_reference_coefficient=0.05), 5, "cpu",
    )
    assert torch.isfinite(fit) and torch.isfinite(update)
    (fit + update).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@torch.no_grad()
def test_optional_architecture_key_and_checkpoint_round_trip(tmp_path):
    task = UniformToy()
    assert field.architecture(task, FIT) == ARCH
    assert runtime.architecture_key(FIT) == ("sequence_attention", 8, 1, 2)
    settings = dict(FIT, endpoint_skip=SKIP)
    assert runtime.architecture_key(settings) != runtime.architecture_key(FIT)
    model = transformer()
    model.load_state_dict(written(0.0).state_dict())
    optimizer = field.Policy._optimizer(model, FIT["lr"], "supervised")
    checkpoint = field.pack(field.architecture(task, settings), model, model, optimizer)
    key = field.store(tmp_path, checkpoint)
    policy = field.Policy("cpu")
    loaded, payload = policy._read(task, field.load(tmp_path, key))
    assert payload["architecture"] == dict(ARCH, endpoint_skip=SKIP)
    time, state = torch.tensor([0.05]), torch.tensor([[0, 1, 2]])
    assert torch.equal(loaded(time, state), model(time, state))
    with pytest.raises(ValueError, match="independent-uniform"):
        policy._read(Toy(), checkpoint)


def test_endpoint_skip_through_campaign_fit_sampling_update_and_refits(tmp_path):
    class Declared(BinarySites):
        categorical_source = "independent-uniform"

    task, state = Declared(), state6(tmp_path)
    state["profile"].update(
        fit_updates=8, fit_passes=1, refit_updates=4, refit_passes=1,
        width_default=16, depth_default=1, heads_default=2, width=16, depth=1,
        heads=1, batch_default=64, batch_min=64, validation_block_min=4,
    )
    data = state["results"]["acquire"]
    data.update(training=distinct_rows(0, 640), holdout=[
        dict(row, root=f"v:{i % 10}") for i, row in enumerate(distinct_rows(16000, 100))
    ])
    policy = field.Policy("cpu")

    def remaining():
        return 1000

    def check_checkpoint(blob):
        model, payload = policy._read(task, blob)
        assert payload["architecture"]["endpoint_skip"] == SKIP
        assert model.endpoint_skip == SKIP
        return model

    plain = flow.defaults("fit", state, task)
    fit = flow.execute("fit", state, task, dict(plain, endpoint_skip=SKIP), None, remaining)
    assert fit["complete"] and fit["architecture"]["endpoint_skip"] == SKIP
    state["results"]["fit"] = fit
    start = field.load(tmp_path, fit["checkpoint"])
    model = check_checkpoint(start)

    parent = (1,) * 15
    sampled = []
    with model.register_forward_pre_hook(lambda module, args: sampled.append(module.endpoint_skip)):
        draws = policy.sample_many(task, start, parent, 0.05, range(64), "categorical", 64, {})
    assert len(draws) == 64 and sampled and set(sampled) == {SKIP}
    check_checkpoint(start)

    rows = [dict(raw=draw, parent=parent, radius=0.05, label=float(i % 2), reward=i % 2)
            for i, draw in enumerate(draws[:16])]
    nft = dict(lr=1e-4, nft_beta=1.0, nft_reference_coefficient=0.05)
    updated = policy.update(task, start, start, rows, nft, 3)
    assert updated != start
    check_checkpoint(updated)

    state["revision"] += 1
    state["eligible_rows"] = distinct_rows(2000, 64)
    settings = flow.defaults("refit", state, task)
    assert settings["endpoint_skip"] == SKIP
    refit = flow.execute("refit", state, task, settings, None, remaining)
    assert refit["complete"] and refit["start_checkpoint"] == fit["checkpoint"]
    assert refit["architecture"]["endpoint_skip"] == SKIP
    check_checkpoint(field.load(tmp_path, refit["checkpoint"]))

    buffered = posttraining._buffer_refit(state, task, updated, {}, remaining, 11, 25)
    assert buffered["complete"] and buffered["settings"]["endpoint_skip"] == SKIP
    assert field.load(tmp_path, buffered["start_checkpoint"]) == updated
    check_checkpoint(field.load(tmp_path, buffered["checkpoint"]))

    def refused(config, previous, reason):
        with pytest.raises(ValueError, match="Use a fresh fit to change endpoint_skip"):
            flow.execute("refit", state, task, config, None, remaining)
        with pytest.raises(ValueError, match=reason):
            field.train(state, task, config, flow._fit_rows(state, True), data["holdout"],
                        previous, remaining, 1)

    removed = settings.copy()
    del removed["endpoint_skip"]
    refused(removed, fit["checkpoint"], "changed architecture")
    refused(dict(settings, endpoint_skip="unknown"), fit["checkpoint"], "source-posterior-v1")

    # Adding the key requires a genuine checkpoint trained without the term.
    initial = flow.execute("fit", state, task, plain, None, remaining)
    assert initial["complete"] and "endpoint_skip" not in initial["architecture"]
    state["results"]["fit"] = initial
    added = dict(flow.defaults("refit", state, task), endpoint_skip=SKIP)
    refused(added, initial["checkpoint"], "changed architecture")


@pytest.mark.parametrize("before,after", [(None, SKIP), (SKIP, None), (SKIP, "unknown")])
def test_refit_keeps_the_endpoint_setting_and_refuses_changes(tmp_path, before, after):
    task, state = UniformToy(), state6(tmp_path)
    settings = flow.defaults("fit", state, task)
    assert "endpoint_skip" not in settings
    if before:
        settings["endpoint_skip"] = before
    flow.validate("fit", state, task, settings)
    state["results"]["fit"] = dict(checkpoint="first", settings=settings)
    refit = flow.defaults("refit", state, task)
    assert refit.get("endpoint_skip") == before
    flow.validate("refit", state, task, refit)
    if after:
        refit["endpoint_skip"] = after
    else:
        del refit["endpoint_skip"]
    with pytest.raises(ValueError, match="architecture|endpoint_skip"):
        flow.validate("refit", state, task, refit)


@pytest.mark.parametrize("task,reason", [
    (Toy(), "independent-uniform"),
    (source_codecs.AdjacentDifferences(UniformToy()), "independent-uniform"),
    (Vector(), "endpoint_skip requires a categorical task"),
])
def test_fit_rejects_an_undeclared_or_incompatible_source(tmp_path, task, reason):
    state = state6(tmp_path)
    settings = dict(flow.defaults("fit", state, task), endpoint_skip=SKIP)
    with pytest.raises(ValueError, match=reason):
        flow.validate("fit", state, task, settings)
    with pytest.raises(ValueError, match=reason):
        field.architecture(task, settings)


def test_only_the_native_representation_keeps_the_source_declaration(tmp_path):
    task = source_codecs.with_codecs(UniformToy())
    assert task.categorical_source == "independent-uniform"
    wrapped = task.codecs["adjacent-differences-v1"](task)
    assert getattr(wrapped, "categorical_source", None) is None
    state = state6(tmp_path)
    state.update(phase="fit", codec="native", pending=None)
    assert runtime._settings(state, task, "fit", {"endpoint_skip": SKIP})["endpoint_skip"] == SKIP
    state["codec"] = "custom"
    with pytest.raises(ValueError, match="codec"):
        flow.validate("fit", state, task, dict(flow.defaults("fit", state, task), endpoint_skip=SKIP))


@pytest.mark.parametrize("profile,protocol", [(4, 4), (5, 5), (5, 6), (6, 5)])
def test_endpoint_skip_requires_protocol_six(tmp_path, profile, protocol):
    state, task = state6(tmp_path), UniformToy()
    state["profile"] = floor_profile(profile)
    state["contract"]["discovery_protocol"] = protocol
    settings = dict(flow.defaults("fit", state, task), endpoint_skip=SKIP)
    with pytest.raises(ValueError, match="^endpoint_skip is a protocol 6 fit setting$"):
        flow.validate("fit", state, task, settings)


def test_legacy_training_cannot_enable_the_term_directly(tmp_path):
    state = state6(tmp_path)
    state["contract"]["discovery_protocol"] = 4
    settings = dict(FIT, endpoint_skip=SKIP, block_updates=4)
    rows = [dict(object=(0, 0, 0))]
    with pytest.raises(ValueError, match="protocol 6"):
        field.train(state, UniformToy(), settings, rows, [], None, lambda: 0, 0)


@pytest.mark.parametrize("overrides,reason", [
    (dict(endpoint_skip=None), "source-posterior-v1"),
    (dict(endpoint_skip="unknown"), "source-posterior-v1"),
    (dict(backend="mlp"), "endpoint_skip requires the transformer backend"),
])
def test_fit_rejects_bad_endpoint_settings(tmp_path, overrides, reason):
    state, task = state6(tmp_path), UniformToy()
    settings = dict(flow.defaults("fit", state, task), endpoint_skip=SKIP)
    settings.update(overrides)
    with pytest.raises(ValueError, match=reason):
        flow.validate("fit", state, task, settings)
    with pytest.raises(ValueError, match=reason):
        field.architecture(task, settings)


@pytest.mark.parametrize("overrides,reason", [
    (dict(sequence_heads=None), "endpoint_skip requires a stored sequence transformer"),
    (dict(backend="mlp"), "endpoint_skip requires the transformer backend"),
    (dict(categorical_sizes=None), "endpoint_skip requires a categorical task"),
    (dict(endpoint_skip="unknown"), "source-posterior-v1"),
])
def test_field_factory_rejects_incompatible_stored_architectures(overrides, reason):
    arch = dict(ARCH, endpoint_skip=SKIP)
    arch.update(overrides)
    with pytest.raises(ValueError, match=reason):
        field.make_field(arch, "cpu")


@pytest.mark.parametrize("problem,sizes", [
    (dict(KIND="sequence", LENGTH=2, ALPHABET=(-1, 1)), (2, 2)),
    (dict(KIND="graph", VERTICES=3), (2, 2, 2)),
    (dict(KIND="permutation", SIZE=3), (3, 2)),
])
def test_own_problem_prior_is_uniform_on_the_full_product(problem, sizes):
    task_type = own_problem.build_task(dict(problem, NAME="toy", reward=lambda obj: 0, REWARD_MAX=1))
    task = task_type({"name": "toy"})
    assert task.categorical_source == "independent-uniform"
    assert task.categorical_sizes == sizes
    states = list(itertools.product(*(range(size) for size in sizes)))
    counts = Counter(tuple(task.categorical_tokens(task.prior(seed))) for seed in range(12000))
    assert set(counts) == set(states)
    for state in states:
        assert counts[state] == pytest.approx(12000 / len(states), rel=0.12)


def test_campaign_report_shows_endpoint_skip_only_for_a_stored_setting(tmp_path):
    from test_core_host import brief

    runtime.create(tmp_path, dict(brief(7), discovery_protocol=6), development=True)
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)

    def record(action, settings):
        arch = field.architecture(UniformToy(), settings)
        state["history"].append(dict(action=action, settings=settings, result={"architecture": arch}))
        return runtime.floor_report(state)

    key = "flow_model.endpoint_skip"
    original = record("fit", FIT)
    assert key not in original
    state["history"][-1]["settings"] = dict(FIT, endpoint_skip=SKIP)
    assert runtime.floor_report(state) == original
    for action in ("fit", "refit"):
        enabled = record(action, dict(FIT, endpoint_skip=SKIP))
        assert enabled.pop(key) == dict(bound=None, registered_bound=None, waiver=None,
                                        selected=SKIP, observed=SKIP, used=SKIP)
        assert enabled == original
    # A later fresh fit can drop the option.
    assert record("fit", FIT) == original


# AgenticDD 1.1.0 (823cc85), including the census campaign's task-specific tool examples.
OPENING_SHA256 = "64a8e1fd16825dabe25f642d7cafb660c5b260a76eb6cc800dd956a39b67013f"
OPENING_TOKENS = 4000
TOOLS_SHA256 = "72f06727457ea97bf2bf32dcb7c9a14a3e7f11406954245bafec806adc5c5aa6"


def test_marvin_opening_matches_v1_1_0():
    text, receipt = prompt.load()
    assert hashlib.sha256(text.encode()).hexdigest() == OPENING_SHA256
    assert receipt["always_loaded_tokens"] == OPENING_TOKENS


def test_marvin_protocol_six_tools_match_v1_1_0(tmp_path, capsys):
    from test_marvin_acceptance import campaign, cli

    root = campaign(tmp_path, capsys, order=2, target=2, contract_overrides={
        "design_type": dict(name="sign-determinant", order=2, equivalence="labelled"),
    })
    request = cli(capsys, "request", root)
    assert digest(request["tools"]) == TOOLS_SHA256


def test_marvin_endpoint_setting_only_in_fit_reference():
    opening, _ = prompt.load()
    assert "endpoint_skip" not in opening
    assert prompt.STAGES["fit"] == prompt.STAGES["refit"] == "B5"
    reference = prompt.section("B5")
    assert "endpoint_skip" in reference and SKIP in reference
