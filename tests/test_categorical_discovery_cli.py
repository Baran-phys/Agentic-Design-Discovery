"""Contract-version and marvin-entry-point coverage for categorical discovery."""
import importlib.util
import json
from pathlib import Path

import pytest

from agenticdd import cli, contract, problems
from agenticdd.__main__ import main


def test_protocol_selects_sign_codec_and_keeps_historical_adapter():
    original = problems.example_contract("sign-determinant")
    original["task"]["order"] = 2
    historic = cli._task(original)
    task = cli._task(dict(original, discovery_protocol=2))
    assert not getattr(historic, "categorical_sizes", None)
    assert task.categorical_sizes == (2,) * 4
    sample = task.categorical_raw((0, 1, 0, 1))
    assert sample == [[-1, 1], [-1, 1]]
    assert list(task.categorical_tokens(sample)) == [0, 1, 0, 1]
    assert set(task.categorical_tokens(task.prior(7))) <= {0, 1}
    with pytest.raises(ValueError):
        task.categorical_raw((0, 2, 0, 0))


def test_staircase_codec_retains_raw_actions_before_repair():
    directory = Path(__file__).resolve().parents[1] / "examples/discovery/packages/h-vector"
    module = importlib.util.spec_from_file_location("staircase_codec_fixture", directory / "cf_h_vector.py")
    pkg = importlib.util.module_from_spec(module)
    module.loader.exec_module(pkg)
    spec = dict(name="h-vector", width=4, height=4, degree=3, equivalence="hilbert-function")
    assert not getattr(pkg.Task(spec), "categorical_sizes", None)
    task = pkg.Task(dict(spec, representation="categorical"))
    assert task.categorical_sizes == (5,) * 4
    raw = task.categorical_raw((1, 3, 0, 2))
    assert tuple(task.categorical_tokens(raw)) == (1, 3, 0, 2)
    assert task.decode(raw)["heights"] == [3, 2, 1, 0]


def test_contract_protocol_rejects_unknown_versions_and_kinds():
    c = problems.example_contract("sign-determinant")
    task = problems.get_task(c["task"])
    for value in (True, 2.0, "2", 4):
        with pytest.raises(ValueError, match="discovery_protocol"):
            contract.validate(dict(c, discovery_protocol=value), task)
    with pytest.raises(ValueError, match="terminal_utility"):
        contract.validate(dict(c, discovery_protocol=2), task)


def test_marvin_cli_categorical_capture_without_control_veto(tmp_path, capsys):
    def invoke(*args):
        main(list(map(str, args)))
        return json.loads(capsys.readouterr().out)

    wrapper = tmp_path / "input"
    files = invoke("discovery", "example", "sign-determinant", wrapper, "--train", "8", "--reference", "4")
    path = Path(files["contract"])
    c = json.loads(path.read_text())
    c.update(discovery_protocol=2, terminal_utility=dict(kind="best_score", arm="nft",
             target=1000, marginal_gain_threshold=0), comparison_arms=["frozen"],
             # Functional qualification of solver wiring with a permissive tolerance.
             capture_policy=dict(margin=0.95, min_valid_rate=0.8, max_copy_rate=0.85),
             budget=1000000, cheap_trials=1, baseline_trials=2, capture_trials=128)
    path.write_text(json.dumps(c))
    root = tmp_path / "run"
    state = invoke("create", root, "--contract", path, "--data", files["data"],
                   "--model", "external-qualification", "--development")
    assert state["policy_version"] == "categorical-mixture-nft-v1"
    assert state["capture_rule"] == "contract_tail"
    for action, settings in [("baseline", {}), ("fit", dict(updates=10, batch_size=8, width=16,
                                                            depth=1, lr=0.003))]:
        state = invoke("discovery", "step", root, action, "--settings", json.dumps(settings),
                       "--revision", state["revision"], "--forecast",
                       json.dumps(dict(expected_gain=0, rationale="Functional qualification")))
    config = json.dumps(dict(sampler="categorical", steps=2))
    quote = invoke("discovery", "preview", root, "capture", "--settings", config,
                   "--revision", state["revision"])
    assert quote["capture_plans"]["nft"]["can_pass_at_declared_trials"]
    state = invoke("discovery", "step", root, "capture", "--settings", config,
                   "--revision", state["revision"], "--forecast",
                   json.dumps(dict(expected_gain=0, rationale="Functional qualification")))
    assert state["phase"] == "search", state["capture"]
    receipt = cli.page(root, "capture", "nft")["rows"][0]
    assert receipt["fit"] == receipt["look"] == 1
    assert receipt["distribution"]["registration"]["plan_id"] == quote["capture_plans"]["nft"]["plan_id"]
    block = dict(radius=0.8, groups=2, group_size=6, iterations=2, lr=0.002, nft_beta=1,
                 nft_reference_coefficient=0.1)
    invoke("discovery", "step", root, "search", "--settings", json.dumps(block),
           "--revision", state["revision"], "--forecast",
           json.dumps(dict(expected_gain=0, rationale="Functional qualification")))
    saved = invoke("discovery", "evidence", root)
    capture_event = next(e for e in saved["history"] if e["action"] == "capture")
    assert len(bytes.fromhex(capture_event["capture_entropy"])) == 32
    assert saved["arms"]["nft"]["updates"] > 0
    assert saved["arms"]["frozen"]["updates"] == 0


def test_public_summary_reports_each_arms_capture_when_checkpoint_is_shared(tmp_path):
    from agenticdd import cycle
    from test_discovery_b_integration import create_case
    from test_discovery_cycle import CAPTURE, FIT, step

    _, advance, _ = create_case(tmp_path, "best_score", 100, baseline_trials=2,
                                cheap_trials=1, discovery_protocol=2, capture_trials=64, source_tolerance=0.1,
                                comparison_arms=["frozen"])
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        step(tmp_path, advance, action, settings)
    saved = cycle.state(tmp_path)
    panel = saved["capture"][-1]
    assert panel["arm_checkpoints"]["nft"] == panel["arm_checkpoints"]["frozen"]
    # Two equal numerical checkpoints can have different registered fitted corpora.
    panel["distribution_by_arm"]["frozen"] = dict(panel["distribution_by_arm"]["nft"], disposition="pass")
    panel["distribution_by_arm"]["nft"]["disposition"] = "inconclusive"
    summary = cycle._summary(saved)["capture"]["arms"]
    assert summary["nft"]["disposition"] == summary["nft"]["source_quality"] == "inconclusive"
    assert summary["frozen"]["disposition"] == summary["frozen"]["source_quality"] == "pass"


def test_python_cycle_binds_the_same_policy_as_cli_before_spending(tmp_path):
    from agenticdd import cycle
    from agenticdd.policy import FlowPolicy

    c = problems.example_contract("sign-determinant")
    c.update(discovery_protocol=2, terminal_utility=dict(kind="best_score", arm="nft",
             target=1000, marginal_gain_threshold=0), cheap_trials=1, baseline_trials=2)
    raw_task = problems.get_task(c["task"])
    data = problems.generate_data(raw_task, c["repair"], train=2, reference=2, seed=12)
    kwargs = dict(task=raw_task, policy=FlowPolicy())
    info = cycle.create(tmp_path, c, data, **kwargs, development=True)
    assert info["policy_version"] == "categorical-mixture-nft-v1"
    for action, settings in (("baseline", {}), ("fit", dict(updates=2, width=8, depth=1, batch_size=4, lr=.01))):
        info = cycle.advance(tmp_path, action, settings, expected_revision=info["revision"], **kwargs,
                             forecast=dict(expected_gain=0, rationale="Functional qualification"))
    quote = cycle.preview(tmp_path, "capture", dict(sampler="categorical", steps=2), **kwargs,
                          expected_revision=info["revision"])
    assert quote["affordable"] and cli._runtime(tmp_path)[1].version == info["policy_version"]
