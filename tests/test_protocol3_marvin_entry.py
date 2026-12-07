"""Exercise a protocol 3 record objective through the external marvin's tool boundary."""

import json

import pytest

from agenticdd import contract as admission_contract, cycle, problems
from agenticdd.__main__ import main


def test_record_contract_rejects_batch_size_unusable_by_live_nft():
    c = problems.example_contract("sign-determinant")
    c.update(discovery_protocol=3,
             terminal_utility=dict(kind="best_score", arm="nft", target=48, marginal_gain_threshold=0),
             capture_policy=dict(best_of_k=1, score_bounds=[-1, 48], histogram_edges=[16]))
    with pytest.raises(ValueError, match="(batch size|best_of_k|group_size)"):
        admission_contract.validate(c, problems.get_task(c["task"]))


def test_learned_capture_cannot_reintroduce_the_validation_class_as_a_live_parent(tmp_path):
    from test_discovery_b_integration import create_case
    from test_discovery_cycle import CAPTURE, FIT, IntegerPolicy, step

    policy = IntegerPolicy()
    policy.validation_loss = lambda task, checkpoint, objects, seed: 1.0
    _, advance, _ = create_case(
        tmp_path, "best_score", 100, policy=policy, discovery_protocol=3,
        quality_bar=0, capture_score=0, baseline_trials=2, cheap_trials=1, capture_trials=128,
        fit_validation=dict(block_updates=2, patience=1),
        capture_policy=dict(best_of_k=2, histogram_edges=[7], score_bounds=[-1, 150],
                            margin=.95, min_valid_rate=0, max_copy_rate=1),
    )
    step(tmp_path, advance, "baseline")
    step(tmp_path, advance, "fit", dict(FIT, updates=8))
    state = cycle.state(tmp_path)
    heldout = state["training_validation"]["heldout_keys"][0]
    assert heldout not in state["arms"]["nft"]["archive"]
    policy.capture_draw = int(heldout) - 1  # The registered task's repair adds one.
    step(tmp_path, advance, "capture", CAPTURE)
    state = cycle.state(tmp_path)
    assert heldout not in state["public_buffer"]["representatives"]
    assert heldout not in state["arms"]["nft"]["archive"]


def test_continuous_first_witness_uses_validated_cfm_without_a_record_batch_contract(tmp_path):
    from agenticdd.policy import FlowPolicy

    c = problems.example_contract("cube21")
    c["task"].update(count=3, dimension=2, equivalence="relabeling")
    c.update(equivalence="relabeling", discovery_protocol=3,
             terminal_utility=dict(kind="first_witness", target=1, arm="nft", marginal_gain_threshold=0),
             baseline_trials=2, cheap_trials=1, capture_score=500000000, quality_bar=500000000,
             fit_validation=dict(block_updates=4, patience=2, relative_tolerance=.2),
             capture_trials=64, source_tolerance=1, capture_policy={"interim_every": 32,
             "min_valid_rate": 0, "max_copy_rate": 1})
    c["repair"]["steps"] = 0
    task = problems.get_task(c["task"])
    data = problems.generate_data(task, c["repair"], train=8, reference=2, seed=13)
    kwargs = dict(task=task, policy=FlowPolicy())
    state = cycle.create(tmp_path, c, data, **kwargs, development=True)
    for action, settings in (("baseline", {}),
                             ("fit", dict(width=16, heads=2, depth=1, updates=32, batch_size=4, lr=1e-7)),
                             ("capture", dict(sampler="midpoint", steps=2))):
        state = cycle.advance(tmp_path, action, settings, expected_revision=state["revision"],
                              forecast=dict(expected_gain=0, rationale="Functional qualification"), **kwargs)
    assert state["phase"] == "search"
    saved = cycle.state(tmp_path)
    assert saved["arms"]["nft"]["fit_lineage"][0]["validation"]["qualified"]
    panel = saved["capture"][-1]
    assert panel["capture_trials"] == 32
    assert "record_check" not in panel["distribution_by_arm"]["nft"]


def test_marvin_can_price_fit_capture_and_inspect_public_proposals(tmp_path, capsys):
    def cli(*args):
        main(list(map(str, args)))
        return json.loads(capsys.readouterr().out)

    campaign = tmp_path / "campaign"
    contract = problems.example_contract("sign-determinant")
    contract.update(
        discovery_protocol=3,
        terminal_utility=dict(kind="best_score", arm="nft", target=512, marginal_gain_threshold=0),
        repair={"steps": 0}, cheap_trials=1, baseline_trials=2,
        source_plan=dict(train=6, reference=2, evaluations_per_root=2, max_evaluations=48,
                         optimizer="OnePlusOne", continue_at_equal_cost=True, seed=37,
                         sizing=dict(pilot_roots=2, max_train=12, wall_seconds=15,
                                     cpu_seconds=15, cpu_threads=1, gpu_count=0, gpu_seconds=0)),
        fit_validation=dict(block_updates=8, patience=2, relative_tolerance=0.1),
        # A broad tolerance and an unattainable target isolate Marvin interface.
        capture_trials=256, capture_policy=dict(best_of_k=4, score_bounds=[-1, 512],
                histogram_edges=[0, 32], margin=0.95, interim_every=64,
                min_valid_rate=0.5, max_copy_rate=0.95),
        comparison_arms=["frozen"], budget=1000000,
    )
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract))
    state = cli("create", campaign, "--contract", path, "--development", "--model", "external-qa")
    assert state["policy_version"] == "categorical-mixture-nft-v1"
    assert state["nevergrad_comparison"]["available"]

    def model(name, call_id, arguments):
        request = cli("request", campaign)
        definitions = {t["name"]: t["input_schema"] for t in request["tools"]}
        assert name in definitions
        if "mode" in definitions[name]["required"]:
            arguments["mode"] = "live"
        packet = {"request_id": request["request_id"], "response": {"content": "", "tool_calls": [
            {"id": call_id, "name": name, "arguments": arguments}]}}
        reply = tmp_path / "response.json"
        reply.write_text(json.dumps(packet))
        cli("respond", campaign, reply)

    fit = dict(updates=64, batch_size=8, width=8, depth=1, lr=1e-6)
    sample = dict(sampler="categorical", steps=2)
    for action, settings in (("baseline", {}), ("fit", fit), ("capture", sample)):
        before = cycle.inspect(campaign)
        quote = cli("discovery", "preview", campaign, action, "--settings", json.dumps(settings),
                    "--revision", before["revision"])
        assert quote["affordable"] and cycle.inspect(campaign) == before
        model("advance_discovery", action, dict(action=action, settings=settings,
              expected_revision=before["revision"], forecast=dict(expected_gain=0, rationale="QA fixture")))
        after = cycle.inspect(campaign)
        assert after["revision"] == before["revision"] + 1
        assert 0 < after["spent"] - before["spent"] <= quote["reservation_upper_bound"]
    assert after["phase"] == "search"
    assert after["nevergrad_comparison"]["draws"] > 0
    snapshot = cycle.state(campaign)
    measurement = snapshot["source_sizing"]
    assert 6 < measurement["selected_train"] <= 12
    assert measurement["pilot_evaluations"] == 4 and measurement["seconds_per_root"] > 0
    fit_record = snapshot["arms"]["nft"]["fit_lineage"][0]
    validation = fit_record["validation"]
    assert validation["qualified"] and 16 <= validation["updates"] < fit["updates"]
    assert min(check["loss"] for check in validation["trace"]) == validation["best_loss"]
    assert validation["checkpoint"] == fit_record["checkpoint"]
    fitted_classes = {key for key, _ in fit_record["fitted_scores"]}
    split = snapshot["training_validation"]
    assert not fitted_classes.intersection(split["heldout_keys"])
    assert not fitted_classes.intersection(row["key"] for row in snapshot["data"]["reference"])
    panel = snapshot["capture"][-1]
    assert panel["capture_trials"] < contract["capture_trials"]
    assert len(panel["zero_rows"]) == panel["capture_trials"]
    group = panel["by_policy"][panel["arm_checkpoints"]["nft"]]
    assert len(group["rows"]) == len(panel["zero_rows"])
    assert all(r["seed"] == z["seed"] for r, z in zip(group["rows"], panel["zero_rows"]))
    archives = {name: set(arm["archive"]) for name, arm in snapshot["arms"].items()}
    zero_classes = {r["key"] for r in panel["zero_rows"] if r["valid"]}
    assert (zero_classes & archives["nft"]) - archives["frozen"]
    model("read_discovery_evidence", "rows", {"kind": "buffer", "offset": 0, "limit": 4})
    history = cli("request", campaign)["messages"]
    response = next(m for m in reversed(history) if m.get("tool_call_id") == "rows")
    result = json.loads(response["content"])
    assert len(result["rows"]) == 4 and result["total"] >= 4
    assert all(row.get("split") != "reference" for row in result["rows"])
    model("advance_discovery", "stale-capture", dict(action="capture", settings=sample,
          expected_revision=before["revision"], forecast=dict(expected_gain=0, rationale="Retry")))
    assert cycle.inspect(campaign) == after
    assert cycle.state(campaign)["public_buffer"]["occurrences"] == result["total"]
