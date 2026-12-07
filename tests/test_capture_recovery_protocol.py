"""Exercise paid capture recovery through the host and the operator CLI."""
import json
import sqlite3
import subprocess
from functools import partial
from pathlib import Path

import pytest

from agenticdd import cycle
from agenticdd.__main__ import main
from test_discovery_admission import ROOT, signing_key, wheels
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, start, step


class ImprovingPolicy(IntegerPolicy):
    def __init__(self):
        super().__init__(capture_draw=0)
        self.previous = []

    def fit(self, task, objects, settings, seed, previous=None):
        self.previous.append(previous)
        if previous is not None:
            self.capture_draw = 9
        return super().fit(task, objects, settings, seed, previous)


def fail_first_capture(root, budget=20_000):
    advance, _, policy = start(root, policy=ImprovingPolicy(), baseline_trials=4,
                               cheap_trials=1, capture_trials=4, budget=budget)
    step(root, advance, "baseline")
    step(root, advance, "fit", FIT)
    failed = step(root, advance, "capture", CAPTURE)
    assert failed["phase"] == "capture_failed" and failed["spent"] == 34
    return advance, policy, failed


@pytest.mark.parametrize(("action", "settings"), [
    ("stop", {}), ("refit", FIT), ("capture", dict(CAPTURE, steps=3)),
    ("search", SEARCH),
])
def test_closed_gate_rejects_unadvised_spending_and_exit(tmp_path, action, settings):
    advance, _, failed = fail_first_capture(tmp_path)
    with pytest.raises(ValueError):
        step(tmp_path, advance, action, settings)
    assert cycle.inspect(tmp_path) == failed


def test_smac_refit_must_use_previous_checkpoint_and_repeat_registered_capture(tmp_path, capsys):
    advance, policy, failed = fail_first_capture(tmp_path)
    main(["discovery", "suggest-refit", str(tmp_path), "--revision", str(failed["revision"])])
    advice = json.loads(capsys.readouterr().out)
    assert cycle.suggest_refit(tmp_path, failed["revision"]) == advice
    assert advice["revision"] == failed["revision"]
    assert advice["capture_settings"] == CAPTURE
    assert advice["settings"]["width"] == FIT["width"] and advice["settings"]["depth"] == FIT["depth"]
    assert cycle.inspect(tmp_path)["spent"] == failed["spent"]
    with pytest.raises(ValueError):
        step(tmp_path, advance, "refit", dict(advice["settings"], lr=advice["settings"]["lr"] / 2))
    after_fit = step(tmp_path, advance, "refit", advice["settings"])
    assert after_fit["spent"] - failed["spent"] == advice["settings"]["updates"]
    assert policy.previous == [None, "fit-1"]
    with pytest.raises(ValueError):
        step(tmp_path, advance, "capture", dict(CAPTURE, steps=3))
    with pytest.raises(ValueError):
        step(tmp_path, advance, "stop", {})
    assert cycle.inspect(tmp_path)["spent"] == after_fit["spent"]
    passed = step(tmp_path, advance, "capture", advice["capture_settings"])
    assert passed["phase"] == "search" and passed["spent"] - after_fit["spent"] == 24
    assert [entry["passes"]["nft"] for entry in cycle.evidence(tmp_path)["capture"]] == [False, True]


@pytest.mark.parametrize("decline", [True, False])
def test_budget_decision_is_operator_only_and_preserves_contract(tmp_path, capsys, decline):
    advance, _, failed = fail_first_capture(tmp_path, budget=35)
    result = cycle.suggest_refit(tmp_path, failed["revision"])
    request = result["budget_review"]
    request_id = request["request_id"]
    assert request["required"] > request["remaining"] == 1
    panel = request["last_capture"]
    assert panel["arm"] == "nft" and panel["fit_round"] == 1
    assert panel["qualifying_draws"] == 0 and panel["capture_trials"] == 4
    assert panel["source_rate"] == 1 and panel["zero_rate"] == panel["baseline_rate"] == 0
    assert cycle.suggest_refit(tmp_path, failed["revision"]) == result
    with pytest.raises(ValueError):
        cycle.review_budget(tmp_path, "wrong-id", additional_units=1000)
    before = cycle.inspect(tmp_path)
    flags = ["--decline"] if decline else ["--additional-units", str(request["required"] - 1)]
    main(["discovery", "review-budget", str(tmp_path), "--request-id", request_id, *flags])
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["spent"] == before["spent"]
    assert cycle.state(tmp_path)["contract"]["budget"] == 35
    if decline:
        assert reviewed["remaining"] == 1 and reviewed["stop_reason"]
        with pytest.raises(ValueError):
            step(tmp_path, advance, "refit", FIT)
    else:
        assert reviewed["remaining"] == request["required"]
        advice = cycle.suggest_refit(tmp_path, reviewed["revision"])
        step(tmp_path, advance, "refit", advice["settings"])
        assert step(tmp_path, advance, "capture", advice["capture_settings"])["phase"] == "search"
        remaining = cycle.inspect(tmp_path)["remaining"]
        try:
            cycle.review_budget(tmp_path, request_id, additional_units=request["required"] - 1)
        except ValueError:
            pass
        assert cycle.inspect(tmp_path)["remaining"] == remaining


def test_unaffordable_recapture_retry_requests_only_its_cost(tmp_path, monkeypatch):
    advance, policy, failed = fail_first_capture(tmp_path, budget=59)
    advice = cycle.suggest_refit(tmp_path, failed["revision"])
    step(tmp_path, advance, "refit", advice["settings"])
    def broken_worker(*args, **kwargs):
        raise RuntimeError("capture worker failed")
    with monkeypatch.context() as m:
        m.setattr(policy, "sample", broken_worker)
        with pytest.raises(RuntimeError, match="worker failed"):
            step(tmp_path, advance, "capture", CAPTURE)
    held = step(tmp_path, advance, "capture", CAPTURE)
    assert held["phase"] == "awaiting_budget_review" and held["remaining"] == 0
    request = held["budget_review"]
    assert request["required"] == 24 and request["resume_phase"] == "capture"
    cycle.review_budget(tmp_path, request["request_id"], additional_units=24)
    assert step(tmp_path, advance, "capture", CAPTURE)["phase"] == "search"
    assert policy.previous == [None, "fit-1"]


def test_reopen_old_failed_capture_uses_existing_lineage_without_rewriting_history(tmp_path):
    _, _, failed = fail_first_capture(tmp_path)
    # A v1 campaign already persisted its fit lineage and capture panel, but no
    # recovery or operator budget information. Reopen that storage shape.
    with sqlite3.connect(tmp_path / "discovery.sqlite3") as db:
        state = json.loads(db.execute("SELECT body FROM campaign WHERE id=1").fetchone()[0])
        for name in ("capture_recovery", "budget_review", "budget_decisions"):
            state.pop(name, None)
        db.execute("UPDATE campaign SET body=? WHERE id=1", (json.dumps(state).encode(),))
    old_history = state["history"]
    advice = cycle.suggest_refit(tmp_path, failed["revision"])
    assert advice["capture_settings"] == CAPTURE
    assert advice["settings"]["batch_size"] == FIT["batch_size"]
    assert cycle.state(tmp_path)["history"] == old_history
    assert cycle.inspect(tmp_path)["spent"] == failed["spent"]


def test_interrupted_recapture_commits_the_original_reservation_once(tmp_path, monkeypatch):
    advance, policy, failed = fail_first_capture(tmp_path)
    advice = cycle.suggest_refit(tmp_path, failed["revision"])
    fitted = step(tmp_path, advance, "refit", advice["settings"])
    with monkeypatch.context() as m:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt("lost recapture worker")
        m.setattr(policy, "sample", interrupt)
        with pytest.raises(KeyboardInterrupt):
            step(tmp_path, advance, "capture", advice["capture_settings"])
    pending = cycle.inspect(tmp_path)
    assert pending["available_actions"] == ["recover"]
    assert pending["spent"] == fitted["spent"] + 24
    recovered = step(tmp_path, advance, "recover", {})
    assert recovered["phase"] == "search" and recovered["spent"] == pending["spent"]
    assert recovered["pending"] is None
    history = cycle.evidence(tmp_path)["history"]
    event = history[-1]
    assert event["settings"] == CAPTURE and event["recovered"] and event["charged"] == 24
    assert sum(e.get("id") == event["id"] for e in history) == 1


@pytest.mark.parametrize(("threshold", "phase"), [(0, "capture_saturated"), (10**9, "capture_inconclusive")])
def test_real_determinant_cli_requires_recovery_before_final_report(tmp_path, capsys, threshold, phase):
    def cli(*args):
        main(["discovery", *map(str, args)])
        return json.loads(capsys.readouterr().out)

    files = cli("example", "sign-determinant", tmp_path / "inputs", "--train", 2, "--reference", 2)
    config = Path(files["contract"])
    contract = json.loads(config.read_bytes())
    # Every score reaches zero and every score falls below a billion.
    contract.update(capture_score=threshold, baseline_trials=4, cheap_trials=1, capture_trials=2,
                    quality_bar=10**9, budget=20000)
    config.write_text(json.dumps(contract))
    root = tmp_path / "run"
    state = cli("create", root, config, files["data"])
    def paid(stage, settings):
        return cli("step", root, stage, "--revision", state["revision"], "--settings", json.dumps(settings))
    for stage, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE)):
        state = paid(stage, settings)
    assert state["phase"] == phase
    advice = cli("suggest-refit", root, "--revision", state["revision"])
    state = paid("refit", advice["settings"])
    state = paid("capture", advice["capture_settings"])
    assert state["phase"] == phase
    assert state["fit_rounds"] == 2 and state["iterations"] == 0
    assert state["capture"]["source_rate"] == state["capture"]["zero_rate"] == int(threshold == 0)
    cli("attach", root, "--model", "external-fixture", "--max-steps", 5)
    request = cli("request", root)
    assert "suggest_capture_refit" in {tool["name"] for tool in request["tools"]}
    assert "review_budget" not in {tool["name"] for tool in request["tools"]}
    packet = tmp_path / "response.json"
    packet.write_text(json.dumps({"request_id": request["request_id"],
                                  "response": {"content": "Finished.", "tool_calls": []}}))
    with pytest.raises(SystemExit) as blocked:
        cli("respond", root, packet)
    assert blocked.value.code == 1
    assert "stop" in capsys.readouterr().err
    assert cli("status", root)["status"] != "completed"


def test_frozen_designated_arm_preserves_witness_objective_and_requires_nft_recapture(tmp_path, monkeypatch, wheels):
    from agenticdd import admission
    from agenticdd.contract import encoded

    full = [[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]]
    medium = [[-1,1,1,1], *full[1:]]
    low = [[1,1,1,1]] * 4
    novel = [[-v for v in medium[0]], *medium[1:]]

    class SplitPolicy(IntegerPolicy):
        def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
            self.samples.append((checkpoint, zero))
            if zero:
                return low
            if parent is not None:
                return full if len(self.fits) == 4 else novel
            if len(self.fits) == 2:
                return low if checkpoint == "fit-1" else full
            if len(self.fits) == 3:
                return medium if checkpoint == "fit-1" else low
            return medium

    contract = json.loads((ROOT / "examples/discovery/packages/sign-determinant/contract.json").read_text())
    contract.update(task=dict(name="sign-determinant", order=4, equivalence="labelled"), equivalence="labelled",
                    objective="Absolute determinant of four labelled sign rows", hard_constraints="Four by four sign matrix",
                    known_bounds=dict(upper_score=16), repair=dict(steps=0), quality_bar=8, capture_score=8,
                    seed=0, baseline_trials=1, cheap_trials=1, capture_trials=2, source_tolerance=0., budget=10**6,
                    terminal_utility=dict(kind="best_score", arm="frozen", target=16, marginal_gain_threshold=0),
                    comparison_arms=["frozen"])
    wheel = next(w for w in wheels if "sign_determinant" in w.name)
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    packet = tmp_path / "fixture-approval"
    packet.write_bytes(encoded(admission.approval_payload(wheel, contract)))
    subprocess.run(["ssh-keygen", "-Y", "sign", "-q", "-f", key, "-n", admission.NAMESPACE, packet], check=True)
    receipt = admission.admit(wheel, contract, str(packet) + ".sig", tmp_path / "registry")
    task = admission.resolve(contract, receipt)
    root = tmp_path / "campaign"
    data = {"train": [{"root": "t", "object": {"matrix": medium}}],
            "reference": [{"root": "r", "object": {"matrix": list(reversed(medium))}}]}
    policy = SplitPolicy()
    initial = cycle.create(root, contract, data, task=task, policy=policy)
    assert initial["approval_status"] == "signed"
    advance = partial(cycle.advance, root, task=task, policy=policy)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH), ("refit", FIT)):
        step(root, advance, action, settings)
    initial_frozen = cycle.state(root)["arms"]["frozen"]
    failed = step(root, advance, "capture", CAPTURE)
    assert failed["capture"]["passes"] == {"frozen": False, "nft": True}
    assert failed["phase"] == "capture_failed" and failed["utility"] == 8
    for expected_phase, nft_pass in (("capture_failed", False), ("search", True)):
        advice = cycle.suggest_refit(root, failed["revision"])
        step(root, advance, "refit", advice["settings"])
        n_samples = len(policy.samples)
        failed = step(root, advance, "capture", advice["capture_settings"])
        assert len(policy.samples) - n_samples == 6  # Two draws each for the two checkpoints and zero field.
        assert failed["capture"]["passes"] == {"frozen": True, "nft": nft_pass}
        assert failed["phase"] == expected_phase
        assert failed["utility"] == 8 and failed["stop_reason"] is None
        retained = cycle.state(root)["arms"]["frozen"]
        for field in ("checkpoint", "reference", "fit_lineage", "updates"):
            assert retained[field] == initial_frozen[field]
    endpoint = cycle.state(root)["arms"]["nft"]["endpoint"]
    assert endpoint["certified_best"] == 16 and endpoint["certificates"][-1]["arm"] == "nft"
    nft = cycle.replay_certificate(root, len(endpoint["certificates"]) - 1, arm="nft")
    assert nft["verified"] and (nft["stage"], nft["arm"], nft["score"]) == ("capture", "nft", 16)
    reached = step(root, advance, "search", dict(SEARCH, iterations=1))
    assert reached["phase"] == "target_reached" and reached["utility"] == 16
    final = cycle.state(root)["certificates"][-1]
    result = cycle.replay_certificate(root, len(cycle.state(root)["certificates"]) - 1, arm="campaign")
    assert result["verified"] and (final["stage"], final["arm"], result["score"]) == ("search", "frozen", 16)
