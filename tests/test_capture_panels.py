"""Protocol 6 panels on a synthetic, fully known population."""

import json

import pytest

from agenticdd.contract import digest
from agenticdd.core import field, flow
from test_core_flow import BinarySites, distinct_rows
from test_marvin_numeric import state6


def synthetic_panel(tmp_path, monkeypatch, *, mode="gate", learned=1, control=-1, attempt=1, mixed=False):
    state = state6(tmp_path)
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    if mode:
        state["contract"].update(capture=mode, capture_margin=0)
    state["capture_attempts"] = attempt
    state["profile"].update(panel_draws=32, reference_runs_min=2, elite_reference_min=4)
    task = BinarySites()
    train = [dict(r, score=0) for r in distinct_rows(0, 3 if mode else 40)]
    data = state["results"]["acquire"]
    data.update(training=train, holdout=[], elite_reference=[
        dict(r, root=f"private-run-{i % 4}", key=f"private-key-{i}", score=(-1 if i < 4 else 1) if mixed else 0)
        for i, r in enumerate(distinct_rows(100, 8))
    ])
    state["results"]["fit"] = dict(
        complete=True, checkpoint="fixture", corpus=flow._store_corpus(state, train)
    )
    sampler = dict(steps=64, sampler="categorical", constraints={}, local_move="none")
    state["results"]["screen"] = dict(
        source_fit_checkpoint="fixture", selected_checkpoint="fixture", sampler=sampler,
        probe_radius=0.25, resolution_pass=True, activity_fraction=1, plausible=True,
    )
    state["launch_recipe"] = dict(sampler, radius=0.25)
    calls, observations = [], []

    def sample(self, task, blob, parent, radius, seeds, *args, **kwargs):
        assert len(seeds) == 1
        calls.append((parent, radius, seeds[0]))
        return [[[1] + [0] * 14]]

    def observe(raw, seed, *, stage, recipe, origin, sealed=False):
        assert stage == "capture"
        observations.append((origin, raw[0]))
        score = learned if origin["arm"] == "learned" else control
        return dict(score=score, key=str(raw[0]), object=raw[0], valid=score is not None,
                    sealed=False, origin=origin)

    monkeypatch.setattr(field, "load", lambda root, key: key)
    monkeypatch.setattr(field.Policy, "sample_many", sample)
    result = flow.execute("capture", state, task, flow.defaults("capture", state, task),
                          observe, lambda: 1000)
    return result, calls, observations


def test_legacy_panel_unchanged(tmp_path, monkeypatch):
    result, calls, _ = synthetic_panel(tmp_path, monkeypatch, mode=None)
    assert len(calls) == 32
    assert digest([result, calls]) == "4c713ec9f715d410773088a27ac65f4a79c268966328d7a7e43197d3f19ad03c"


@pytest.mark.parametrize("mode", ["evidence", "gate"])
def test_one_child_at_a_time_and_two_diagnostic_arms(tmp_path, monkeypatch, mode):
    result, calls, observations = synthetic_panel(tmp_path, monkeypatch, mode=mode)
    evidence = result["evidence"]
    assert result["panel_id"] == digest(evidence)
    assert "private-" not in json.dumps(evidence)
    n = result["draws"]
    assert 3 < n < 32 and result["decision"] == "pass"
    assert len(calls) == len(set(c[2] for c in calls)) == 2 * n
    assert all(c[1] == (1 if c[0] is None else 0.25) for c in calls)
    assert sum(c[0] is None for c in calls) == n
    assert len(observations) == 3 * n
    by_arm = {k: [(o, raw) for o, raw in observations if o["arm"] == k]
              for k in ("learned", "prior", "random_edit")}
    assert all(len(arm) == n for arm in by_arm.values())
    parents = [o["parent_key"] for o, _ in by_arm["learned"]]
    assert len(set(parents)) == 3 < n
    for (a, raw), (b, edit) in zip(by_arm["learned"], by_arm["random_edit"]):
        assert a["parent_key"] == b["parent_key"]
        parent = json.loads(a["parent_key"])
        assert sum(x != y for x, y in zip(parent, raw)) == sum(x != y for x, y in zip(parent, edit))
    process = evidence["process"]
    assert process["alpha"] == "1/40" and process["counts"]["wins"] == n
    assert evidence["reference_noise"] == 0
    assert evidence["reference_histogram"] == {"0": 8}
    arm = evidence["arms"]["learned"]
    assert arm["histogram"] == {"1": n} and arm["net_win"] == "1"
    assert arm["against_parent"] == dict(wins=n, ties=0, losses=0)
    assert arm["copies"] == 0 and arm["distinct_classes"] == 1 and arm["valid"] == n
    assert evidence["arms"]["prior"]["histogram"] == {"-1": n}
    assert evidence["arms"]["random_edit"]["net_win"] == "-1"


def test_invalid_rewards_and_controls_cannot_admit(tmp_path, monkeypatch):
    result, _, _ = synthetic_panel(tmp_path, monkeypatch, learned=None, control=1)
    assert result["decision"] == "worse" and result["draws"] < 32
    evidence = result["evidence"]
    arm = evidence["arms"]["learned"]
    assert arm["valid"] == arm["distinct_classes"] == 0
    assert arm["histogram"] == {"-1": result["draws"]}
    assert evidence["arms"]["prior"]["net_win"] == "1"


def test_ties_exhaust_the_budget_at_the_next_alpha(tmp_path, monkeypatch):
    result, _, _ = synthetic_panel(tmp_path, monkeypatch, learned=0, control=1, attempt=2)
    assert result["draws"] == 32 and result["decision"] == "inconclusive"
    assert result["evidence"]["process"]["alpha"] == "1/120"
    assert result["evidence"]["process"]["counts"]["ties"] == 32

def test_random_reference_comparisons_replay_with_replacement(tmp_path, monkeypatch):
    import random

    result, _, _ = synthetic_panel(tmp_path, monkeypatch, learned=0, mixed=True)
    evidence = result["evidence"]
    assert result["draws"] > 8
    rng = random.Random(evidence["reference_selection_seed"])
    wins = sum(rng.randrange(8) < 4 for _ in range(result["draws"]))
    assert 0 < wins < result["draws"]
    assert evidence["process"]["counts"]["wins"] == wins
    assert evidence["arms"]["learned"]["net_win"] == "0"
    assert evidence["reference_selection_seed"] != evidence["parent_selection_seed"]
