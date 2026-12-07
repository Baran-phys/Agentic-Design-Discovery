"""Marvin decisions after the capture gate opens on a public-buffer contract."""
from agenticdd import cycle, training_validation
from test_discovery_b_integration import create_case
from test_discovery_cycle import CAPTURE, FIT, SEARCH, IntegerPolicy, step


class DistinctControl(IntegerPolicy):
    def validation_loss(self, task, checkpoint, objects, seed):
        # The first block in each phase improves, then the held-out loss plateaus.
        return 1 / min(len(self.fits), 4)

    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False):
        if zero:
            return 45
        return super().sample(task, checkpoint, parent, radius, seed, sampler, steps, constraints)


def qualified(campaign):
    policy = DistinctControl()
    _, advance, _ = create_case(
        campaign, "best_score", 500, policy=policy, discovery_protocol=3,
        quality_bar=20, capture_score=0, baseline_trials=2, cheap_trials=1, capture_trials=128,
        fit_validation=dict(block_updates=2, patience=1, relative_tolerance=.4),
        capture_policy=dict(best_of_k=4, histogram_edges=[145], score_bounds=[-1, 500],
                            margin=.95, min_valid_rate=0, max_copy_rate=1),
    )
    fit = dict(FIT, updates=12)
    step(campaign, advance, "baseline")
    step(campaign, advance, "fit", fit)
    result = step(campaign, advance, "capture", CAPTURE)
    assert result["phase"] == "search"
    return advance, policy, result


def test_marvin_can_refit_on_a_captured_control_and_keep_a_qualified_policy(tmp_path):
    advance, policy, summary = qualified(tmp_path)
    state = cycle.state(tmp_path)
    arm = state["arms"]["nft"]
    assert arm["promoted"] == {}
    assert state["public_buffer"]["representatives"]["46"]["origin"]["arm"] == "zero_field"
    assert {"refit", "search"} <= set(summary["available_actions"])
    fit_before = len(policy.fits)
    step(tmp_path, advance, "refit", dict(FIT, updates=12))
    assert any(46 in batch for batch in policy.fits[fit_before:])
    assert cycle.inspect(tmp_path)["phase"] == "capture"


def test_marvin_can_keep_searching_after_own_archive_promotions(tmp_path):
    advance, _, _ = qualified(tmp_path)
    for _ in range(2):
        result = step(tmp_path, advance, "search", SEARCH)
        assert cycle.state(tmp_path)["arms"]["nft"]["promoted"]
        assert result["phase"] == "search"
        assert {"search", "refit"} <= set(result["available_actions"])


def test_refit_requires_a_changed_actual_corpus_and_a_passing_gate(tmp_path):
    qualified(tmp_path)
    state = cycle.state(tmp_path)
    arm = state["arms"]["nft"]
    scores = [[r["key"], r["score"]] for r in training_validation.fit_rows(state, "nft")]
    arm["fit_lineage"][-1]["fitted_scores"] = scores
    assert "refit" not in cycle._actions(state)
    # A better representative of the same canonical class changes the fit reference.
    state["public_buffer"]["representatives"]["46"]["score"] += 1
    assert "refit" in cycle._actions(state)
    # Previously settled protocol-3 search blocks can still have the old forced-refit phase.
    state.update(phase="refit", iterations=1)
    assert {"refit", "search"} <= set(cycle._actions(state))
    state["validation_extension"] = {"initial": False}
    assert cycle._actions(state) == ["refit"]
    state["phase"] = "capture_failed"
    assert cycle._actions(state) == []
