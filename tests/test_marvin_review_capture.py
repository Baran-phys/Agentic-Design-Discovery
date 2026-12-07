"""Regression cases for the global histogram decision in formal capture."""

import json

import numpy as np
import pytest
from scipy.stats import chi2

from agenticdd.marvin import numeric_capture, prompt
from agenticdd.marvin.numeric import project


def policy():
    # Historical campaigns retain the chi-square policy reviewed at 395087de.
    data = json.loads((prompt.ROOT / "floors.json").read_bytes())
    data["capture"].pop("resamples", None)
    data["capture"].update(
        margin={"multiplier": 2.0},
        histogram_test={
            "rule": "covariance_chi_square",
            "alpha": 0.05,
            "bin_expected_count_min": 5,
        },
    )
    return data


def reference(per_run):
    return [
        {"root": run, "score": score}
        for run, counts in enumerate(per_run)
        for score, count in enumerate(counts)
        for _ in range(count)
    ]


def sample(counts):
    return [
        {"valid": True, "key": f"draw-{score}-{i}", "score": score}
        for score, count in enumerate(counts)
        for i in range(count)
    ]


def twenty_runs():
    # The run composition changes in the first and last bins. At the six
    # interior boundaries relevant to the isolated dip it is constant.
    return reference([[20 + d, *([20] * 8), 20 - d] for d in [5, -5] * 10])


@pytest.mark.parametrize(
    ("counts", "expected", "old_max_above_two"),
    [
        ([100, 100, 100, 100, 100, 111, 78, 111, 100, 100], "pass", True),
        ([114, 86] * 5, "fail", False),
    ],
)
def test_global_shape_decides_even_when_per_bin_veto_would_disagree(
    counts, expected, old_max_above_two
):
    out = numeric_capture.decide(
        twenty_runs(), sample(counts), set(), project(policy()), seed=17
    )
    assert out["guards_passed"] and out["mmd"] < out["mmd_margin"]
    assert not out["upper_tail_dominance"]
    assert (
        bool(max(abs(row["pull"]) for row in out["bin_pulls"]) > 2) is old_max_above_two
    )
    assert out["decision"] == expected
    test = out["histogram_test"]
    assert test["degrees_of_freedom"] == 9
    assert test["critical_value"] == pytest.approx(chi2.ppf(0.95, 9))
    assert test["p_value"] == pytest.approx(chi2.sf(test["statistic"], 9))
    assert test["passed"] == (expected == "pass")


def test_two_bin_normalized_statistic_is_one_contrast_with_run_uncertainty():
    # Replacing 32 of 512 score-one draws by score-zero draws changes the
    # fraction in the first bin by 1/16. The second bin changes by -1/16
    # exactly, so the two differences supply one independent contrast.
    ref = reference([[40, 60], [60, 40]] * 10)
    out = numeric_capture.decide(
        ref, sample([288, 224]), set(), project(policy()), seed=417
    )
    test = out["histogram_test"]
    reference_variance = out["bin_pulls"][0]["reference_sigma"] ** 2
    assert reference_variance > 0
    expected = (1 / 16) ** 2 / (0.25 / 512 + reference_variance)
    assert test["statistic"] == pytest.approx(expected)
    assert test["degrees_of_freedom"] == 1
    assert test["critical_value"] == pytest.approx(3.841458820694124)


def test_histogram_admission_is_invariant_to_all_display_band_and_binning_settings():
    first = policy()
    second = policy()
    second["report"].update(pull_bands=[20, 200], bin_expected_count_min=10000)
    ref = twenty_runs()
    draws = sample([100, 100, 100, 100, 100, 111, 78, 111, 100, 100])
    a, b = [
        numeric_capture.decide(ref, draws, set(), project(p), seed=17)
        for p in (first, second)
    ]
    assert a["decision"] == b["decision"]
    assert a["histogram_test"] == b["histogram_test"]
    assert a["bin_pulls"] == b["bin_pulls"]


def test_alpha_is_owned_by_capture_and_changes_only_the_chi_square_threshold():
    ordinary, strict = policy(), policy()
    strict["capture"]["histogram_test"]["alpha"] = 0.01
    ref = twenty_runs()
    draws = sample([114, 86] * 5)
    results = [
        numeric_capture.decide(ref, draws, set(), project(p), seed=17)
        for p in (ordinary, strict)
    ]
    a, b = [r["histogram_test"] for r in results]
    assert a["statistic"] == pytest.approx(b["statistic"])
    assert a["degrees_of_freedom"] == b["degrees_of_freedom"] == 9
    assert a["critical_value"] < a["statistic"] < b["critical_value"]
    assert [r["decision"] for r in results] == ["fail", "pass"]


def test_siblings_from_four_launch_resets_supply_four_independent_clusters():
    # The 128 dependent children in each launch share their parent's conditions.
    # Within each of the four independent clusters use an extreme composition,
    # whose between-cluster variance is much larger than the iid sampling variance.
    ref = reference([[50, 50]] * 20)
    draws = []
    for cluster, count_zero in enumerate([40, 104, 40, 104]):
        rows = sample([count_zero, 128 - count_zero])
        draws.extend(
            dict(row, key=f"{cluster}:{row['key']}", launch_reset=cluster)
            for row in rows
        )
    out = numeric_capture.decide(ref, draws, set(), project(policy()), seed=4)
    joint = out["histogram_test"]
    fractions = np.array([40, 104, 40, 104]) / 128
    variance = fractions.var(ddof=1) / 4
    expected = (fractions.mean() - 0.5) ** 2 / variance
    assert joint["sample_clusters"] == 4
    assert joint["sample_covariance"] == "launch_reset"
    assert joint["degrees_of_freedom"] == 1
    assert joint["statistic"] == pytest.approx(expected)


def test_normalized_shape_reports_rank_of_the_supported_contrasts():
    # The reference runs and every launch keep bin 2 at exactly one half.
    # All measured uncertainty is in the single contrast of bins 0 and 1.
    ref = reference([[24, 26, 50], [26, 24, 50]] * 10)
    draws = []
    for cluster, z in enumerate([22, 46, 22, 46]):
        draws.extend(
            dict(row, key=f"{cluster}:{row['key']}", launch_reset=cluster)
            for row in sample([z, 64 - z, 64])
        )
    out = numeric_capture.decide(ref, draws, set(), project(policy()), seed=77)
    joint = out["histogram_test"]
    assert joint["degrees_of_freedom"] == 1
    assert joint["critical_value"] == pytest.approx(chi2.ppf(0.95, 1))
    # A displacement off the measured contrast has no estimable uncertainty.
    for row in draws:
        if row["score"] == 2:
            row["score"] = -1
    unsupported = numeric_capture.decide(ref, draws, set(), project(policy()), seed=77)
    assert not unsupported["histogram_test"]["passed"]
    assert not unsupported["passed"]


def test_marvin_can_read_the_decisive_joint_numbers_after_capture(tmp_path):
    from agenticdd.core import cli, runtime
    from test_core_host import brief

    runtime.create(tmp_path, {**brief(7), "discovery_protocol": 6}, development=True)
    ref = twenty_runs()
    draws = sample([114, 86] * 5)
    result = numeric_capture.decide(ref, draws, set(), project(policy()), seed=17)

    # This fixture settles a measured statistic in the ledger. It does not claim
    # a campaign fit or capture admission on these synthetic reward vectors.
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["results"]["capture"] = result
        event = {"action": "capture", "revision": 1, "phase": "refit", "result": result}
        db.execute(
            "INSERT INTO events VALUES(?,?,?)", (1, "capture", json.dumps(event))
        )
        state["revision"] = 1
        runtime._save(db, state)
    handlers = cli.handlers(tmp_path)
    viewed = handlers["inspect_discovery"]()["results"]["capture"]
    archived = handlers["read_history"](stage="capture")["rows"][0]["result"]
    for row in (viewed, archived):
        assert row["histogram_test"] == result["histogram_test"]
        assert row["mmd"] == result["mmd"] and row["mmd_margin"] == result["mmd_margin"]
    assert runtime.inspect(tmp_path)["revision"] == 1


def test_archived_per_bin_policy_preserves_original_capture_behavior():
    legacy = project(policy())
    legacy.pop("histogram_test", None)
    legacy.update(pull_bound=2)
    result = numeric_capture.decide(
        twenty_runs(),
        sample([100, 100, 100, 100, 100, 111, 78, 111, 100, 100]),
        set(),
        legacy,
        seed=17,
    )
    assert result["decision"] == "fail" and not result["pulls_within"]


def test_single_reward_support_preserves_guarded_capture():
    ref = reference([[100]] * 20)
    draws = sample([512])
    result = numeric_capture.decide(ref, draws, set(), project(policy()), seed=4)
    assert result["passed"] and result["histogram_test"]["degrees_of_freedom"] == 0
    assert result["mmd"] == 0
    copied = numeric_capture.decide(
        ref, draws, {row["key"] for row in draws}, project(policy()), seed=4
    )
    assert not copied["passed"] and not copied["guards_passed"]
