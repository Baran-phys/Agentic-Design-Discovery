"""Exercise preview, raw-scale prediction and history validation on the fixed panel."""

import pytest

from agenticdd.recipe_adviser import predict, suggest


def history(utilities):
    return [dict(radius=radius, utility=utility) for radius, utility in zip((0.01, 0.14, 0.28), utilities)]


def test_first_three_design_points_are_distinct_and_predictions_abstain():
    pytest.importorskip("smac")
    rows = []
    for _ in range(3):
        proposal = suggest(rows, seed=7, limit=4)
        assert proposal == suggest(rows.copy(), seed=7, limit=4)
        assert 0.01 <= proposal["radius"] <= 0.28
        assert proposal["radius"] not in [row["radius"] for row in rows]
        assert proposal["predicted_utility"] is None
        assert proposal["surrogate_std"] is None
        assert proposal["status"] == "insufficient_history"
        rows.append(dict(radius=proposal["radius"], utility=-3.0))
    result = suggest(rows, seed=7, limit=4)
    assert result["radius"] not in [row["radius"] for row in rows]
    assert result["predicted_utility"] == pytest.approx(-3)
    assert result["surrogate_std"] == pytest.approx(0.0, abs=1e-8)
    rows.append(dict(radius=result["radius"], utility=-3.0))
    with pytest.raises(ValueError, match="limit"):
        suggest(rows, seed=7, limit=4)


def test_external_history_fits_same_raw_utility_model_for_advice_and_prediction():
    pytest.importorskip("smac")
    rows = history([-12.0, 0.0, 40.0])
    high = predict(rows, radius=0.28, seed=7)
    low = predict(rows, radius=0.01, seed=7)
    assert low["predicted_utility"] < high["predicted_utility"]
    assert low["distinct_radii"] == high["distinct_radii"] == 3
    assert high["uncertainty_kind"] == "uncalibrated_forest_tree_standard_deviation"
    assert high["surrogate_std"] >= 0
    shifted = predict(history([88.0, 100.0, 140.0]), radius=0.28, seed=7)
    assert shifted["predicted_utility"] == pytest.approx(high["predicted_utility"] + 100)
    assert shifted["surrogate_std"] == pytest.approx(high["surrogate_std"])
    proposal = suggest(rows, seed=7, limit=16)
    assert proposal == suggest(rows.copy(), seed=7, limit=16)
    assert "Acquisition Function Maximizer" in proposal["origin"]
    prediction = predict(rows, radius=proposal["radius"], seed=7)
    assert proposal["predicted_utility"] == pytest.approx(prediction["predicted_utility"])
    assert proposal["surrogate_std"] == pytest.approx(prediction["surrogate_std"])
    reversed_labels = suggest(history([40.0, 0.0, -12.0]), seed=7, limit=16)
    assert reversed_labels["radius"] < proposal["radius"]


@pytest.mark.parametrize("radius", [0.0099, 0.2801, float("nan"), True])
def test_prediction_validates_radius_even_at_cold_start(radius):
    with pytest.raises(ValueError, match="radius"):
        predict([], radius=radius, seed=7)


def test_repeated_measurement_of_same_fixed_panel_cannot_supply_extra_evidence():
    with pytest.raises(ValueError, match="duplicate"):
        predict(history([4, 5]) + [dict(radius=0.01, utility=4)], radius=0.21, seed=7)
    with pytest.raises(ValueError, match="utility"):
        predict([dict(radius=0.01, utility=float("inf"))], radius=0.21, seed=7)


def test_failed_radii_are_skipped_without_becoming_model_observations():
    pytest.importorskip("smac")
    cold = suggest([], seed=7, limit=8)
    fresh = suggest([], seed=7, limit=8, exclude=[cold["radius"]])
    assert fresh["radius"] != cold["radius"]
    assert fresh["distinct_radii"] == 0
    rows = history([0, 0.5, 1])
    first = suggest(rows, seed=7, limit=8)
    next_one = suggest(rows, seed=7, limit=8, exclude=[first["radius"]])
    assert next_one["radius"] != first["radius"]
    assert next_one["distinct_radii"] == len(rows)
    assert next_one["predicted_utility"] == pytest.approx(predict(rows, seed=7, radius=next_one["radius"])["predicted_utility"])
