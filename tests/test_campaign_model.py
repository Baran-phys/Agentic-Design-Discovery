import pytest

CS = pytest.importorskip("ConfigSpace")
pytest.importorskip("smac")


def test_conditional_smac_predictions_use_passing_utility_only():
    from agenticdd import campaign_model as model
    space = CS.ConfigurationSpace({"radius": (0.01, 0.9)})
    rows = [{"recipe": {"radius": x}, "gate_pass": passed, "utility": utility}
            for x, passed, utility in [(0.1, False, 1000), (0.2, False, 1000), (0.5, True, 2), (0.6, True, 3)]]
    cold = model.forecast(space, [], {"radius": 0.7}, seed=2)
    assert cold["conditional_utility"] is None
    f = model.forecast(space, rows, {"radius": 0.4}, seed=2)
    assert 2 <= f["conditional_utility"] <= 3
    assert 0 <= f["pass_probability"] <= 1
    assert model.diagnostics(space, rows[:2], seed=2)["trusted"] is False
    next_recipe = model.suggest(space, rows, seed=2)
    assert next_recipe["recipe"] not in [r["recipe"] for r in rows]
    assert next_recipe["acquisition"] >= 0


def test_smac_suggestions_respect_conditional_space_and_exhaustion():
    from agenticdd import campaign_model as model
    space = CS.ConfigurationSpace()
    a = CS.Categorical("method", ["midpoint", "pcfm"])
    b = CS.Categorical("constraint", ["a", "b"])
    space.add([a, b])
    space.add(CS.EqualsCondition(b, a, "pcfm"))
    rows = []
    for _ in range(3):
        choice = model.suggest(space, rows, seed=7)["recipe"]
        assert ("constraint" in choice) == (choice["method"] == "pcfm")
        rows.append(dict(recipe=choice, gate_pass=False, utility=0))
    with pytest.raises(ValueError, match="exhausted"):
        model.suggest(space, rows, seed=7)


def test_all_coordinates_fixed_keeps_forecast_and_exhausts_after_one_evaluation():
    from agenticdd import campaign_model as model
    space = CS.ConfigurationSpace()
    rows = [{"recipe": {}, "utility": 3, "gate_pass": True}]
    assert model.suggest(space, [], seed=17)["recipe"] == {}
    assert model.forecast(space, rows, {}, seed=17)["conditional_utility"] == 3
    with pytest.raises(ValueError, match="exhausted"):
        model.suggest(space, rows)


def test_null_query_is_never_an_adviser_suggestion():
    from agenticdd import development
    with pytest.raises(ValueError, match="recipe"):
        development.predict("missing-campaign", None)
