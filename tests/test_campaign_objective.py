from copy import deepcopy
import pytest


def campaign(kind):
    return {"contract": {"budget": 30, "quality_bar": "5/3",
                        "terminal_utility": {"kind": kind, "arm": "nft", "marginal_gain_threshold": 0.1}},
            "data": {"train": [{"key":"train","valid":True,"score":1}],
                     "reference": [{"key":"ref","valid":True,"score":77}]},
            "baseline": {"rows": [{"key":"cheap","valid":True,"score":"4/3"}]},
            "arms": {"nft":{"archive":{}}, "shuffled":{"archive":{"control":{"score":55}}}},
            "spent":8, "phase":"search", "revision":1}


def test_terminal_archive_scope_and_exact_rational_endpoint():
    from agenticdd import campaign_objective as o
    states = [campaign(k) for k in ("best_score","first_witness","new_classes")]
    assert [o.value(s) for s in states] == ["4/3",0,0]
    for s in states:
        s["arms"]["nft"]["archive"] = {"x":{"score":"7/4"},"ref":{"score":"5/3"},"weak":{"score":"3/2"}}
    assert [o.value(s) for s in states] == ["7/4",1,1]


def test_stopping_evidence_budget_gate_and_gain():
    from agenticdd import campaign_objective as o
    s = campaign("new_classes")
    def quote(stage, recipe):
        assert (stage, recipe) == ("search", {"iterations":1})
        return 24
    with pytest.raises(ValueError,match="block|budget"):
        o.stop_reason(s,{"reason":"budget"})
    settings = {"reason":"budget","next_stage":"search","next_recipe":{"iterations":1}}
    reason = o.stop_reason(s, settings, quote=quote)
    assert reason["required"] == 24 and reason["remaining"] == 22
    with pytest.raises(ValueError,match="afford"):
        o.stop_reason(s,settings,quote=lambda *args: 21)
    with pytest.raises(ValueError,match="gate"):
        o.stop_reason(s,{"reason":"capture_failed"})
    s["phase"] = "capture_failed"
    for settings in ({"reason":"capture_failed"}, {"reason":"budget"},
                     {"reason":"marginal_gain","forecast_gain_per_cost":0.0,"rationale":"two failures"}):
        with pytest.raises(ValueError, match="recovery"):
            o.stop_reason(s, settings)
    s["phase"] = "search"
    for wrong in (True, -1, 0.1, float("nan")):
        with pytest.raises(ValueError):
            o.stop_reason(s,{"reason":"marginal_gain","forecast_gain_per_cost":wrong,"rationale":"reason"})
    assert o.stop_reason(s,{"reason":"marginal_gain","forecast_gain_per_cost":0.01,
                            "rationale":"little expected gain"})["threshold"] == 0.1


def test_completion_failure_interruption_and_baseline_closure():
    from agenticdd import campaign_objective as o
    s = campaign("new_classes")
    for revision, outcome in enumerate(("search","failed","interrupted")):
        s["revision"] += 1
        e = {"revision":revision,"action":"search","outcome":outcome,"charged":2}
        o.record(s,e)
        assert e["utility"] == 0
    s["phase"] = "baseline_sufficient"
    s["revision"] += 1
    e = {"revision":3,"action":"baseline","outcome":"baseline_sufficient","charged":1}
    o.record(s,e)
    assert len(s["utility_trajectory"]) == 4
    assert s["stop_reason"]["reason"] == "baseline_sufficient"
    legacy = deepcopy(s)
    legacy["contract"].pop("terminal_utility")
    assert o.stop_reason(legacy,{}) is None
