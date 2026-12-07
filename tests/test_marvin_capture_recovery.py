"""Insufficient independent launch information does not count against the fit."""

from test_marvin_numeric import state6
from test_core_flow import BinarySites
from agenticdd.core import flow, runtime


def test_inconclusive_shape_requotes_more_launches_before_refitting(tmp_path):
    state = state6(tmp_path)
    from test_marvin_review_capture import policy
    from agenticdd.marvin.numeric import project

    state["profile"] = project(policy())
    state["phase"] = "capture"
    result = {
        "complete": True,
        "decision": "inconclusive",
        "passed": False,
        "draws": 512,
        "histogram_test": {"status": "unestimable_contrast"},
    }
    state["results"]["capture"] = result
    before = dict(state.get("failures", {}))
    runtime._transition(state, "capture", {"draws": 512}, result, "capture")
    assert state["phase"] == "capture" and state.get("failures", {}) == before
    assert flow.defaults("capture", state, BinarySites())["draws"] == 1024
