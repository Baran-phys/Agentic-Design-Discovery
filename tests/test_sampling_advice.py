"""A completed trial must inform advice for its admitted protocol 5 sampler."""

from agenticdd.contract import digest
from agenticdd.core import flow
from agenticdd.sampling.sampling import launcher
from test_core_flow import BinarySites, real_fit, row, setup


def test_smac_consumes_actual_v5_trial_for_the_admitted_launch(tmp_path):
    task = BinarySites()
    state = setup(tmp_path)
    real_fit(state, task)
    state["contract"].update(
        discovery_protocol=5, verifier={"name": "binary"}, constraints={}
    )
    state["profile"].update(version=5, trusted_trials=1)
    fit = state["results"]["fit"]
    selected = fit["checkpoint"]
    # The loss winner can differ from the selected launch.
    fit["checkpoint"] = "a" * 64
    sampler = dict(sampler="categorical", steps=1, constraints={})
    geometry = dict(radius=0.8, groups=4, children=4)
    scope = digest(launcher(state, sampler, geometry, selected))
    state["results"]["screen"] = dict(
        sampler=sampler,
        launch_settings=geometry,
        source_fit_checkpoint=fit["checkpoint"],
        selected_checkpoint=selected,
        launch_digest=scope,
    )
    state["results"]["capture"] = dict(passed=True, launch_digest=scope)
    settings = flow.defaults("trial", state, task)

    def observe(raw, seed, **kwargs):
        return row(raw[0])

    result = flow.execute("trial", state, task, settings, observe, lambda: 60)
    assert result["scope"] == scope and result["complete"] and result["updates"] > 0
    state["history"] = [
        dict(action="trial", settings=settings, result=result),
        dict(
            action="trial",
            settings=settings,
            result={**result, "scope": "another-launch"},
        ),
    ]

    for action in ("trial", "live"):
        proposal = flow.advise(action, state, task)
        assert proposal["observations"] == 1
        assert proposal["trusted"] and proposal["scope"] == scope
        assert proposal["settings"]["radius"] == geometry["radius"]
        assert proposal["settings"]["lr"] != settings["lr"]
