"""Bindings between a fitted model, a measured launch and its capture admission."""

from copy import deepcopy
import math

from agenticdd.contract import digest
from agenticdd.sampling.budgets import spent_in

RECIPE = ("radius", "steps", "sampler", "constraints")


def version(s):
    return s.get("contract", {}).get("discovery_protocol") == 6


def rehearsal(state):
    return version(state) and state.get("mode") == "rehearsal"


def ends_at_minimum(state):
    """Whether the host closes the campaign when the minimum of FlowTTD iterations is done.

    A qualification and a rehearsal end there. An open-ended rehearsal stays open, as a discovery campaign does:
    Marvin goes on (more FlowTTD, other settings, back to the data stage) until it reports or the clock ends.
    """
    return state.get("mode") in ("qualification", "rehearsal") and not state.get("open_ended")


REPORT_MARK = "FINAL REPORT"


def report_closes(state, text):
    """In an open-ended rehearsal past the minimum, a reply without tool calls that begins with the mark ends the campaign."""
    return bool(
        state.get("open_ended")
        and state.get("live_iterations", 0) >= state["profile"]["live_iterations"]
        and str(text or "").lstrip().upper().startswith(REPORT_MARK)
    )


VERDICTS = {
    "launch": "group_probe",
    "refit": "refit",
    "change_radius": "recipe",
    "acquire": "acquire",
    "change_encoding": "codec",
    "change_network": "escalate",
}


def current_panel(state):
    from agenticdd.core.flow import _fit
    from agenticdd.sampling.sampling import launcher

    receipt = state["results"].get("capture", {})
    packet = receipt.get("evidence")
    if not receipt.get("complete") or not packet or receipt.get("panel_id") != digest(packet):
        return False
    if (packet["mode"] != state["contract"]["capture"]
            or packet["attempt"] != state["capture_attempts"]
            or packet["scope"] != capture_scope(state)
            or measured_recipe(state) != state.get("launch_recipe")
            or packet["source_fit_checkpoint"] != _fit(state).get("checkpoint")):
        return False
    screen = state["results"]["screen"]
    launch = launcher(state, screen["sampler"],
                      {**state["profile"], "radius": packet["recipe"]["radius"]},
                      screen["selected_checkpoint"])
    return packet["launch_digest"] == receipt["launch_digest"] == digest(launch)


def verdict_settings(state, settings):
    if state["contract"].get("capture") != "evidence" or not current_panel(state):
        raise ValueError("capture verdict requires a current evidence panel")
    if set(settings) != {"panel_id", "verdict", "reason"}:
        raise ValueError("capture verdict requires panel_id, verdict and reason")
    if settings["panel_id"] != state["results"]["capture"]["panel_id"]:
        raise ValueError("capture panel_id is stale")
    if not isinstance(settings["verdict"], str) or settings["verdict"] not in VERDICTS:
        raise ValueError("unknown capture verdict")
    if settings["verdict"] == "change_encoding" and not (
        set(state["codec_choices"]) - {state["codec"]}
    ):
        raise ValueError("change_encoding requires another registered encoding")
    if not isinstance(settings["reason"], str) or not settings["reason"].strip():
        raise ValueError("a capture verdict requires a nonempty reason")
    return dict(settings)


def admitted(state):
    capture = state["results"].get("capture", {})
    if version(state) and "capture" in state["contract"]:
        if not current_panel(state) or state.get("frozen_recipe") != state.get("launch_recipe"):
            return False
        if state["contract"]["capture"] == "gate":
            return capture["evidence"]["process"]["decision"] == "pass"
        verdict = state["results"].get("capture_verdict", {})
        return (verdict.get("complete") is True and verdict.get("verdict") == "launch"
                and verdict.get("panel_id") == capture["panel_id"]
                and verdict.get("evidence") == capture["evidence"]
                and bool(verdict.get("reason", "").strip()))
    return capture.get("passed") is True or (
        rehearsal(state) and capture.get("rehearsal_continuation") is True
    )


def local_move_setting(s, settings=None):
    """Keep the original sampler digest for v6 campaigns created without this field."""
    profile = s["profile"]
    if "local_move_default" not in profile:
        if settings is not None and "local_move" in settings:
            raise ValueError(
                "local_move is absent from this campaign's registered recipe"
            )
        return {}
    if profile["local_move_default"] != "none":
        raise ValueError("sampling.local_move_default must be 'none'")
    if settings is not None and settings.get("local_move") != "none":
        raise ValueError("the launch recipe requires local_move='none'")
    return {"local_move": "none"}


def corruption_setting(s, settings, task=None):
    if "corruption" not in settings:
        return {}
    if not version(s) or s["profile"].get("version") != 6:
        raise ValueError("corruption is a protocol 6 sampling setting")
    from agenticdd.discrete_policy import alphabet_sizes
    from agenticdd.flow.discrete import corruption_options

    if settings.get("sampler") != "categorical" or (task is not None and not alphabet_sizes(task)):
        raise ValueError("corruption requires a categorical task and sampler")
    return corruption_options(settings)


def measured_recipe(s):
    screen = s["results"].get("screen", {})
    sampler = screen.get("sampler", {})
    radius = screen.get(
        "probe_radius", screen.get("radius_sweep", {}).get("selected_radius")
    )
    if radius is None or any(k not in sampler for k in RECIPE[1:]):
        return None
    return {
        "radius": radius,
        **{k: sampler[k] for k in RECIPE[1:]},
        **local_move_setting(s, sampler),
        **corruption_setting(s, sampler),
    }


def settings(s, task, overrides):
    from agenticdd.core import flow

    basis = measured_recipe(s) or s.get("launch_recipe")
    if not basis:
        raise ValueError("recipe requires a completed radius sweep")
    if set(overrides) - set(RECIPE) - local_move_setting(s).keys() - {"corruption"}:
        raise ValueError("unknown launch recipe setting")
    cfg = {**basis, **overrides}
    p = s["floors"]["sampling"]
    if (
        type(cfg["radius"]) not in (int, float)
        or not math.isfinite(cfg["radius"])
        or not 0 < cfg["radius"] <= 1
    ):
        raise ValueError("radius must lie in (0,1]")
    if type(cfg["steps"]) is not int or cfg["steps"] < p["steps_min"]:
        raise ValueError(f"sampling.steps_min requires {p['steps_min']}")
    if not isinstance(cfg["constraints"], dict):
        raise ValueError("PCFM constraints must be an object")
    # Use exactly the same adapter checks as the production screen, on the grid that the
    # last sweep measured: Marvin may have swept its own grid, and the recipe's radius must
    # be one of the radii that were actually measured.
    screen = flow.defaults("screen", s, task)
    measured = s["results"].get("screen", {}).get("radius_sweep", {}).get("grid")
    if measured:
        screen["radius_grid"] = list(measured)
    flow.validate("screen", s, task, {**screen, **cfg})
    return cfg


def withdraw(s, *, weights=False):
    for k in ("capture", "capture_verdict", "group_probe", "trial", "move_trial"):
        s["results"].pop(k, None)
    if "resamples" in s.get("profile", {}):
        # A previous launch's weights remain in its event receipt. Do not serve
        # them through ask_flow or continue them on a newly admitted recipe.
        s["results"].pop("live", None)
    s["frozen_recipe"] = None
    if weights:
        s["results"].pop("screen", None)


def commit_recipe(s, cfg):
    if s.get("launch_recipe") != cfg:
        withdraw(s)
    s["launch_recipe"] = deepcopy(cfg)
    if s.get("frozen_recipe") is not None:
        return
    s["phase"] = "capture" if measured_recipe(s) == cfg else "screen"


def screen_ready(s, screen):
    if s["profile"].get("plausibility_role") == "report_only":
        return (
            screen.get("resolution_pass") is True
            and screen.get("activity_fraction", 0) >= s["profile"]["activity_fraction"]
        )
    return rehearsal(s) or bool(
        screen.get("plausible") and screen.get("resolution_pass")
    )


def require_capture(s):
    cfg = s.get("launch_recipe")
    screen = s["results"].get("screen", {})
    if not cfg or cfg != measured_recipe(s):
        raise ValueError("capture requires a measured and committed launch recipe")
    if s["profile"].get("plausibility_role") == "report_only":
        from agenticdd.core.flow import _fit

        fit = _fit(s)
        if (
            not fit.get("complete")
            or screen.get("source_fit_checkpoint") != fit["checkpoint"]
        ):
            raise ValueError(
                "capture requires a floor-qualified fit and a screen of that fit"
            )
        if not screen.get("resolution_pass"):
            raise ValueError("sampling step check must pass before capture")
    elif rehearsal(s):
        return
    elif not screen_ready(s, screen):
        raise ValueError("sampling probe and resolution check must pass before capture")
    if screen.get("activity_fraction", 0) < s["floors"]["capture"]["activity_fraction"]:
        raise ValueError("capture.activity_fraction floor not met")
    scope = capture_scope(s)
    if scope in s.get("blocked", []) or escalation_scope(s) in s.get("blocked", []):
        raise ValueError("capture escalation requires a material change")
    if "capture" in s["contract"]:
        from agenticdd.marvin.capture_process import calibration

        calibration(s)


def escalation_scope(s):
    recipe = s.get("launch_recipe") or {}
    if "corruption" not in recipe:
        return capture_scope(s)
    from agenticdd.flow.discrete import effective_recipe

    count = s["results"]["screen"].get("corruption_count")
    if recipe["corruption"] == "exact-count" and count is None:
        raise ValueError("the measured exact-count launch is missing its site count")
    return capture_scope(dict(s, launch_recipe=effective_recipe(recipe, measured_count=count)))


def capture_scope(s):
    fit = s["results"].get("screen", {})
    return digest(
        [
            s["codec"],
            fit.get("selected_checkpoint"),
            s.get("launch_recipe"),
            s["results"].get("acquire", {}).get("elite_threshold"),
        ]
    )


def budget(s, db, action, cfg, wall_left):
    policy = s["floors"]["budget"]
    total = s["contract"]["budget"]["wall_seconds"]
    reserve = max(policy["reserve_min_seconds"], policy["reserve_share"] * total)
    if action != "report":
        wall_left -= max(0, reserve - spent_in(db, ("report",)))
        if version(s) and "exact_timing" in s:
            from agenticdd.core import exact

            wall_left -= exact.reserve(total, exact.estimate_seconds(s, db))[0]
    if not s.get("post_opened") and action not in ("capture", "capture_verdict", "report", "enumerate"):
        wall_left -= max(
            0, total * policy["capture_share"] - spent_in(db, ("capture",))
        )
    stages = (
        "analyze",
        "evaluate_design",
        "propose_design",
        "prior",
        "codec",
        "learnability",
        "recipe",
        "capture_verdict",
    )
    if action in stages:
        wall_left = min(wall_left, total * policy["other_share"] - spent_in(db, stages))
    for share, actions in (
        ("fit_share", ("fit", "refit")),
        ("sampling_share_max", ("screen",)),
        ("capture_share", ("capture",)),
    ):
        if action in actions and not (
            s.get("post_opened") and action in ("refit", "fit")
        ):
            wall_left = min(wall_left, total * policy[share] - spent_in(db, actions))
    return max(0, wall_left)


def advice_id(state, action, suggestion):
    return digest(
        [
            state["campaign"],
            state["revision"],
            action,
            suggestion["settings"],
            suggestion.get("scope"),
        ]
    )


def price(state, action, settings, available):
    p = state["floors"]
    category = {
        "prior": "other",
        "recipe": "other",
        "codec": "other",
        "learnability": "other",
        "pilot": "pilot",
        "enumerate": "data",
        "acquire": "data",
        "fit": "fit",
        "refit": "fit",
        "screen": "sampling",
        "capture": "capture",
        "capture_verdict": "other",
        "report": "reserve",
    }.get(action, "flowttd")
    config = {
        "data": "data_nevergrad",
        "flowttd": "flowttd",
        "sampling": "sampling",
        "other": "budget",
    }.get(category, category)
    floors = {k: v for k, v in p.get(config, {}).items() if k != "_about"}
    if action == "capture" and "capture" in state["contract"]:
        from agenticdd.marvin.capture_process import allocation

        floors = {k: floors[k] for k in ("panel_draws", "reference_runs_min",
                  "activity_fraction", "packing_rms", "escalation_after_failed_panels") if k in floors}
        floors.update(mode=state["contract"]["capture"], margin=state["contract"]["capture_margin"],
                      parent_sampling="uniform_with_replacement",
                      **allocation(state.get("capture_attempts", 0) + 1))
    pilot = state["results"].get("pilot", {})
    estimate = None
    if (
        action in ("fit", "refit")
        and pilot.get("median_fit_update_seconds") is not None
    ):
        estimate = settings["updates"] * pilot["median_fit_update_seconds"]
    if action in ("capture", "screen", "live", "group_probe", "trial"):
        unit = pilot.get("median_verify_seconds")
        sample = pilot.get("median_sample_seconds")
        if unit is not None and sample is not None:
            if action == "screen":
                fit = state["results"].get("refit") or state["results"]["fit"]
                candidates = len(fit.get("selection_candidates", []))
                slots = (
                    3
                    * candidates
                    * (
                        len(settings["radius_grid"])
                        * settings["parents"]
                        * settings["children"]
                        + settings["draws"]
                    )
                    + 2 * settings["resolution_draws"]
                )
            elif action == "capture":
                slots = settings["draws"]
            else:
                slots = (
                    settings["groups"]
                    * settings["children"]
                    * settings.get("iterations", 1)
                )
            estimate = slots * (unit + sample)
            if action == "capture" and "capture" in state["contract"]:
                estimate = slots * (3 * unit + 2 * sample)
    return dict(
        budget={
            "bucket": category,
            "unit": "seconds",
            "available_seconds": available,
            "pilot_kernel_estimate": estimate,
        },
        floors=floors,
    )
