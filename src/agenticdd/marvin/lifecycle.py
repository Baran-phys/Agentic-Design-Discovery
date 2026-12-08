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


def admitted(state):
    capture = state["results"].get("capture", {})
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
    }


def settings(s, task, overrides):
    from agenticdd.core import flow

    basis = measured_recipe(s) or s.get("launch_recipe")
    if not basis:
        raise ValueError("recipe requires a completed radius sweep")
    if set(overrides) - set(RECIPE) - local_move_setting(s).keys():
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
    for k in ("capture", "group_probe", "trial", "move_trial"):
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
    if scope in s.get("blocked", []):
        raise ValueError("capture escalation requires a material change")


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
    if not s.get("post_opened") and action not in ("capture", "report", "enumerate"):
        wall_left -= max(
            0, total * policy["capture_share"] - spent_in(db, ("capture",))
        )
    if action in (
        "analyze",
        "evaluate_design",
        "propose_design",
        "prior",
        "codec",
        "learnability",
        "recipe",
    ):
        stages = (
            "analyze",
            "evaluate_design",
            "propose_design",
            "prior",
            "codec",
            "learnability",
            "recipe",
        )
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
        "report": "reserve",
    }.get(action, "flowttd")
    config = {
        "data": "data_nevergrad",
        "flowttd": "flowttd",
        "sampling": "sampling",
        "other": "budget",
    }.get(category, category)
    floors = {k: v for k, v in p.get(config, {}).items() if k != "_about"}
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
    return dict(
        budget={
            "bucket": category,
            "unit": "seconds",
            "available_seconds": available,
            "pilot_kernel_estimate": estimate,
        },
        floors=floors,
    )
