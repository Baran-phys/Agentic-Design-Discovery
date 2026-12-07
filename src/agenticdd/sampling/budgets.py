"""Non-transferable pre-capture allocations measured on the campaign clock."""

BUCKETS = {
    "fit_share": ("fit", "refit"),
    "screen_share_max": ("screen",),
    "capture_share": ("capture",),
    "other_share": ("prior", "codec", "learnability"),
}


def bucket_for(action):
    return next((name for name, stages in BUCKETS.items() if action in stages), None)


def spent_in(db, stages):
    placeholders = ",".join("?" for _ in stages)
    return db.execute(
        f"SELECT COALESCE(SUM(wall),0) FROM charges WHERE stage IN ({placeholders})",
        stages,
    ).fetchone()[0]


def pre_capture_allowance(db, state, action, settings, available):
    profile = state["profile"]
    wall = state["contract"]["budget"]["wall_seconds"]
    capture_remaining = max(
        0, wall * profile["capture_share"] - spent_in(db, ("capture",))
    )
    if action != "capture":
        available -= capture_remaining
    bucket = bucket_for(action)
    if bucket:
        available = min(
            available, wall * profile[bucket] - spent_in(db, BUCKETS[bucket])
        )
    return available


def formal_draws(state):
    """Allocate whole replicates with time for process startup and settlement."""
    import math

    profile = state["profile"]
    screen = state["results"].get("screen", {})
    launch = screen.get("launch_settings", profile)
    family = launch["groups"] * launch["children"]
    minimum = math.ceil(profile["panel_draws"] / family)
    seconds = screen.get("seconds_per_replicate")
    if not seconds or seconds <= 0:
        return family * minimum
    wall = state["contract"]["budget"]["wall_seconds"] * profile["capture_share"]
    # Later supervised refits are supported by the post-training reserve. Each
    # renewal still gets a bounded panel rather than consuming the whole reserve.
    if not state.get("post_opened"):
        wall -= sum(
            e["wall_seconds"]
            for e in state.get("history", [])
            if e["action"] == "capture"
        )
    fit_replicates = math.floor(max(0, wall - 2) * 0.9 / seconds)
    return family * max(minimum, fit_replicates)
