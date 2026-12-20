"""One frozen parent law for supervised selection, conditional capture and live launch."""

import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from agenticdd.contract import digest, score_value, seed_for
from agenticdd.discrete_policy import alphabet_sizes
from agenticdd.core import field
from agenticdd.core.flow import _fit, _corpus
from agenticdd.core.posttraining import _archive
from agenticdd.core.sampling import collect, indexed_seeds, _changed
from agenticdd.sampling import capture
from agenticdd.sampling.budgets import formal_draws


class LaunchSelector:
    """The registered rank/visits/best-child priority, cached within one iteration."""

    def __init__(self, archive):
        self.archive = archive
        self.keys = sorted(
            archive, key=lambda k: (-score_value(archive[k]["score"]), k)
        )
        n = len(self.keys)
        if not n:
            raise ValueError("No frozen eligible parent")
        self.low = score_value(archive[self.keys[-1]]["score"])
        self.scale = score_value(archive[self.keys[0]]["score"]) - self.low or 1
        self.q = np.array([self._value(k) for k in self.keys])
        self.visits = np.array([archive[k]["visits"] for k in self.keys], dtype=int)
        self.total = int(self.visits.sum())
        self.prior = np.arange(n, 0, -1, dtype=float) / (n * (n + 1) / 2)
        self.last = None

    def _value(self, key):
        row = self.archive[key]
        q = row["score"] if row["best_child"] is None else row["best_child"]
        return float((score_value(q) - self.low) / self.scale)

    def choose(self, *, unvisited=False):
        if self.last is not None:
            k = self.keys[self.last]
            v = self.archive[k]["visits"]
            self.total += v - self.visits[self.last]
            self.visits[self.last] = v
            self.q[self.last] = self._value(k)
        priorities = self.q + self.prior * math.sqrt(1 + self.total) / (1 + self.visits)
        if unvisited:
            if np.all(self.visits):
                raise ValueError("capture has exhausted its distinct fitted parents")
            priorities[self.visits != 0] = -np.inf
        self.last = int(np.argmax(priorities))
        return self.keys[self.last]


def matched_edit(task, parent, raw, seed):
    """Match pre-repair Hamming count or Euclidean distance on the encoded domain."""
    rng = np.random.default_rng(seed)
    baseline = task.encode(parent)
    sizes = alphabet_sizes(task)
    if sizes:
        center = list(task.categorical_tokens(baseline))
        proposed = list(task.categorical_tokens(raw))
        if (
            len(center) != len(sizes)
            or len(proposed) != len(sizes)
            or any(
                not 0 <= p < size or not 0 <= c < size
                for p, c, size in zip(proposed, center, sizes)
            )
        ):
            raise ValueError("Invalid categorical edit coordinates")
        count = sum(a != b for a, b in zip(proposed, center))
        mutable = [i for i, size in enumerate(sizes) if size > 1]
        for i in rng.choice(mutable, count, replace=False):
            value = int(rng.integers(sizes[i] - 1))
            center[i] = value + int(value >= center[i])
        return task.categorical_raw(center), count
    center = np.asarray(baseline, dtype=float)
    proposed = np.asarray(raw, dtype=float)
    if (
        center.shape != proposed.shape
        or not np.isfinite(proposed).all()
        or not np.isfinite(center).all()
    ):
        raise ValueError("Unsupported continuous edit geometry")
    size = float(np.linalg.norm(proposed - center))
    if size == 0:
        return center.tolist(), 0.0
    direction = rng.normal(size=center.shape)
    norm = float(np.linalg.norm(direction))
    if not norm or not math.isfinite(norm) or not math.isfinite(size):
        raise ValueError("Random-edit norm undefined")
    return (center + (size / norm) * direction).tolist(), size


def fitted_rows(state):
    data = state["results"]["acquire"]
    blocked = {r["key"] for r in data["holdout"]}
    available = {
        r["key"]: r
        for r in [
            *state.get("eligible_rows", []),
            *state.get("prior", []),
            *data["training"],
        ]
        if r.get("valid") and not r.get("sealed") and r["key"] not in blocked
    }
    rows = []
    for r in _corpus(state):
        if r["key"] not in available or score_value(r["score"]) != score_value(
            available[r["key"]]["score"]
        ):
            raise ValueError(
                "Frozen fit corpus contains an unavailable parent or changed score"
            )
        rows.append(available[r["key"]])
    return rows


def launcher(state, sampler, settings, checkpoint):
    from agenticdd.marvin.lifecycle import corruption_setting, local_move_setting

    corruption_setting(state, sampler)
    if state["contract"].get("discovery_protocol") == 6:
        local_move_setting(state, sampler)
    fit = _fit(state)
    return dict(
        checkpoint=checkpoint,
        corpus=fit["corpus"],
        codec=state.get("codec", "native"),
        verifier=state["contract"]["verifier"],
        design=state["contract"]["design_type"],
        constraints=state["contract"]["constraints"],
        selector=state["contract"].get("parent_selection") or "rank-visits-best-child-v4",
        initial_visits=0,
        initial_best_child=None,
        sampler=sampler,
        **{k: settings[k] for k in ("radius", "children", "groups")},
    )


def assert_launch(receipt, launch):
    if digest(launch) != receipt.get("launch_digest"):
        raise ValueError("Capture receipt belongs to a different launch kernel")


def sibling_observer(observe, repairs):
    by_seed = {seed: index for index, seed in enumerate(repairs)}

    def record(raw, repair_seed, *, origin, **kwargs):
        return observe(
            raw,
            repair_seed,
            origin={**origin, "sibling": by_seed[repair_seed]},
            **kwargs,
        )

    return record


def draw_group(
    policy,
    task,
    blob,
    sampler,
    settings,
    archive,
    selector,
    seed,
    iteration,
    group,
    observe,
    remaining,
    *,
    stage,
    arm="learned",
    replicate=0,
    revision,
    attempt,
    saved=(),
    supervised_corpus=None,
):
    """Use exactly the same selector state, seeds, and first proposals on all paths."""
    key = selector.choose()
    entry = archive[key]
    entry["visits"] += 1
    base = seed_for({"seed": seed}, "iteration", iteration, "group", group)
    seeds = indexed_seeds(base, "proposal", 0, settings["children"])
    repairs = indexed_seeds(base, "repair", 0, len(seeds))
    origin = dict(
        revision=revision,
        attempt=attempt,
        iteration=iteration,
        group=group,
        replicate=replicate,
        parent_key=key,
        parent_score=entry["score"],
        radius=settings["radius"],
    )
    if supervised_corpus is not None:
        origin["supervised_corpus"] = supervised_corpus
    draw = []
    for i, prior in enumerate(saved):
        old = prior["origin"]
        if (
            old["parent_key"] != key
            or score_value(old["parent_score"]) != score_value(entry["score"])
            or old["seed"] != seeds[i]
            or prior["repair_seed"] != repairs[i]
            or old["radius"] != settings["radius"]
            or old["steps"] != sampler["steps"]
        ):
            raise ValueError(
                "Persisted radius draw does not match the replayed parent or kernel"
            )
        draw.append((prior["raw"], prior))
    if len(draw) < len(seeds):
        draw.extend(
            collect(
                policy,
                task,
                blob,
                sampler,
                seeds[len(saved) :],
                repairs[len(saved) :],
                sibling_observer(observe, repairs),
                remaining,
                stage=stage,
                arm=arm,
                parent=entry["object"],
                radius=settings["radius"],
                origin=origin,
            )
        )
    return key, entry, base, seeds, repairs, origin, draw


def update_best(entry, rows):
    for row in rows:
        if capture.public(row) and (
            entry["best_child"] is None
            or score_value(row["score"]) > score_value(entry["best_child"])
        ):
            entry["best_child"] = row["score"]


def _snapshot(state, screen, original):
    """Freeze known classes before selection/screen; never grow it with panel draws."""
    directory = Path(state["root"]) / "launch-populations"
    if screen.get("source_fit_checkpoint") == original and screen.get("known_digest"):
        key = screen["known_digest"]
        if len(key) != 64 or any(c not in "abcdef0123456789" for c in key):
            raise ValueError("Invalid launch population identity")
        known = json.loads((directory / key).read_bytes())
        if digest(known) != key:
            raise ValueError("Launch population digest mismatch")
        return key, known
    known = sorted(
        {
            r["key"]
            for r in [
                *state.get("eligible_rows", []),
                *state.get("prior", []),
                *state["results"]["acquire"]["training"],
            ]
            if capture.public(r)
        }
    )
    key = digest(known)
    directory.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as f:
        json.dump(known, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, directory / key)
    return key, known


def _radius_population(store, state, fit, original):
    """Freeze known classes before the first radius observation, including across restart."""
    scope = digest(
        [
            "pre-radius-population-v1",
            state["codec"],
            fit["revision"],
            fit["corpus"],
            original,
        ]
    )
    frozen = store.read(scope)
    if frozen:
        return _snapshot(
            state,
            {"source_fit_checkpoint": original, "known_digest": frozen[0]},
            original,
        )
    snap, known = _snapshot(state, {}, original)
    store.append(scope, 0, snap)
    return snap, known


def _one(
    state,
    task,
    policy,
    blob,
    sampler,
    settings,
    rows,
    observe,
    remaining,
    seed,
    replicate,
    *,
    stage,
    arms,
    learned_arm="learned",
    saved_groups=None,
):
    archive = _archive(rows)
    selector = LaunchSelector(archive)
    groups = []
    for g in range(settings["groups"]):
        key, entry, base, seeds, repairs, origin, draw = draw_group(
            policy,
            task,
            blob,
            sampler,
            settings,
            archive,
            selector,
            seed,
            0,
            g,
            observe,
            remaining,
            stage=stage,
            arm=learned_arm,
            replicate=replicate,
            revision=state["revision"],
            attempt=(
                max(1, state.get("capture_attempts", 0))
                if stage == "capture"
                else state.get("capture_attempts", 0) + 1
            ),
            saved=saved_groups.get(g, ()) if saved_groups else (),
        )
        result = dict(
            parent={"key": key, "score": entry["score"]}, learned=[r for _, r in draw]
        )
        update_best(entry, result["learned"])
        for arm in arms:
            if arm == "random_edit":
                edited = []
                for i, ((raw, _), repair) in enumerate(zip(draw, repairs)):
                    random_seed = seed_for({"seed": base}, "matched-edit", i)
                    edit, size = matched_edit(task, entry["object"], raw, random_seed)
                    r = observe(
                        edit,
                        repair,
                        stage=stage,
                        recipe=arm,
                        origin={
                            **origin,
                            "seed": random_seed,
                            "sibling": i,
                            "matched_edit_size": size,
                            "matched_proposal_seed": seeds[i],
                        },
                    )
                    edited.append(r)
                result[arm] = edited
                continue
            cfg = (
                {**sampler, "steps": 2 * sampler["steps"]}
                if arm == "doubled"
                else sampler
            )
            control = collect(
                policy,
                task,
                blob,
                cfg,
                seeds,
                repairs,
                sibling_observer(observe, repairs),
                remaining,
                stage=stage,
                arm=arm,
                parent=entry["object"],
                radius=settings["radius"],
                zero=arm == "zero",
                origin=origin,
            )
            result[arm] = [r for _, r in control]
            if arm == "zero":
                result["different"] = sum(
                    _changed(task, a, b) for a, b in zip(draw, control)
                )
        groups.append(result)
    return groups


def _gain_summary(groups, invalid):
    parent = []
    child = []
    for g in groups:
        p = g["parent"]
        parent.append(score_value(p["score"]))
        child.append(
            max(
                score_value(r["score"])
                if capture.public(r) and r["key"] != p["key"]
                else invalid
                for r in g["learned"]
            )
        )
    return dict(
        mean_gain=float(sum(b - a for a, b in zip(parent, child)) / len(parent)),
        parent_best_of_k=float(sum(parent) / len(parent)),
        learned_best_of_k=float(sum(child) / len(child)),
    )


def _cost_quote(state, draws, groups, children, plan, attempt, seconds, development=()):
    quote = capture.precision_quote(
        plan,
        draws=draws,
        groups=groups,
        children=children,
        attempt=attempt,
        development=development,
    )
    quote["estimated_seconds"] = (
        seconds * quote["replicates"] if seconds is not None else None
    )
    quote["timing_basis"] = (
        "paired full launch replicates including matched random edits"
    )
    return quote


def preview_quote(state, task, settings):
    screen = state["results"].get("screen", {})
    launch = screen.get("launch_settings", {})
    groups = launch.get("groups", state["profile"]["groups"])
    children = launch.get("children", state["profile"]["children"])
    fitted = _corpus(state)
    plan = capture.make_plan(state, fitted, [])
    attempt = state.get("capture_attempts", 0) + 1
    return _cost_quote(
        state,
        settings["draws"],
        groups,
        children,
        plan,
        attempt,
        screen.get("seconds_per_replicate"),
        screen.get("_power_resets", []),
    )


def _selection_scope(original, sampler, cfg, sweep):
    return digest(
        [
            original,
            sampler,
            cfg["groups"],
            cfg["children"],
            sweep["scope"] if sweep else cfg["radius"],
        ]
    )


def _select(
    state,
    task,
    policy,
    settings,
    sampler,
    rows,
    observe,
    remaining,
    seed,
    fit,
    sweep=None,
):
    from agenticdd.sampling.fit import select_checkpoint

    candidates = fit["selection_candidates"]
    checkpoint = fit["checkpoint"]
    original = fit.get("loss_checkpoint", checkpoint)
    prev = state["results"].get("screen", {})
    if prev.get("source_fit_checkpoint") == original and prev.get(
        "selection_scope"
    ) == _selection_scope(original, sampler, settings, sweep):
        return (
            prev["selected_checkpoint"],
            prev["checkpoint_selection"],
            prev.get("checkpoint_diagnostics", {}),
        )
    gains = {}
    short = fit.get("short_checkpoint")
    diagnostics = {}
    window = [(r["checkpoint"], True) for r in candidates]
    if short and short["checkpoint"] not in {key for key, _ in window}:
        window.append((short["checkpoint"], False))
    for key, eligible in window:
        cfg = settings
        if sweep:
            # The short, pre-floor checkpoint is diagnostic only. Compare it
            # at the admitted candidate's radius once its reward probes finish.
            basis = (
                key if eligible else select_checkpoint(candidates, gains)["checkpoint"]
            )
            cfg = {**settings, "radius": sweep["winners"][basis]}
        blob = field.load(state["root"], key)
        groups = _one(
            state,
            task,
            policy,
            blob,
            sampler,
            cfg,
            rows,
            observe,
            remaining,
            seed,
            0,
            stage="screen",
            arms=(),
            learned_arm="checkpoint_" + key,
        )
        conditional = _gain_summary(groups, score_value(state["invalid_reward"]))
        if eligible:
            gains[key] = conditional["mean_gain"]
        n = state["profile"]["screen_draws"]
        seeds = indexed_seeds(seed, "full-noise", 0, n)
        repairs = indexed_seeds(seed, "full-noise-repair", 0, n)
        full = collect(
            policy,
            task,
            blob,
            sampler,
            seeds,
            repairs,
            observe,
            remaining,
            stage="screen",
            arm="full_noise_" + key,
            origin={"checkpoint": key, "conditional": False},
        )
        valid = [r for _, r in full if capture.public(r)]
        scores = [
            score_value(r["score"])
            if capture.public(r)
            else score_value(state["invalid_reward"])
            for _, r in full
        ]
        k = settings["children"]
        blocks = [max(scores[i : i + k]) for i in range(0, n - k + 1, k)]
        diagnostics[key] = {
            **conditional,
            **({"radius": cfg["radius"]} if sweep else {}),
            "full_noise_draws": len(full),
            "full_noise_valid": len(valid),
            "full_noise_mean_best_of_k": float(sum(blocks) / len(blocks))
            if blocks
            else None,
        }
    winner = select_checkpoint(candidates, gains)
    return (
        winner["checkpoint"],
        [
            {
                **r,
                "mean_gain": gains[r["checkpoint"]],
                **({"radius": sweep["winners"][r["checkpoint"]]} if sweep else {}),
            }
            for r in candidates
        ],
        diagnostics,
    )


def _atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(value, f, separators=(",", ":"), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def resolution_look(strategy, look, tolerance):
    # The 0.01 resolution budget plus the 0.04 capture budget is 0.05.
    # Split each look evenly between a coupled-bin mismatch upper bound
    # and direct marginal-TV bounds, all on complete independent resets.
    first_alpha = 0.01 / (strategy * (strategy + 1) * 2 * 2)
    first = math.ceil(math.log(first_alpha) / math.log1p(-tolerance))
    return first * 2 ** (look - 1), 0.01 / (
        strategy * (strategy + 1) * look * (look + 1) * 2
    )


def _upper_mean(mean, n, alpha):
    from scipy.optimize import brentq

    if mean == 0.0:
        return -math.expm1(math.log(alpha) / n)
    if mean >= 1.0:
        return 1.0

    def objective(q):
        return (
            mean * math.log(mean / q)
            + (1 - mean) * math.log((1 - mean) / (1 - q))
            - math.log(1 / alpha) / n
        )

    hi = np.nextafter(1.0, 0.0)
    return brentq(objective, mean, hi) if objective(hi) > 0 else 1.0


def _resolution(
    plan, state, task, policy, blob, sampler, settings, rows, observe, remaining, launch
):
    import torch

    per = settings["groups"] * settings["children"]
    max_rep = max(1, settings["resolution_draws"] // per)
    device = torch.device(state.get("device", "cpu"))
    device_info = (
        (torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
        if device.type == "cuda"
        else "cpu"
    )
    seed = seed_for({"seed": state["seed"]}, "v5-resolution", digest(launch))
    scope = digest(
        [launch, seed, str(torch.__version__), torch.version.cuda, device_info]
    )
    path = (
        Path(state["root"]) / "launch-populations" / ("resolution-" + scope + ".json")
    )
    registry_path = path.parent / "resolution-strategies.json"
    registry = json.loads(registry_path.read_bytes()) if registry_path.exists() else {}
    if scope not in registry:
        registry[scope] = len(registry) + 1
        _atomic_json(registry_path, registry)
    strategy = registry[scope]
    if path.exists():
        observed = json.loads(path.read_bytes())
        if (
            observed["scope"] != scope
            or digest(observed["replicates"]) != observed["digest"]
        ):
            raise ValueError("Invalid persisted resolution evidence")
        pairs = observed["replicates"]
        seconds = float(observed["seconds"])
    else:
        pairs = []
        seconds = 0.0
    cached = len(pairs)
    tolerance = plan["margin"] / 2
    first, _ = resolution_look(strategy, 1, tolerance)

    def report():
        n = len(pairs)
        look = (n // first).bit_length()
        settled = resolution_look(strategy, look, tolerance)[0] if look else 0
        next_n, _ = resolution_look(strategy, look + 1, tolerance)
        stamp = {
            "scope": scope,
            "strategy": strategy,
            "replicates": n,
            "settled_replicates": settled,
            "draws": n * per,
            "cached_replicates": cached,
            "ideal_minimum_replicates": first,
            "next_look": next_n,
            "remaining_seconds": max(0.0, remaining()),
            "seconds_per_replicate": seconds / n if n else None,
            "estimated_seconds_to_next_look": (next_n - n) * seconds / n if n else None,
            "tolerance": tolerance,
        }
        if not settled:
            return {
                **stamp,
                "passed": False,
                "upper": 1.0,
                "lower": 0.0,
                "histogram_distance": None,
            }
        _, alpha = resolution_look(strategy, look, tolerance)
        prefix = pairs[:settled]
        diff = [
            capture._ci(v, -1.0, 1.0, alpha / plan["bins"])
            for v in zip(*(p["delta"] for p in prefix))
        ]
        mean = sum(p["mismatch"] for p in prefix) / settled
        upper_mismatch = _upper_mean(mean, settled, alpha)
        distance = sum(abs(v["estimate"]) for v in diff) / 2
        upper = min(
            1.0, upper_mismatch, sum(max(-v["lower"], v["upper"]) for v in diff) / 2
        )
        lower = max(0.0, sum(max(0.0, v["lower"], -v["upper"]) for v in diff) / 2)
        return {
            **stamp,
            "histogram_distance": distance,
            "mismatch_fraction": mean,
            "upper": upper,
            "lower": lower,
            "passed": upper <= tolerance,
        }

    out = report()
    if out["passed"]:
        return out
    try:
        for i in range(len(pairs), max_rep):
            next_n = first << (i // first).bit_length()
            if i >= 3 and (next_n - i) * seconds / i > max(0.0, remaining() - 1):
                return {
                    **report(),
                    "reason": "resolution_precision_unaffordable",
                }
            if remaining() < 1.0:
                return {**report(), "reason": "resolution_time_limit"}
            started = time.perf_counter()
            groups = _one(
                state,
                task,
                policy,
                blob,
                sampler,
                settings,
                rows,
                observe,
                remaining,
                seed_for({"seed": seed}, "replicate", i),
                i,
                stage="screen",
                arms=("doubled",),
                learned_arm="resolution",
            )
            delta = np.zeros(plan["bins"])
            mismatches = 0
            for g in groups:
                key = g["parent"]["key"]
                for a, b in zip(g["learned"], g["doubled"]):
                    u = capture.bin_number(plan, capture.usable_score(plan, a, key))
                    v = capture.bin_number(plan, capture.usable_score(plan, b, key))
                    delta[u] += 1
                    delta[v] -= 1
                    mismatches += u != v
            pairs.append(
                {"delta": (delta / per).tolist(), "mismatch": mismatches / per}
            )
            seconds += time.perf_counter() - started
            _atomic_json(
                path,
                dict(
                    scope=scope, replicates=pairs, digest=digest(pairs), seconds=seconds
                ),
            )
            if (
                len(pairs) >= first
                and len(pairs) % first == 0
                and (len(pairs) // first).bit_count() == 1
            ):
                out = report()
                if out["passed"] or out["lower"] > tolerance:
                    break
    except TimeoutError:
        return {**report(), "reason": "resolution_time_limit"}
    return report()


def evaluate(
    action, state, task, settings, observe, remaining, seed, *, radius_store=None
):
    fit = _fit(state)
    if not fit.get("plateau"):
        raise ValueError("T.plateau is required before sampling")
    policy = field.Policy(state["device"])
    rows = fitted_rows(state)
    original = fit.get("loss_checkpoint", fit["checkpoint"])
    screen = state["results"].get("screen", {})
    if action == "screen" and state.get("radius_selection"):
        if radius_store is None:
            raise ValueError(
                "Radius selection requires the campaign's transactional observation ledger"
            )
        snap, known = _radius_population(radius_store, state, fit, original)
    else:
        snap, known = _snapshot(state, screen, original)
    plan = capture.make_plan(state, rows, known)
    sweep = None
    if action == "screen":
        sampler = {k: settings[k] for k in ("sampler", "steps", "constraints")}
        cfg = {k: settings[k] for k in ("groups", "children")}
        if state.get("radius_selection"):
            from agenticdd.sampling import radius
            import torch

            keys = [r["checkpoint"] for r in fit["selection_candidates"]]
            blobs = {}

            def draw(key, noise, common_seed, replicate, launch_id):
                if key not in blobs:
                    blobs[key] = field.load(state["root"], key)
                saved = radius_store.recorded_draws(
                    launch_id, cfg["groups"], cfg["children"]
                )

                def record(raw, repair_seed, *, origin, **kwargs):
                    return observe(
                        raw,
                        repair_seed,
                        origin={**origin, "radius_launch": launch_id},
                        **kwargs,
                    )

                return _one(
                    state,
                    task,
                    policy,
                    blobs[key],
                    sampler,
                    {**cfg, "radius": noise},
                    rows,
                    record,
                    remaining,
                    common_seed,
                    replicate,
                    stage="screen",
                    arms=(),
                    learned_arm=f"radius_{noise}_{key}",
                    saved_groups=saved,
                )

            device = torch.device(state["device"])
            environment = [str(device), str(torch.__version__), torch.version.cuda]
            if device.type == "cuda":
                environment += [
                    torch.cuda.get_device_name(device),
                    torch.cuda.get_device_capability(device),
                ]
            sweep = radius.sweep(
                store=radius_store,
                identity=[
                    state["campaign"],
                    sampler,
                    environment,
                    state["codec"],
                    fit["corpus"],
                    fit["revision"],
                ],
                grid=settings["radius_grid"],
                checkpoints=keys,
                replicates=settings["radius_replicates"],
                groups=cfg["groups"],
                children=cfg["children"],
                seed=seed_for(
                    {"seed": state["seed"]}, "v5-radius-first", fit["revision"]
                ),
                draw=draw,
            )
            if not sweep["complete"]:
                return dict(
                    complete=False,
                    reason="radius_sweep_time_limit",
                    radius_sweep=sweep,
                    known_digest=snap,
                    source_fit_checkpoint=original,
                )
        else:
            cfg["radius"] = settings["radius"]
        try:
            chosen, selection, diagnostics = _select(
                state,
                task,
                policy,
                cfg,
                sampler,
                rows,
                observe,
                remaining,
                seed_for({"seed": seed}, "checkpoint-selection"),
                fit,
                sweep,
            )
        except TimeoutError:
            if not sweep:
                raise
            return dict(
                complete=False,
                reason="checkpoint_probe_time_limit",
                radius_sweep=sweep,
                known_digest=snap,
                source_fit_checkpoint=original,
            )
        if sweep:
            cfg["radius"] = sweep["winners"][chosen]
    else:
        if (
            screen.get("source_fit_checkpoint") != original
            or screen.get("known_digest") != snap
        ):
            raise ValueError(
                "Capture requires the current supervised fit and frozen novelty snapshot"
            )
        chosen = screen["selected_checkpoint"]
        sampler = screen["sampler"]
        cfg = screen["launch_settings"]
    bound = launcher(state, sampler, cfg, chosen)
    if action == "capture":
        assert_launch(screen, bound)
    blob = field.load(state["root"], chosen)
    per = cfg["groups"] * cfg["children"]
    n = (
        max(1, math.ceil(settings["draws"] / per))
        if action == "screen"
        else settings["draws"] // per
    )
    if n < 1 or (action == "capture" and n * per != settings["draws"]):
        raise ValueError("Capture requires complete launch replicates")
    looks = set(capture.looks_at(n))
    attempt = (
        max(1, state.get("capture_attempts", 0))
        if action == "capture"
        else state.get("capture_attempts", 0) + 1
    )
    if action == "capture":
        quote = _cost_quote(
            state,
            n * per,
            cfg["groups"],
            cfg["children"],
            plan,
            attempt,
            screen.get("seconds_per_replicate"),
            screen.get("_power_resets", []),
        )
        if not quote["can_pass"]:
            raise ValueError(
                "C.precision: insufficient independent replicates for validity and copy guards"
            )
    obs = []
    different = 0
    started = time.perf_counter()
    expired = False
    try:
        for i in range(n):
            episode = seed_for({"seed": seed}, action, "fresh-replicate", i)
            groups = _one(
                state,
                task,
                policy,
                blob,
                sampler,
                cfg,
                rows,
                observe,
                remaining,
                episode,
                i,
                stage=action,
                arms=("zero", "random_edit"),
            )
            obs.append(capture.summarize_iteration(plan, groups))
            different += sum(g["different"] for g in groups)
            if action == "capture" and len(obs) in looks:
                decision = capture.decide(plan, obs, attempt=attempt, looks=len(looks))
                if decision["disposition"] != "inconclusive":
                    break
    except TimeoutError:
        expired = True
    if not obs:
        return dict(
            complete=False,
            reason=action + "_limit_before_first_complete_replicate",
            draws=0,
            launch_digest=digest(bound),
            launch_settings=cfg,
            fit_checkpoint=chosen,
            passed=False,
            **(
                {
                    "radius_sweep": sweep,
                    "known_digest": snap,
                    "source_fit_checkpoint": original,
                }
                if sweep
                else {}
            ),
        )
    seconds = (time.perf_counter() - started) / len(obs)
    # A timeout between scheduled looks cannot generate an unbudgeted acceptance.
    if action == "capture" and len(obs) not in looks:
        settled = max((j for j in looks if j <= len(obs)), default=0)
        if not settled:
            return dict(
                complete=False,
                reason="capture_limit_before_first_scheduled_look",
                draws=len(obs) * per,
                replicates=len(obs),
                launch_digest=digest(bound),
                passed=False,
                precision_quote=quote,
            )
        valid_obs = obs[:settled]
    else:
        valid_obs = obs
    decision = capture.decide(plan, valid_obs, attempt=attempt, looks=len(looks))
    r = dict(
        complete=True,
        draws=len(obs) * per,
        replicates=len(obs),
        sampler=sampler,
        source_fit_checkpoint=original,
        selected_checkpoint=chosen,
        fit_checkpoint=chosen,
        known_digest=snap,
        launch_settings=cfg,
        launch_digest=digest(bound),
        margin=plan["margin"],
        decision=decision,
        distance=decision["routes"]["histogram"]["estimate"],
        learned_best_of_k=float(np.mean([v["learned_best_of_k"] for v in valid_obs])),
        training_best_of_k=float(np.mean([v["parent_best_of_k"] for v in valid_obs])),
        zero_best_of_k=float(np.mean([v["zero_best_of_k"] for v in valid_obs])),
        raw_valid_fraction=float(np.mean([v["raw_valid"] for v in valid_obs])),
        raw_parent_copy_fraction=float(np.mean([v["raw_own_copy"] for v in valid_obs])),
        parent_copy_fraction=float(np.mean([v["own_copy"] for v in valid_obs])),
    )
    if action == "capture":
        return {
            **r,
            "passed": decision["passed"],
            "precision_quote": quote,
            "complete": not expired or decision["passed"],
            "reason": "capture_time_limit" if expired else "scheduled_look",
        }
    plausible = decision["disposition"] != "fail"
    r.update(
        _power_resets=obs,
        checkpoint_selection=selection,
        checkpoint_diagnostics=diagnostics,
        seconds_per_replicate=seconds,
        selection_scope=_selection_scope(original, sampler, cfg, sweep),
        **({"radius_sweep": sweep} if sweep else {}),
        inactive=different / r["draws"] < state["profile"]["activity_fraction"],
        different=different,
        activity_fraction=different / r["draws"],
        plausible=plausible,
    )
    quoted_state = {**state, "results": {**state["results"], "screen": r}}
    r["precision_quote"] = _cost_quote(
        state,
        formal_draws(quoted_state),
        cfg["groups"],
        cfg["children"],
        plan,
        attempt,
        seconds,
        obs,
    )
    if plausible and not expired:
        resolution = _resolution(
            plan,
            state,
            task,
            policy,
            blob,
            sampler,
            {**settings, **cfg} if sweep else settings,
            rows,
            observe,
            remaining,
            bound,
        )
    else:
        resolution = dict(
            passed=False,
            draws=0,
            reason="screen_exhausted" if expired else "screen_futility",
        )
    if resolution.get("reason") in (
        "resolution_precision_unaffordable",
        "resolution_time_limit",
    ):
        r.update(complete=False, reason=resolution["reason"])
    return {**r, "resolution": resolution, "resolution_pass": resolution["passed"]}
