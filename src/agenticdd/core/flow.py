"""Numerical stages for physical-budget discovery. Only the host settles observations."""

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from agenticdd import discrete_policy
from agenticdd.contract import seed_for
from agenticdd.marvin import lifecycle
from agenticdd.marvin.lifecycle import corruption_setting, local_move_setting
from agenticdd.core import field
from agenticdd.core.source_codecs import bind_geometry, declared_geometry
from agenticdd.core.capture import capture_plan as capture_plan, evaluate_plan as evaluate_plan


def _fit_rows(state, refit=False):
    data = state["results"]["acquire"]
    source = data["training"]
    v6 = state["profile"].get("version") == 6
    blocked = {r["key"] for r in data["holdout"]}
    if v6:
        blocked.update(
            r["key"]
            for k in (
                "elite_reference",
                "reference_pool",
                "validation_pool",
                "probe_holdout",
            )
            for r in data.get(k, [])
        )
        from agenticdd.contract import score_value

        threshold = data.get("elite_threshold")
        marvin_keys = {r["key"] for r in state.get("marvin_candidates", [])}

    def eligible(row):
        return not v6 or (
            threshold is not None
            and score_value(row["score"]) >= score_value(threshold)
            and row.get("stage") not in ("propose_design", "evaluate_design")
            and row.get("origin") != "marvin"
            and row["key"] not in marvin_keys
        )

    rows = {r["key"]: r for r in source if r["key"] not in blocked}
    for r in state.get("prior", []) or []:
        if (
            isinstance(r, dict)
            and r.get("valid")
            and r["key"] not in blocked
            and eligible(r)
        ):
            rows.setdefault(r["key"], r)
    if refit:
        added = 0
        for r in state.get("eligible_rows", []):
            if (
                r.get("valid")
                and r["key"] not in blocked
                and r["key"] not in rows
                and eligible(r)
            ):
                rows[r["key"]] = r
                added += 1
                if added == len(source):
                    break
    if v6 and len(rows) > len(source):
        # Keep the independent validation set large enough when priors or buffer
        # improvements enter a later fit. Better rows displace the weakest elite.
        from fractions import Fraction

        capacity = max(
            len(source),
            int(
                len(data["holdout"])
                / Fraction(str(state["profile"]["holdout_fraction"]))
            ),
        )
        if 'train_per_run_max' in state['profile'] and not refit:
            capacity = len(source)
        if len(rows) > capacity:
            return sorted(
                rows.values(), key=lambda row: (-score_value(row["score"]), row["key"])
            )[:capacity]
    return list(rows.values())


def _fit(state):
    fits = [state["results"].get(k, {}) for k in ("fit", "refit")]
    return max(
        (r for r in fits if r.get("checkpoint")),
        key=lambda r: r.get("revision", -1),
        default={},
    )


def active_corpus(state):
    """Optional protocol 6 reads follow the last successful checkpoint."""
    return _corpus(state) if _fit(state).get("corpus") else None


def _corpus(state):
    ref = _fit(state)["corpus"]
    path = Path(state["root"]) / "fit-corpora" / ref
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != ref:
        raise ValueError("Frozen fit corpus digest mismatch")
    return json.loads(content)


def _store_corpus(state, rows):
    data = json.dumps(
        [
            {
                **{"key": r["key"], "score": r["score"]},
                **(
                    {"root": r["root"]}
                    if state.get("profile", {}).get("version") == 6 and "root" in r
                    else {}
                ),
            }
            for r in rows
        ],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    h = hashlib.sha256(data).hexdigest()
    directory = Path(state["root"]) / "fit-corpora"
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / h
    with tempfile.TemporaryDirectory(dir=directory) as work:
        staged = Path(work) / "corpus"
        with staged.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, target)
    return h


def _model_defaults(state, task):
    p = state["profile"]
    kind = state["contract"]["design_type"]
    task = bind_geometry(task, kind)
    if p.get("version") == 6:
        return dict(
            width=p["width_default"],
            depth=p["depth_default"],
            heads=p["heads_default"],
            backend="transformer",
            model="set_attention" if task.symmetry == "set" else "sequence_attention",
            lr=p["lr_default"],
            batch_size=p["batch_default"],
        )
    sequence = declared_geometry(kind) == "sequence"
    model = (
        "set_attention"
        if task.symmetry == "set"
        else "sequence_attention"
        if sequence
        else "ordered"
    )
    base = max(p["width"], 256) if model == "set_attention" else p["width"]
    sizes = discrete_policy.alphabet_sizes(task)
    n_sites = len(sizes) if sizes else math.prod(task.shape)
    # Twice the base width for each fourfold growth past 256 coordinates.
    width = min(2048, base * 2 ** max(0, (n_sites.bit_length() - 1) // 2 - 3))
    return dict(
        width=width,
        depth=p["depth"],
        heads=next(h for h in (8, 4, 2, 1) if width % h == 0),
        model=model,
        lr=5e-4,
        batch_size=p["batch_min"],
    )


def _sampler(task):
    return "categorical" if discrete_policy.alphabet_sizes(task) else "midpoint"


def fixed_steps(p, task):
    """The smallest number of sampler steps. The discrete sampler gets 64 (fewer only under the
    smallest rehearsal floors): for it the step comparison is reported and does not decide."""
    if _sampler(task) == "categorical":
        return max(p["steps"], min(64, 4 * p["steps"]))
    return p["steps"]


def defaults(action, state, task):
    p = state["profile"]
    if action in ("fit", "refit"):
        cfg = _model_defaults(state, task)
        n = len(_fit_rows(state, action == "refit"))
        floor = p[action + "_updates"]
        updates = max(floor, math.ceil(p[action + "_passes"] * n / cfg["batch_size"]))
        if action == "refit" and _fit(state):
            previous = _fit(state)["settings"]
            cfg.update({k: v for k, v in previous.items() if k in cfg})
            if p.get("version") == 6 and "endpoint_skip" in previous:
                cfg["endpoint_skip"] = previous["endpoint_skip"]
            updates = max(
                floor, math.ceil(p[action + "_passes"] * n / cfg["batch_size"])
            )
        if p.get("version") == 6:
            return dict(**cfg, updates=updates, block_updates=p["validation_block_min"])
        return dict(
            **cfg,
            updates=updates,
            block_updates=min(p["validation_block_min"], updates),
            patience=p["validation_patience_min"],
            relative_tolerance=p["validation_relative_tolerance_max"],
        )
    if action == "screen" and p.get("version") == 6:
        recipe = state.get("launch_recipe") or {}
        return dict(
            draws=p["screen_draws"],
            steps=recipe.get("steps", fixed_steps(p, task)),
            sampler=recipe.get("sampler", _sampler(task)),
            constraints=recipe.get("constraints", {}),
            **local_move_setting(state, recipe or None),
            **corruption_setting(state, recipe, task),
            resolution_draws=p["resolution_draws"],
            radius_grid=list(p["radius_grid"]),
            parents=p["radius_sweep_parents"],
            children=p["radius_sweep_children"],
            radius=recipe.get("radius"),
        )
    if action == "screen":
        cfg = dict(
            draws=p["screen_draws"],
            steps=p["steps"],
            sampler=_sampler(task),
            constraints={},
            resolution_draws=4096,
        )
        if p.get("version") == 5:
            cfg.update(radius=0.65, groups=p["groups"], children=p["children"])
            cfg["resolution_draws"] = 256 * p["groups"] * p["children"]
        last = state["results"].get("screen", {})
        if (
            _fit(state)
            and last.get("source_fit_checkpoint", last.get("fit_checkpoint"))
            == _fit(state)["checkpoint"]
            and last.get("plausible")
            and not last.get("resolution_pass")
        ):
            prior = last.get("resolution", {})
            cfg.update(last.get("sampler", {}))
            if p.get("version") == 5:
                cfg.update(last.get("launch_settings", {}))
            if prior.get("lower", 0) > prior.get("tolerance", 1):
                cfg["steps"] = min(2048, 2 * cfg["steps"])
            else:
                cfg["resolution_draws"] = max(4096, 2 * prior.get("draws", 0))
        if state.get("radius_selection"):
            from agenticdd.sampling import radius

            cfg.pop("radius")
            previous = last.get("radius_sweep", {})
            cfg.update(
                radius_grid=list(previous.get("grid", radius.GRID)),
                radius_replicates=previous.get("replicates", radius.REPLICATES),
            )
        return cfg
    if action == "capture":
        if p.get("version") == 6:
            last = state["results"].get("capture", {})
            if "histogram_test" in p and last.get("decision") == "inconclusive":
                # More independent launches can resolve a poorly estimated shape contrast.
                return dict(draws=max(p["panel_draws"], 2 * last["draws"]))
            return dict(draws=p["panel_draws"])
        if p.get("version") == 5:
            from agenticdd.sampling.budgets import formal_draws

            return dict(draws=formal_draws(state))
        return dict(draws=max(2048, p["panel_draws"]))
    if action in ("trial", "group_probe", "live"):
        settings = dict(
            children=p["children"],
            groups=p["groups"],
            radius=0.65,
            lr=2e-4,
            nft_beta=1.0,
            nft_reference_coefficient=0.05,
        )
        if p.get("version") == 5:
            launch = state["results"].get("screen", {}).get("launch_settings", {})
            settings.update(
                {k: launch[k] for k in ("groups", "children", "radius") if k in launch}
            )
        if p.get("version") == 6:
            settings["radius"] = (state.get("launch_recipe") or {}).get(
                "radius", p["radius_grid"][0]
            )
            settings["lr"] = p["lr_default"]
            probe = state["results"].get("group_probe", {})
            if action in ("trial", "live") and probe.get("passed"):
                cfg = probe.get("settings", {})
                settings.update({k: cfg[k] for k in ("groups", "children") if k in cfg})
        if action != "group_probe":
            settings["iterations"] = (
                p["trial_iterations"]
                if action == "trial"
                else min(
                    p["refit_interval"]
                    - state.get("live_iterations", 0) % p["refit_interval"],
                    max(1, p["live_iterations"] - state.get("live_iterations", 0)),
                )
            )
        if p.get("version") == 6 and action == "live":
            if "resamples" in p:
                left = max(1, p["live_iterations"] - state.get("live_iterations", 0))
                settings["iterations"] = min(p["block_default"], left) if lifecycle.ends_at_minimum(state) else p["block_default"]
            else:
                settings["iterations"] = min(settings["iterations"], p["block_default"])
        return settings
    raise ValueError("Unknown flow action")


def _int(value, name, lower, upper=None):
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        raise ValueError(f"{name} floor/range {lower}..{upper}, received {value}")


def _number(value, name, lower, upper, *, inclusive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (value < lower if inclusive else value <= lower)
        or value > upper
    ):
        raise ValueError(f"Invalid {name}: {value}")


def validate(action, state, task, settings):
    p = state["profile"]
    expected = defaults(action, state, task)
    if "corruption" in settings:
        if action != "screen":
            raise ValueError("Set corruption only on screen or recipe")
        expected.update(corruption_setting(state, settings, task))
    if "endpoint_skip" in settings or "endpoint_skip" in expected:
        if (
            action not in ("fit", "refit")
            or p.get("version") != 6
            or state["contract"].get("discovery_protocol") != 6
        ):
            raise ValueError("endpoint_skip is a protocol 6 fit setting")
        if action == "refit" and settings.get("endpoint_skip") != expected.get("endpoint_skip"):
            raise ValueError("Use a fresh fit to change endpoint_skip")
        if state.get("codec", "native") != "native":
            raise ValueError("endpoint_skip requires the native codec")
        field.validate_endpoint_skip(settings, task=task)
        expected["endpoint_skip"] = settings["endpoint_skip"]
    if set(settings) != set(expected):
        raise ValueError(f"Unexpected {action} settings; expected {sorted(expected)}")
    if action in ("fit", "refit"):
        _int(settings["width"], "M.width", p["width"], 2048)
        _int(settings["depth"], "M.depth", p["depth"], 24)
        n = len(_fit_rows(state, action == "refit"))
        _int(
            settings["batch_size"],
            "T.batch_size",
            p["batch_min"],
            int(n * p["batch_fraction_max"]),
        )
        _int(
            settings["updates"],
            "T.updates",
            p[action + "_updates"],
            None if p.get("version") == 6 else 10**7,
        )
        if settings["updates"] * settings["batch_size"] < n * p[action + "_passes"]:
            raise ValueError(f"T.passes requires {p[action + '_passes']} passes")
        _int(
            settings["block_updates"],
            "validation block_updates",
            p["validation_block_min"],
            settings["updates"],
        )
        if p.get("version") != 6:
            _int(
                settings["patience"],
                "validation patience",
                p["validation_patience_min"],
            )
            _number(
                settings["relative_tolerance"],
                "validation relative_tolerance",
                0,
                p["validation_relative_tolerance_max"],
            )
        elif settings["backend"] != "transformer":
            raise ValueError("protocol 6 backend must be transformer")
        _number(settings["lr"], "lr", 0, 1)
        _int(settings["heads"], "heads", p.get("heads", 1), 64)
        if settings["width"] % settings["heads"]:
            raise ValueError("Attention width must be divisible by heads")
        expected_model = _model_defaults(state, task)["model"]
        if settings["model"] != expected_model and not (
            expected_model == "ordered" and settings["model"] == "sequence_attention"
        ):
            raise ValueError(
                "Incompatible model profile for registered design symmetry"
            )
        if action == "refit" and _fit(state):
            prev = _fit(state)["settings"]
            if any(
                settings[k] != prev[k] for k in ("model", "width", "heads", "depth")
            ):
                raise ValueError("Use a fresh fit to change model architecture")
    elif action == "screen":
        if p.get("version") == 6:
            local_move_setting(state, settings)
            grid = settings["radius_grid"]
            if (
                not isinstance(grid, list)
                or len(grid) < 2
                or any(
                    type(r) not in (int, float)
                    or not math.isfinite(r)
                    or not 0 < r <= 1
                    for r in grid
                )
                or sorted(set(grid)) != grid
            ):
                raise ValueError(
                    "radius_grid requires at least two strictly increasing radii in (0,1]"
                )
            if settings["radius"] is not None and settings["radius"] not in grid:
                raise ValueError("probe radius must be on the swept grid")
            _int(settings["parents"], "parents", p["radius_sweep_parents"])
            _int(settings["children"], "children", p["radius_sweep_children"])
            _int(
                settings["resolution_draws"], "resolution_draws", p["resolution_draws"]
            )
        if p.get("version") == 5:
            _int(settings["children"], "N.children", p["children"])
            _int(settings["groups"], "N.groups", p["groups"])
            if state.get("radius_selection"):
                from agenticdd.sampling import radius

                radius.validate(settings["radius_grid"], settings["radius_replicates"])
            else:
                _number(settings["radius"], "radius", 0, 1)
        _int(settings["steps"], "I.steps", p["steps"], 2048)
        if p.get("version") == 6 and settings["steps"] < fixed_steps(p, task):
            raise ValueError(
                f"the discrete sampler runs with at least {fixed_steps(p, task)} steps: its number of steps is fixed "
                "by rule, because the comparison of k with 2k steps cannot test a sampler that draws random jumps"
            )
        _int(settings["draws"], "T.screen draws", p["screen_draws"])
        _int(settings["resolution_draws"], "I.resolution_draws", settings["draws"])
        mode = settings["sampler"]
        if mode not in (
            (_sampler(task),)
            if _sampler(task) == "categorical"
            else ("midpoint", "pcfm")
        ):
            raise ValueError("Sampler does not match design type")
        if not isinstance(settings["constraints"], dict):
            raise ValueError("Sampler constraints must be an object")
        if p.get("version") == 6 and mode == "pcfm":
            # Two kinds of constraint may be projected. Contract constraints keep the contract's
            # values. Sampler constraints are offered by the problem and take values that Marvin
            # chooses: they steer sampling only, and validity stays with the contract and the verifier.
            signed = state["contract"].get("constraints", {})
            offered = getattr(task, "sampler_constraints", None) or {}
            from agenticdd.contract import encoded

            own = {}
            for k, v in settings["constraints"].items():
                if k in signed and encoded(v) == encoded(signed[k]):
                    continue
                if k not in offered:
                    raise ValueError(
                        "PCFM takes contract constraints at the contract's values, and the problem's "
                        "sampler constraints (see read_problem, section constraints) at values you choose"
                    )
                own[k] = v
            if own and callable(getattr(task, "check_sampler_constraints", None)):
                task.check_sampler_constraints(own)
        if mode == "pcfm" and not callable(getattr(task, "constraints", None)):
            raise ValueError("Euler PCFM requires a task residual")
        if mode != "pcfm" and settings["constraints"]:
            raise ValueError("Only PCFM consumes sampler constraints")
    elif action == "capture":
        _int(settings["draws"], "C.draws", p["panel_draws"], p["panel_draws"] if "resamples" in p else None)
        if p.get("version") == 5:
            launch = state["results"].get("screen", {}).get("launch_settings", p)
            if settings["draws"] % (launch["groups"] * launch["children"]):
                raise ValueError(
                    "C.draws must schedule complete launch iteration replicates"
                )
        elif p.get("version") != 6 and _fit(state).get("corpus"):
            plan = capture_plan(state, _corpus(state), settings["draws"])
            if not plan["can_pass_at_declared_trials"]:
                raise ValueError(
                    f"C.panel power requires at least {plan['minimum_possible_trials']} draws"
                )
    else:
        _int(settings["children"], "N.children", p["children"])
        _int(settings["groups"], "N.groups", p["groups"])
        _number(settings["radius"], "radius", 0, 1)
        _number(settings["lr"], "lr", 0, 1)
        _number(settings["nft_beta"], "nft_beta", 0, 1e6)
        _number(
            settings["nft_reference_coefficient"],
            "reference coefficient",
            0,
            1e6,
            inclusive=True,
        )
        if action == "trial":
            _int(
                settings["iterations"],
                "H.trial_iterations",
                p["trial_iterations"],
                p["trial_iterations"] if p.get("version") == 6 else None,
            )
        if action == "live":
            cap = (
                p["block_max"]
                if p.get("version") == 6
                else p["refit_interval"]
                - state.get("live_iterations", 0) % p["refit_interval"]
            )
            _int(settings["iterations"], "N.iterations", 1, cap)


def execute(action, state, task, settings, observe, remaining, *, radius_store=None):
    task = bind_geometry(task, state["contract"]["design_type"])
    validate(action, state, task, settings)
    if remaining() <= 0:
        return dict(complete=False, reason="time_budget")
    seed = seed_for({"seed": state["seed"]}, action, state["revision"])
    if action in ("fit", "refit"):
        rows = _fit_rows(state, action == "refit")
        held = state["results"]["acquire"]["holdout"]
        previous = _fit(state).get("checkpoint") if action == "refit" else None
        if previous and state["profile"].get("version") in (5, 6):
            screen = state["results"].get("screen", {})
            if screen.get("source_fit_checkpoint") == previous:
                previous = screen.get("selected_checkpoint") or previous
        if (
            previous
            and state["results"].get("live", {}).get("fit_checkpoint") == previous
        ):
            previous = state["results"]["live"].get("checkpoint", previous)
        result = field.train(
            state, task, settings, rows, held, previous, remaining, seed
        )
        result.update(
            corpus=_store_corpus(state, rows),
            training_rows=len(rows),
            settings=settings,
            revision=state["revision"],
        )
        return result
    if action in ("screen", "capture"):
        if state["profile"].get("version") == 6:
            from agenticdd.marvin.numeric_sampling import evaluate

            return evaluate(action, state, task, settings, observe, remaining, seed)
        if state["profile"].get("version") == 5:
            from agenticdd.sampling.sampling import evaluate

            return evaluate(
                action,
                state,
                task,
                settings,
                observe,
                remaining,
                seed,
                radius_store=radius_store,
            )
        else:
            from agenticdd.core.sampling import evaluate

        return evaluate(action, state, task, settings, observe, remaining, seed)
    from agenticdd.core.posttraining import run

    return run(action, state, task, settings, observe, remaining, seed)


def calibrate(task, state, remaining):
    task = bind_geometry(task, state["contract"]["design_type"])
    cfg = _model_defaults(state, task)
    arch = field.architecture(task, {**cfg, "updates": 1})
    device = torch.device(state.get("device", "cpu"))
    model = field.make_field(arch, device, state["seed"])
    optimizer = field.Policy._optimizer(model, cfg["lr"], "supervised")
    rng = torch.Generator(device="cpu").manual_seed(state["seed"])
    batch = cfg["batch_size"]
    data = field.targets(task, (task.prior(i) for i in range(batch)), device)
    times = []
    sampling = []

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        if remaining() <= 0:
            raise TimeoutError("Pilot exhausted during fit calibration")
        sync()
        start = time.perf_counter()
        objective = field.loss(task, model, data, batch, rng, device)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        sync()
        times.append(time.perf_counter() - start)
    policy = field.Policy(device)
    blob = field.pack(arch, model, model, optimizer)
    policy._read(task, blob)
    for i in range(3):
        if remaining() <= 0:
            raise TimeoutError("Pilot exhausted during sampler calibration")
        sync()
        start = time.perf_counter()
        count = min(16, batch)
        policy.sample_many(
            task,
            blob,
            None,
            1.0,
            list(range(i * count, (i + 1) * count)),
            _sampler(task),
            # The number of steps the campaign will use: the price of every sampling stage rests on this timing.
            fixed_steps(state["profile"], task),
            {},
            zero=False,
        )
        sync()
        sampling.append((time.perf_counter() - start) / count)
    extra = {}
    if 'train_per_run_max' in state['profile']:
        p = state['profile']
        group_size = p['children'] * p['groups']
        # Fixed contrasting labels time the actual NFT backward pass. These are
        # calibration inputs and never enter a buffer, score or production model.
        rows = [dict(parent=None, radius=1.0, raw=task.prior(i), label=i % 2, reward=i % 2)
                for i in range(group_size)]
        nft_settings = dict(lr=cfg['lr'], nft_beta=1.0, nft_reference_coefficient=0.05)
        nft_times = []
        for i in range(3):
            if remaining() <= 0:
                raise TimeoutError('Pilot exhausted during NFT update calibration')
            sync()
            start = time.perf_counter()
            policy.update(task, blob, blob, rows, nft_settings, i)
            sync()
            nft_times.append(time.perf_counter()-start)
        extra['median_nft_update_seconds'] = float(np.median(nft_times))
    return dict(
        **extra,
        median_fit_update_seconds=float(np.median(times)),
        median_sample_seconds=float(np.median(sampling)),
        batch_size=batch,
        parameters=sum(p.numel() for p in model.parameters()),
        architecture=arch,
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        device=str(device),
    )


def advise(action, state, task):
    from agenticdd.core.adviser import propose

    if action not in ("fit", "refit", "trial", "live"):
        raise ValueError("SMAC3 advises fit, refit, trial or live actions")
    out = propose(action, state, task, defaults(action, state, task))
    validate(action, state, task, out["settings"])
    return out
