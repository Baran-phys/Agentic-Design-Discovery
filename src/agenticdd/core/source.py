"""Measured acquisition, exact finite domains and grouped encoding diagnostics for v4."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
import os
import tempfile
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import ceil, comb, floor, isfinite, prod
from statistics import median
from time import perf_counter

import numpy as np

from agenticdd.contract import digest, encoded, score_value, seed_for
from agenticdd.simulators import loss_for, solver_for


def dimension(task):
    sizes = getattr(task, "categorical_sizes", None)
    return len(sizes) if sizes is not None else prod(task.shape)


def cardinality(task, spec):
    """Return a proved upper bound for a domain we can actually enumerate."""
    if spec.get("name") == "h-vector" and spec.get("equivalence") == "hilbert-function":
        return comb(spec["width"] + spec["height"], spec["height"]) - 1
    if spec.get("name") == "sign-determinant":
        n = spec["order"]
        if spec.get("equivalence", "").startswith("signed-rows"):
            return comb((1 << (n - 1)) + n - 1, n)
        if spec.get("equivalence") == "labelled":
            return 1 << (n * n)
    if callable(getattr(task, "enumerate_objects", None)):
        count = getattr(task, "cardinality_upper_bound", None)
        return count if type(count) is int and count > 0 else None
    return None


def _objects(task, spec):
    if spec["name"] == "h-vector":
        for heights in combinations_with_replacement(
            range(task.height + 1), task.width
        ):
            if heights[-1] > 0:
                yield {"heights": list(reversed(heights))}
    elif spec["name"] == "sign-determinant":
        n = spec["order"]
        rows = list(product((-1, 1), repeat=n))
        if spec["equivalence"] != "labelled":
            # One representative per signed row and then per row permutation.
            matrices = combinations_with_replacement([r for r in rows if r[0] == -1], n)
        else:
            matrices = product(rows, repeat=n)
        for matrix in matrices:
            yield {"matrix": [list(row) for row in matrix]}
    else:
        yield from task.enumerate_objects()


def _limits(state, task):
    p = state["profile"]
    d = dimension(task)
    training = max(p["training_min"], p["training_per_site"] * d)
    return training, max(p["run_evaluations_min"], p["run_evaluations_per_site"] * d)


def defaults(action, state, task):
    p = state["profile"]
    if action == "pilot":
        return {
            "evaluations": p["pilot_evaluations_min"],
            "chance_objects": p["chance_valid_min"],
        }
    if action == "acquire":
        training, length = _limits(state, task)
        return {
            "share": p["source_share_default"],
            "evaluations_per_root": length,
            "training_size": training,
            "holdout_size": max(
                p["holdout_min"], ceil(training * p["holdout_fraction"])
            ),
            "optimizer": "OnePlusOne",
            **(
                {"elite_reference_size": p["elite_reference_min"]}
                if p.get("version") == 6
                else {}
            ),
        }
    if action == "learnability":
        return {"reason": ""}
    if action == "enumerate":
        return {}
    raise ValueError(f"unknown source action {action!r}")


def _integer(cfg, key, bound, name):
    if type(cfg[key]) is not int or cfg[key] < bound:
        raise ValueError(
            f"{name}: {key} must be an integer >= {bound}, received {cfg[key]!r}"
        )


def validate(action, state, task, settings):
    cfg = defaults(action, state, task)
    program = {}
    if action == "acquire" and state["profile"].get("version") == 6:
        from agenticdd.marvin import programs

        settings = dict(settings)
        program = programs.validate_settings(settings)
    extra = settings.keys() - cfg.keys()
    if extra:
        raise ValueError(f"unknown {action} settings: {sorted(extra)}")
    cfg.update(settings)
    p = state["profile"]
    if action == "pilot":
        _integer(
            cfg, "evaluations", p["pilot_evaluations_min"], "pilot_evaluations_min"
        )
        _integer(cfg, "chance_objects", p["chance_valid_min"], "chance_valid_min")
    elif action == "acquire":
        share = cfg["share"]
        if type(share) not in (float, int) or not isfinite(share):
            raise ValueError("source_share_min: expected a finite share")
        if share < p["source_share_min"] or share > p["source_share_max"]:
            floor_name = (
                "source_share_min"
                if share < p["source_share_min"]
                else "source_share_max"
            )
            raise ValueError(
                f"{floor_name}: source share must be in [{p['source_share_min']}, {p['source_share_max']}]"
            )
        old = state["results"].get("acquire", {})
        if "share" in old and old["share"] != share:
            raise ValueError(
                "source_share_fixed: cannot change a share after acquisition spending"
            )
        for key, floor_name in [
            ("evaluations_per_root", "run_evaluations_min"),
            ("training_size", "training_min"),
        ]:
            _integer(cfg, key, p[floor_name], floor_name)
        _integer(
            cfg,
            "evaluations_per_root",
            p["run_evaluations_per_site"] * dimension(task),
            "run_evaluations_per_site",
        )
        _integer(
            cfg,
            "training_size",
            p["training_per_site"] * dimension(task),
            "training_per_site",
        )
        if "train_per_run_max" in p and "holdout_size" not in settings:
            cfg["holdout_size"] = max(
                p["holdout_min"], ceil(cfg["training_size"] * p["holdout_fraction"])
            )
        _integer(cfg, "holdout_size", p["holdout_min"], "holdout_min")
        _integer(
            cfg,
            "holdout_size",
            ceil(p["holdout_fraction"] * cfg["training_size"]),
            "holdout_fraction",
        )
        if p.get("version") == 6:
            _integer(
                cfg,
                "elite_reference_size",
                p["elite_reference_min"],
                "elite_reference_min",
            )
        import nevergrad as ng

        # "none" switches Nevergrad off: Marvin's program runs then fill every set.
        without = cfg["optimizer"] == "none" and state["profile"].get("version") == 6
        if not without and (
            not isinstance(cfg["optimizer"], str)
            or cfg["optimizer"] not in ng.optimizers.registry
        ):
            raise ValueError('unknown Nevergrad optimizer (or "none" to use only your programs)')
        if not callable(getattr(task, "nevergrad_space", None)):
            raise ValueError("adapter lacks a Nevergrad search space")
        cfg.update(program)
    elif action == "learnability" and not isinstance(cfg["reason"], str):
        raise ValueError("reason for proceeding must be text")
    elif action == "enumerate":
        bound = cardinality(task, state["contract"]["design_type"])
        train_min, _ = _limits(state, task)
        if bound is None or bound >= p["enumerate_multiple"] * train_min:
            raise ValueError(
                "enumerate_multiple: need a proved enumerable bound strictly below cutoff"
            )
    return cfg


def _enumerate(state, task, cfg, observe, remaining):
    spec = state["contract"]["design_type"]
    previous = state["results"].get("enumerate", {})
    offset = previous.get("evaluations", 0)
    keys = set(previous.get("seen_keys", ()))
    hist = Counter(previous.get("score_counts", {}))
    best = previous.get("best")
    complete = True
    for index, obj in enumerate(_objects(task, spec)):
        if index < offset:
            continue
        if remaining() <= 0:
            complete = False
            break
        row = observe(
            task.encode(obj),
            seed_for(state, "enumerate", index),
            stage="enumerate",
            recipe="exact",
            origin={
                "object": obj,
                "offset": index,
                "method": "exact_enumeration",
                **(
                    {"design_origin": "optimizer"}
                    if state["profile"].get("version") == 6
                    else {}
                ),
            },
            sealed=False,
        )
        offset = index + 1
        if not row["valid"] or row["object"] != obj:
            raise ValueError(
                "enumerator or identity verifier changed an exact domain representative"
            )
        if row["key"] not in keys:
            keys.add(row["key"])
            hist[str(row["score"])] += 1
            if best is None or score_value(row["score"]) > score_value(best["score"]):
                best = {k: row[k] for k in ("key", "score", "object")}
    return dict(
        complete=complete,
        reason="exhaustive" if complete else "time_budget",
        evaluations=offset,
        distinct_classes=len(keys),
        seen_keys=sorted(keys),
        score_counts=dict(hist),
        chance_law="uniform over verified canonical classes" if complete else None,
        best=best,
    )


def calibrate(task, state, remaining):
    from agenticdd.core import flow

    return flow.calibrate(task, state, remaining)


def chance_draw(task, spec, seed):
    provided = getattr(task, "sample_chance_object", None)
    if callable(provided):
        law = getattr(task, "chance_law", None)
        if not isinstance(law, str) or not law.strip():
            raise ValueError("adapter chance sampling needs a named probability law")
        return task.encode(provided(seed)), law
    rng = np.random.default_rng(seed)
    if spec.get("name") == "h-vector":
        w, h = spec["width"], spec["height"]
        # Choosing the positions of all w horizontal steps uniformly gives a
        # uniform monotone lattice path. Removing the empty ideal conditions it.
        heights = np.zeros(w, dtype=int)
        while not heights[-1]:
            heights = np.sort(rng.choice(w + h, size=w, replace=False)) - np.arange(w)
        return task.encode(
            {"heights": heights[::-1].tolist()}
        ), "uniform nonempty staircase objects"
    if spec.get("name") == "sign-determinant":
        obj = {"matrix": rng.choice((-1, 1), size=task.shape).tolist()}
        return task.encode(obj), "independent uniform sign entries"
    return task.prior(seed), "adapter prior conditioned on pre-repair validity"


def partial_pilot_quote(p, budget, cfg, seconds, attempts, valid):
    estimate = None
    if seconds > 0 and valid and attempts:
        draw_time = seconds * max(
            cfg["evaluations"] / attempts, cfg["chance_objects"] / valid
        )
        estimate = ceil(draw_time / p["pilot_share_max"])
    return dict(
        pilot_only=True,
        complete_campaign_estimate=None,
        suggested_wall_seconds=estimate,
        allocated_cpu_seconds=estimate * budget.get("cpu_count", 1)
        if estimate
        else None,
        allocated_gpu_seconds=estimate * budget.get("gpu_count", 0)
        if estimate
        else None,
        assumed_valid_per_second=valid / seconds if seconds > 0 else None,
        caveat="Projects the observed verification and validity rates to the pilot counts. "
        "Startup, kernel calibration and later stages need additional time.",
    )


def _pilot(state, task, cfg, observe, remaining):
    p = state["profile"]
    previous = state["results"].get("pilot", {})
    times = list(previous.get("_verify_seconds", ()))
    scores = [
        score_value(key)
        for key, count in previous.get("chance_score_counts", {}).items()
        for _ in range(count)
    ]
    keys = set(previous.get("public_keys", ()))
    attempts = len(times)
    prior_elapsed = previous.get("elapsed_seconds", 0.0)
    prior_draw_seconds = previous.get("_draw_seconds", 0.0)
    law = previous.get("chance_law")
    start = perf_counter()
    while attempts < cfg["evaluations"] or len(scores) < cfg["chance_objects"]:
        if remaining() <= 0:
            break
        seed = seed_for(state, "pilot", attempts)
        raw, law = chance_draw(task, state["contract"]["design_type"], seed)
        t = perf_counter()
        try:
            row = observe(
                raw,
                seed,
                stage="pilot",
                recipe="chance",
                origin={"offset": attempts, "chance_law": law},
                sealed=False,
            )
        except TimeoutError:
            if remaining() > 0:
                raise
            break
        times.append(perf_counter() - t)
        attempts += 1
        if row["raw_valid"]:
            scores.append(score_value(row["raw_score"]))
        if row["valid"]:
            keys.add(row["key"])
    complete = attempts >= cfg["evaluations"] and len(scores) >= cfg["chance_objects"]
    elapsed = prior_draw_seconds + perf_counter() - start
    out = dict(
        _verify_seconds=times,
        _draw_seconds=elapsed,
        chance_law=law,
        chance_score_counts=dict(Counter(str(row) for row in scores)),
        complete=False,
        evaluations=attempts,
        valid_objects=len(scores),
        elapsed_seconds=prior_elapsed + perf_counter() - start,
        median_verify_seconds=median(times) if times else None,
        public_keys=sorted(keys),
        reason="time_budget",
    )
    if not complete or remaining() <= 0:
        return dict(
            out,
            feasibility=partial_pilot_quote(
                p, state["contract"]["budget"], cfg, elapsed, attempts, len(scores)
            ),
        )
    try:
        timing = calibrate(task, state, remaining)
    except TimeoutError as error:
        return dict(out, reason="pilot_calibration_incomplete", detail=str(error))
    if not timing.get("median_fit_update_seconds") or not timing.get(
        "median_sample_seconds"
    ):
        return dict(out, calibration=timing, reason="pilot_calibration_incomplete")
    # The forecast assumes the observed valid distinct rate persists. Use the same
    # floor if this estimate is optimistic; the source measures its actual yield.
    allocation = state["contract"]["budget"]["wall_seconds"] * p["source_share_default"]
    eval_rate = attempts / max(elapsed, float(np.finfo(float).tiny))
    expected_unique = allocation * eval_rate * len(keys) / attempts
    estimated_train = floor(
        p["elite_fraction"] * expected_unique / (1 + p["holdout_fraction"])
    )
    quantile = sorted(scores)[max(0, ceil(p["chance_quantile"] * len(scores)) - 1)]
    measured = dict(
        {**out, **timing},
        complete=True,
        calibration_id=calibration_id(state, task),
        elapsed_seconds=prior_elapsed + perf_counter() - start,
        reason="measured",
        chance_law=law,
        chance_p90=str(quantile) if isinstance(quantile, Fraction) else quantile,
        chance_score_counts=dict(Counter(str(row) for row in scores)),
        proposed_training_size=(
            _limits(state, task)[0]
            if "train_per_run_max" in p
            else max(_limits(state, task)[0], estimated_train)
        ),
        distinct_fraction=len(keys) / attempts,
        seconds_per_observation=elapsed / attempts,
    )

    quote = feasibility_quote(state, task, measured)
    measured["feasibility"] = quote
    if quote["status"] == "estimated_insufficient":
        measured.update(complete=False, reason="estimated_insufficient_budget")
    return measured


def _representative(row, root):
    return {
        "object": row["object"],
        "key": row["key"],
        "score": row["score"],
        "root": root,
        "valid": True,
    }


def _selected(public, hidden, cfg, profile, threshold):
    eligible = [r for k, r in public.items() if k not in hidden]
    elite_count = floor(len(eligible) * profile["elite_fraction"])
    order = sorted(eligible, key=lambda r: (-score_value(r["score"]), r["key"]))
    training = order[:elite_count]
    if not training:
        return [], None, 0.0, False
    middle = len(training) // 2
    quality = score_value(training[middle]["score"])
    if len(training) % 2 == 0:
        quality = Fraction(quality + score_value(training[middle - 1]["score"]), 2)
    concentration = max(Counter(r["root"] for r in training).values()) / len(training)
    passed = (
        len(training) >= cfg["training_size"]
        and quality >= score_value(threshold)
        and concentration <= profile["run_fraction_max"]
    )
    return (
        training,
        (
            str(quality)
            if isinstance(quality, Fraction) and quality.denominator != 1
            else int(quality)
        ),
        concentration,
        passed,
    )


def _record_completed_root(state, root):
    n = len(root["losses"])
    if n != root["length"] or len(root["raw_digests"]) != n:
        raise ValueError("incomplete optimizer trajectory cannot be used for training")
    history = {
        k: root[k]
        for k in ("root", "split", "optimizer", "length", "losses", "raw_digests")
    }
    history.update(
        space_seed=seed_for(state, root["root"], "space"),
        optimizer_seed=seed_for(state, root["root"], "optimizer") % 2**32,
        codec=state.get("codec", "native"),
    )
    payload = encoded(history)
    identity = sha256(payload).hexdigest()
    directory = Path(state["root"]) / "source-roots"
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, directory / identity)
    return {
        **{k: root[k] for k in ("root", "split", "optimizer", "length")},
        "observed_evaluations": n,
        "trace_sha256": identity,
    }


def _acquire(state, task, cfg, observe, remaining):
    import nevergrad as ng

    p = state["profile"]
    pilot = state["results"].get("pilot", {})
    if not pilot.get("complete") or "chance_p90" not in pilot:
        raise ValueError(
            "source acquisition requires a completed timing and chance pilot"
        )
    previous = state["results"].get("acquire", {})
    public = {r["key"]: r for r in previous.get("probe_rows", ())}
    v6 = p.get("version") == 6
    validation_key = "validation_pool" if v6 else "holdout"
    hidden = {r["key"]: r for r in previous.get(validation_key, ())}
    reference = {r["key"]: r for r in previous.get("reference_pool", ())}
    marvin = state.get("marvin_candidates", []) if v6 else []
    marvin_keys = {r["key"] for r in marvin}
    probe_hidden = {r["key"]: r for r in previous.get("probe_holdout", ())}
    prior_keys = set(pilot.get("public_keys", []))
    if v6:
        prior_keys.update(state.get("public_keys_before_acquire", []))
        prior_keys.update(state.get("marvin_submitted_keys", []))
    prior_keys.update(
        r["key"] for r in state.get("prior", []) if isinstance(r, dict) and "key" in r
    )
    traces = list(previous.get("roots", []))
    partial = deepcopy(previous.get("interrupted_root"))
    # Stage-one roots are independent optimization replicates, with all rows and
    # their ask/tell histories bound to an immutable split and deterministic seed.
    attempted = previous.get("evaluations", 0)
    start = perf_counter()
    observed = 0

    def select_v6():
        from agenticdd.marvin.numeric import split_elites

        return split_elites(
            public.values(), hidden.values(), reference.values(), marvin, p
        )

    def select_training():
        if not v6:
            return _selected(public, hidden, cfg, p, pilot["chance_p90"])
        rows = select_v6()["training"]
        if not rows:
            return [], None, 0.0, False
        center = median(Fraction(score_value(r["score"])) for r in rows)
        largest = max(
            Counter(r["root"] for r in rows if r.get("origin") != "marvin").values()
        ) / len(rows)
        ready = (
            len(rows) >= cfg["training_size"]
            and center >= score_value(pilot["chance_p90"])
            and largest <= p["run_fraction_max"]
        )
        return (
            rows,
            int(center) if center.denominator == 1 else str(center),
            largest,
            ready,
        )

    training, quality, concentration, ready = select_training()
    advanced = False
    soft_goal = max(cfg["training_size"], pilot.get("proposed_training_size", 0))
    initial_seconds = remaining()
    inspect_at = ceil(cfg["training_size"] / p["elite_fraction"])

    def next_split():
        if v6:
            if not ready:
                return "train"
            elites = select_v6()
            n = max(
                cfg["holdout_size"],
                ceil(len(elites["training"]) * p["holdout_fraction"]),
            )
            for split, rows, minimum in (
                ("heldout", elites["holdout"], n),
                ("reference", elites["elite_reference"], cfg["elite_reference_size"]),
            ):
                if len(rows) < minimum or len({r["root"] for r in rows}) < 2:
                    return split
            if len({r["root"] for r in probe_hidden.values()}) < 8:
                return "probe"
            return "train"
        n = max(
            cfg["holdout_size"],
            ceil(floor(len(public) * p["elite_fraction"]) * p["holdout_fraction"]),
        )
        # Distinct independent groups permit a fresh, disjoint correlation check
        # after an encoding change. A huge single optimizer run is one replicate.
        if len(hidden) < n or len({r["root"] for r in hidden.values()}) < 2:
            return "heldout"
        if len({r["root"] for r in probe_hidden.values()}) < 8:
            return "probe"
        return "train"

    while remaining() > 0:
        if partial is None and advanced and ready and next_split() == "train":
            # Keep half of the source balance available for a substantive data revision.
            if len(training) >= soft_goal or remaining() <= initial_seconds / 2:
                break
        if partial is None:
            index = len(traces)
            split = next_split()
            ident = f"{split}:{index}"
            partial = {
                "root": ident,
                "split": split,
                "optimizer": cfg["optimizer"],
                "length": cfg["evaluations_per_root"],
                "losses": [],
                "raw_digests": [],
                "eligible": {},
            }
        ident = partial["root"]
        hidden_root = partial["split"] != "train"
        solver, decode = solver_for(
            ng,
            task,
            partial["optimizer"],
            seed_for(state, ident, "space"),
            seed_for(state, ident, "optimizer") % 2**32,
            partial["length"],
        )
        for step in range(partial["length"]):
            if remaining() <= 0:
                break
            candidate = solver.ask()
            raw = decode(candidate.value)
            if step < len(partial["losses"]):
                if digest(raw) != partial["raw_digests"][step]:
                    raise ValueError("interrupted Nevergrad prefix cannot be replayed")
                solver.tell(candidate, partial["losses"][step])
                continue
            origin = {
                "root": ident,
                "split": partial["split"],
                **({"design_origin": "optimizer"} if v6 else {}),
                "step": step,
                "optimizer": partial["optimizer"],
            }
            try:
                row = observe(
                    raw,
                    seed_for(state, ident, "verify", step),
                    stage="acquire",
                    recipe=partial["optimizer"],
                    origin=origin,
                    sealed=hidden_root,
                )
            except TimeoutError:
                if remaining() > 0:
                    raise
                break
            attempted += 1
            observed += 1
            key = row.get("key")
            if v6:
                pools = {
                    "train": public,
                    "heldout": hidden,
                    "reference": reference,
                    "probe": probe_hidden,
                }
                eligible = key not in marvin_keys and not any(
                    key in rows
                    for split, rows in pools.items()
                    if split != partial["split"]
                )
                if hidden_root:
                    eligible = eligible and key not in prior_keys
                else:
                    eligible = eligible and not row.get("sealed", False)
            elif hidden_root:
                other_sealed = probe_hidden if partial["split"] == "heldout" else hidden
                eligible = (
                    key not in public
                    and key not in prior_keys
                    and key not in other_sealed
                )
            else:
                eligible = (
                    key not in hidden
                    and key not in probe_hidden
                    and not row.get("sealed", False)
                )
            # Split isolation covers the adaptive optimizer's feedback as well
            # as the eventual rows selected for supervised learning.
            if row["valid"] and eligible:
                loss = loss_for(row["score"])
                representative = _representative(row, ident)
                if v6:
                    representative.update(origin="optimizer", design_origin="optimizer")
                partial["eligible"].setdefault(key, representative)
            else:
                loss = loss_for(state["contract"]["score"]["invalid"])
            solver.tell(candidate, loss)
            partial["losses"].append(loss)
            partial["raw_digests"].append(digest(raw))
        if len(partial["losses"]) != partial["length"]:
            break
        dest = {
            "heldout": hidden,
            "probe": probe_hidden,
            "train": public,
            "reference": reference,
        }[partial["split"]]
        for key, row in partial.pop("eligible").items():
            dest.setdefault(key, row)
        traces.append(_record_completed_root(state, partial))
        partial = None
        advanced = True
        # Ranking a growing corpus after every single root repeatedly sorts the
        # same keys. Check at geometrically increasing distinct sample sizes,
        # and always compute the exact final selection before settlement.
        if len(public) >= inspect_at:
            training, quality, concentration, ready = select_training()
            inspect_at = len(public) + max(1, len(public) // 8)
    training, quality, concentration, ready = select_training()
    complete = ready and next_split() == "train" and partial is None and advanced
    extras = {}
    if v6:
        extras = select_v6()
        training = extras.pop("training")
        validation = extras.pop("holdout")
        extras.update(
            reference_pool=list(reference.values()),
            validation_pool=list(hidden.values()),
            elite_reference_count=len(extras["elite_reference"]),
        )
    else:
        validation = list(hidden.values())
    required_holdout = max(
        cfg["holdout_size"], ceil(len(training) * p["holdout_fraction"])
    )
    required_unique = ceil(cfg["training_size"] / p["elite_fraction"])
    delta = max(0, required_unique - len(public)) + max(
        0, required_holdout - len(validation)
    )
    if v6:
        delta += max(0, cfg["elite_reference_size"] - extras["elite_reference_count"])
    elapsed = perf_counter() - start
    seconds_per_eval = (
        elapsed / observed
        if observed
        else pilot.get("seconds_per_observation", pilot["median_verify_seconds"])
    )
    return dict(
        complete=complete,
        reason="source_floors_met" if complete else "source_time_budget",
        share=cfg["share"],
        evaluations=attempted,
        roots=traces,
        actual_min_run_evaluations=min(
            (r["observed_evaluations"] for r in traces), default=None
        ),
        completed_roots=len(traces),
        interrupted_run_evaluations=len(partial["losses"]) if partial else 0,
        interrupted_root=partial,
        training=training,
        holdout=validation,
        probe_rows=list(public.values()),
        probe_holdout=list(probe_hidden.values()),
        training_median=quality,
        max_run_fraction=concentration,
        distinct_eligible=len(public),
        required_fit=cfg["training_size"],
        required_holdout=required_holdout,
        chance_p90=pilot["chance_p90"],
        modelled_remaining_seconds=delta * seconds_per_eval,
        seconds_per_evaluation=seconds_per_eval,
        training_objects=len(training),
        holdout_objects=len(validation),
        **extras,
        proposed_training_size=soft_goal,
    )


def _learnability(state, task, cfg, remaining):
    from scipy.stats import rankdata
    from sklearn.ensemble import ExtraTreesRegressor

    acquired = state["results"].get("acquire", {})
    if not acquired.get("complete"):
        raise ValueError("learnability requires an acquired training corpus")
    previous = state["results"].get("learnability", {})
    codec = state.get("codec", "native")
    train, held = acquired["probe_rows"], acquired["probe_holdout"]
    probe_id = digest(
        [codec, [(r["key"], r["score"], r["root"]) for r in train + held]]
    )
    if previous.get("probe_id") == probe_id and "warning" in previous:
        return dict(
            previous,
            complete=bool(previous.get("complete") or cfg["reason"].strip()),
            reason_to_proceed=cfg["reason"].strip()
            or previous.get("reason_to_proceed"),
        )
    if remaining() <= 0:
        return dict(complete=False, reason="time_budget")
    if {r["key"] for r in train} & {r["key"] for r in held} or {
        r["root"] for r in train
    } & {r["root"] for r in held}:
        raise ValueError(
            "learnability split leaks canonical classes or optimizer roots"
        )
    used = set(previous.get("used_groups", ()))
    if previous.get("probe_id") == probe_id and previous.get("reason") == "time_budget":
        used.difference_update(previous.get("heldout_groups", ()))
    fresh = sorted(
        {r["root"] for r in held} - used,
        key=lambda g: seed_for(state, "probe-group", g),
    )
    chosen = fresh[: max(4, len(fresh) // 2)]
    held = [r for r in held if r["root"] in chosen]
    result = dict(
        probe_id=probe_id,
        codec=codec,
        train_rows=len(train),
        heldout_rows=len(held),
        heldout_groups=chosen,
        used_groups=sorted(used.union(chosen)),
        verifier_calls=0,
        correlation=None,
        interval=None,
        shuffled_correlation=None,
        confidence=0.95,
    )

    def respond(warning):
        return dict(
            result,
            complete=not warning or bool(cfg["reason"].strip()),
            warning=warning,
            reason_to_proceed=cfg["reason"].strip() or None,
        )

    if len(chosen) < 4 or len(train) < 4 or len(held) < 4:
        return respond(
            "score not learnable in this encoding: too few fresh independent groups to estimate ranking"
        )
    y = np.array([float(score_value(r["score"])) for r in train])
    z = np.array([float(score_value(r["score"])) for r in held])
    if not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError("score exceeds score-regressor numeric range")
    if np.ptp(y) == 0 or np.ptp(z) == 0:
        return respond(
            "score not learnable in this encoding: constant observed scores leave rank correlation undefined"
        )
    x = np.stack(
        [np.asarray(task.encode(r["object"]), dtype=float).ravel() for r in train]
    )
    h = np.stack(
        [np.asarray(task.encode(r["object"]), dtype=float).ravel() for r in held]
    )
    rng = np.random.default_rng(seed_for(state, "score-probe", probe_id))
    random_state = int(rng.integers(2**31))
    model = ExtraTreesRegressor(
        n_estimators=16,
        max_depth=6,
        min_samples_leaf=2,
        n_jobs=1,
        random_state=random_state,
    )

    def rankcorr(left, right):
        if np.ptp(left) == 0 or np.ptp(right) == 0:
            return None
        return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])

    pred = model.fit(x, y).predict(h)
    rho = rankcorr(pred, z)
    result["correlation"] = rho
    if remaining() <= 0:
        return dict(result, complete=False, reason="time_budget")
    result["shuffled_correlation"] = rankcorr(
        model.fit(x, rng.permutation(y)).predict(h), z
    )
    groups = np.array([r["root"] for r in held])
    indices = [np.flatnonzero(groups == g) for g in chosen]
    stats = []
    for _ in range(499):
        if remaining() <= 0:
            return dict(result, complete=False, reason="time_budget")
        idx = np.concatenate(
            [indices[k] for k in rng.integers(len(indices), size=len(indices))]
        )
        corr = rankcorr(pred[idx], z[idx])
        if corr is not None:
            stats.append(corr)
    if rho is None or len(stats) < 475:
        return respond(
            "score not learnable in this encoding: ranking interval undefined"
        )
    interval = np.quantile(stats, [0.025, 0.975]).tolist()
    result["interval"] = interval
    return respond(
        None
        if interval[0] > 0
        else "score not learnable in this encoding: the held-out probe did not establish positive ranking"
    )


def execute(action, state, task, settings, observe, remaining):
    cfg = validate(action, state, task, settings)
    if action == "learnability":
        return _learnability(state, task, cfg, remaining)
    if action == "acquire" and "train_per_run_max" in state["profile"]:
        from agenticdd.marvin.data_stage import acquire

        return acquire(state, task, cfg, observe, remaining)
    worker = {"pilot": _pilot, "acquire": _acquire, "enumerate": _enumerate}[action]
    return worker(state, task, cfg, observe, remaining)


def calibration_id(state, task):
    """Bind retained measurements to the operator's adapter, recipe and hardware."""
    from importlib.metadata import version
    import platform
    from pathlib import Path
    from hashlib import sha256
    import torch

    contract = state["contract"]
    budget = contract["budget"]
    device = state.get("device", "cpu")
    hardware = [
        platform.node(),
        platform.machine(),
        platform.processor(),
        platform.platform(),
        device,
        torch.cuda.get_device_name(device)
        if str(device).startswith("cuda") and torch.cuda.is_available()
        else None,
    ]
    workers = [
        budget.get("cpu_count", 1),
        budget.get("gpu_count", 0),
        torch.get_num_threads(),
    ]
    # Numerical machinery can change even on an unpackaged development branch.
    implementation = [
        sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("field.py", "flow.py", "source.py")
    ]
    return digest(
        [
            hardware,
            workers,
            version("torch"),
            version("nevergrad"),
            contract["design_type"],
            contract.get("verifier"),
            contract.get("constraints"),
            contract.get("score"),
            state["profile"],
            getattr(task, "version", None),
            state.get("codec", "native"),
            implementation,
        ]
    )


def feasibility_quote(state, task, pilot):
    """Resource projection at the effective floors, using an actual compatible pilot.

    Times are extrapolations from measured medians. Evolution of optimizer yield,
    early stopping, dead time, NFT training and multiple capture attempts make this
    a conditional quote, not an upper bound or a promise of qualification.
    """
    if pilot.get("calibration_id") != calibration_id(state, task):
        return {"status": "calibration_mismatch"}
    p = state["profile"]
    budget = state["contract"]["budget"]
    required = {
        "live_iterations",
        "children",
        "groups",
        "fit_updates",
        "fit_passes",
        "refit_updates",
        "refit_passes",
        "refit_interval",
        "post_share_min",
        "screen_draws",
        "panel_draws",
        "trusted_trials",
        "trial_iterations",
    }
    if not required <= p.keys() or not all(
        pilot.get(k, 0) > 0
        for k in (
            "batch_size",
            "median_fit_update_seconds",
            "median_sample_seconds",
            "median_verify_seconds",
        )
    ):
        return {"status": "incomplete_calibration"}
    n, _ = _limits(state, task)
    holdout = max(p["holdout_min"], ceil(n * p["holdout_fraction"]))
    per_source = max(
        pilot["median_verify_seconds"], pilot.get("seconds_per_observation", 0.0)
    )
    distinct = float(pilot.get("distinct_fraction", 1.0))
    if not 0 < distinct <= 1:
        return {"status": "insufficient_source_diversity"}
    total_source = (
        ceil((ceil(n / p["elite_fraction"]) + holdout) / distinct)
        + 8 * _limits(state, task)[1]
    )
    source_time = total_source * per_source
    initial_updates = max(
        p["fit_updates"], ceil(p["fit_passes"] * n / pilot["batch_size"])
    )
    refit_updates = max(
        p["refit_updates"], ceil(p["refit_passes"] * n / pilot["batch_size"])
    )
    initial_fit_time = initial_updates * pilot["median_fit_update_seconds"]
    verify = pilot["median_verify_seconds"]
    learned = pilot["median_sample_seconds"]
    if p.get("version") == 6:
        from agenticdd.marvin.numeric import pilot_price

        return pilot_price(
            {**state, "dimension": dimension(task)},
            pilot,
            n,
            holdout,
            per_source,
            distinct,
            initial_updates,
            refit_updates,
        )
    if state["contract"].get("discovery_protocol") == 5:
        from agenticdd.sampling.pilot import pilot_projection

        return pilot_projection(
            state, pilot, source_time, total_source, initial_fit_time, initial_updates
        )
    # Comparable per-proposal collection at the measured unconditional resolution.
    draw_seconds = learned + verify
    capture_time = (p["screen_draws"] + p["panel_draws"]) * (learned + 2 * verify)
    initial = (
        pilot.get("elapsed_seconds", 0.0)
        + source_time
        + initial_fit_time
        + capture_time
    )
    live_count = p["children"] * p["groups"] * p["live_iterations"]
    live_time = live_count * draw_seconds
    refits = (p["live_iterations"] - 1) // p["refit_interval"]
    post_time = live_time + refits * (
        refit_updates * pilot["median_fit_update_seconds"] + capture_time
    )
    pilot_time = pilot.get("elapsed_seconds", 0.0)
    wall = max(
        initial + post_time,
        initial / (1 - p["post_share_min"]),
        source_time / p["source_share_max"],
        pilot_time / p["pilot_share_max"],
    )
    devices = budget.get("gpu_count", 0)
    cpus = budget.get("cpu_count", 1)
    return dict(
        status="estimated_insufficient"
        if wall > budget["wall_seconds"]
        else "estimated_affordable",
        calibration_id=pilot["calibration_id"],
        suggested_wall_seconds=ceil(wall),
        resource_basis=f"{cpus} allocated CPU(s), {devices} allocated GPU(s)",
        allocated_cpu_seconds=ceil(wall * cpus),
        allocated_gpu_seconds=ceil(wall * devices),
        pilot_seconds=pilot_time,
        source_evaluations=total_source,
        source_seconds=source_time,
        minimum_fit_updates=initial_updates,
        fit_seconds=initial_fit_time,
        planned_capture_seconds=capture_time,
        live_proposals=live_count,
        live_seconds=live_time,
        refits=refits,
        refit_updates=refit_updates,
        nominal_post_seconds=post_time,
        optional_trial_proposals=p["trial_iterations"]
        * p["trusted_trials"]
        * p["children"]
        * p["groups"],
        caveat="Serial verifier and observed batch sampler rates; excludes extra probes, retries, controls, NFT updates and Marvin latency.",
    )
