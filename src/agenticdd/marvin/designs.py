"""One-object verification under a hard reservation, and read-only fitted-flow probes."""

from fractions import Fraction
import heapq
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

import numpy as np

from agenticdd.contract import encoded, digest, score_value, seed_for
from agenticdd.core import artifacts, deadline, ledger, runtime
from agenticdd.marvin.lifecycle import local_move_setting
from agenticdd.marvin.tools import _page, _private_keys, _rows_page, _text, public_certificate, public_rows, record


def _worker_result(root, obj, proposed):
    """No campaign writes in the child. Failed or killed verifiers cannot partially admit a design."""
    with runtime._connect(root) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        row = runtime._verification(task, obj, state)
        result = dict(
            valid=row["valid"],
            rewards={state["contract"]["score"].get("name", "score"): row["score"]},
            class_key=row["key"],
            rank=None,
            nearest=[],
        )
        if not row["valid"]:
            return dict(row=row, public=result)
        score = score_value(row["score"])
        raw = task.encode(obj)
        discrete = bool(getattr(task, "categorical_sizes", None))

        def coordinates(raw):
            return np.asarray(task.categorical_tokens(raw) if discrete else raw)

        parent = coordinates(raw)
        rank = 1
        nearest = []
        for i, neighbor in public_rows(db, state):
            rank += score_value(neighbor["score"]) > score
            other = coordinates(task.encode(neighbor["object"]))
            distance = float(
                np.mean(parent != other) if discrete else np.linalg.norm(parent - other)
            )
            item = (-distance, -i, neighbor["score"])
            if len(nearest) < 3:
                heapq.heappush(nearest, item)
            else:
                heapq.heappushpop(nearest, item)
        result.update(
            rank=rank,
            nearest=[
                dict(index=-i, distance=-dist, reward=reward)
                for dist, i, reward in sorted(nearest, reverse=True)
            ],
        )
        check = None
        fitted = False
        if (
            proposed
            and state["mode"] != "rehearsal"
            and score >= score_value(state["contract"]["target"])
        ):
            duplicate = db.execute(
                "SELECT id FROM certificates WHERE objkey=?", (row["key"],)
            ).fetchone()
            sealed = db.execute(
                "SELECT sealed FROM classes WHERE key=?", (row["key"],)
            ).fetchone()
            private = _private_keys(state["results"].get("acquire", {}))
            if (
                not duplicate
                and not (sealed and sealed[0])
                and row["key"] not in private
            ):
                check = artifacts.independent(
                    state["contract"], state["admission"], task, obj
                )
                if check != {k: row[k] for k in ("valid", "key", "score")}:
                    raise ValueError("independent target replay disagrees")
                if any(
                    state["results"].get(k, {}).get("corpus") for k in ("fit", "refit")
                ):
                    from agenticdd.core import flow

                    fitted = any(r["key"] == row["key"] for r in flow._corpus(state))
        return dict(
            row=row, public=result, independent=check, raw=raw, in_fitted_corpus=fitted
        )


def _worker(packet, notify_fd):
    os.set_inheritable(notify_fd, False)
    args = json.loads(packet.read_bytes())
    try:
        answer = {
            "result": _worker_result(
                Path(args["root"]), args["object"], args["proposed"]
            )
        }
    except Exception as exc:
        answer = {"error": str(exc)}
    packet.with_suffix(".result").write_bytes(encoded(answer))
    os.write(notify_fd, b"1")


def _propose(db, state, verified, obj, reason, source):
    row, result = verified["row"], verified["public"]
    result.update(added=False, staged=False)
    if not row["valid"]:
        result["reason"] = "invalid design"
        return
    key = row["key"]
    seen = state.setdefault("marvin_submitted_keys", [])
    if key not in seen:
        seen.append(key)
    data = state["results"].get("acquire", {})
    duplicate = db.execute("SELECT sealed FROM classes WHERE key=?", (key,)).fetchone()
    private = key in _private_keys(data) or bool(duplicate and duplicate[0])
    # Never distinguish a class found in a private split from an ordinary duplicate.
    if duplicate or private or any(r["key"] == key for r in data.get("training", [])):
        result["reason"] = "duplicate class"
        return
    threshold = data.get("elite_threshold")
    if threshold is None:
        result.update(
            reason="elite threshold unavailable; staged for data selection", staged=True
        )
    elif score_value(row["score"]) < score_value(threshold):
        result["reason"] = "below the elite threshold"
    else:
        training = data["training"]
        n_marvin = sum(r.get("origin") == "marvin" for r in training)
        cap = Fraction(str(state["profile"]["marvin_fraction_max"]))
        if Fraction(n_marvin + 1, len(training) + 1) > cap:
            result["reason"] = "marvin training fraction would exceed the cap"
        else:
            result["added"] = True
    origin = dict(design_origin="marvin", source=source, reason=reason)
    candidate = dict(
        object=row["object"],
        key=key,
        score=row["score"],
        valid=True,
        root="marvin",
        origin="marvin",
        design_origin="marvin",
        source=source,
        reason=reason,
    )
    oid = None
    if result["added"] or result["staged"]:
        state.setdefault("marvin_candidates", []).append(candidate)
        occurrence = dict(
            row,
            stage="propose_design",
            origin=origin,
            design_origin="marvin",
            sealed=False,
            recipe="direct",
            raw=verified["raw"],
            raw_object=obj,
            raw_key=key,
            raw_score=row["score"],
            raw_valid=True,
            repair_seed=0,
            repair_changed=False,
            submitted=obj,
            repair_reason="unchanged",
        )
        oid = ledger.append(db, occurrence, batch_start=True)
        if result["added"]:
            training.append(candidate)
            data["training_objects"] = len(training)
            data["marvin_training_count"] = n_marvin + 1
    if verified.get("independent") is not None:
        prior = state.get("prior", [])
        in_prior = any(r == obj or r.get("key") == key for r in prior)
        if not in_prior and any("key" not in r for r in prior):
            in_prior = None  # The host has not verified equivalence for these imported objects.
        cert = dict(
            revision=state["revision"] + 1,
            stage="propose_design",
            recipe="direct",
            origin=origin,
            design_origin="marvin",
            object=obj,
            score=row["score"],
            key=key,
            witness=row["witness"],
            raw=verified["raw"],
            raw_object=obj,
            raw_valid=True,
            repair_seed=0,
            repair_changed=False,
            repair_reason="unchanged",
            change=None,
            occurrence=oid,
            independent=verified["independent"],
            novelty={
                "in_prior": in_prior,
                "in_fitted_corpus": verified["in_fitted_corpus"],
                "recalled_from_literature": source == "recalled",
            },
            codec=state["codec"],
            contract_sha256=digest(state["contract"]),
        )
        db.execute(
            "INSERT INTO certificates(objkey,packet) VALUES(?,?)", (key, encoded(cert))
        )
        result["certificate"] = public_certificate(cert)
        if state["mode"] == "discovery":
            state.update(
                phase="target_reached",
                stop_reason="target proposed by Marvin",
                ended=time.time(),
            )


def _design(root, obj, reason, source):
    _text(reason, "reason")
    if not isinstance(obj, dict):
        raise ValueError("object must be a mathematical design")
    proposed = source is not None
    action = "propose_design" if proposed else "evaluate_design"
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if state.get("pause") or state["pending"]:
            raise ValueError("campaign paused or reservation pending")
        if proposed and state["phase"] not in ("prior", "acquire", "data"):
            return dict(
                added=False,
                staged=False,
                reason="stage does not permit proposing designs",
                cost_seconds=0.0,
            )
        if proposed and state["phase"] in runtime.TERMINAL:
            raise ValueError("campaign has stopped")
        allowed = runtime._budget(state, db, action, {})
        if not math.isfinite(allowed) or allowed <= 0:
            raise ValueError("other bucket or physical budget exhausted")
        started, cpu_start = time.monotonic(), runtime._cpu()
        invocation = uuid.uuid4().hex
        state["pending"] = dict(
            action=action,
            started=time.time(),
            revision=state["revision"],
            settings={},
            allowed_seconds=allowed,
            invocation_id=invocation,
            charge_rowid_before_action=db.execute(
                "SELECT COALESCE(MAX(rowid),0) FROM charges"
            ).fetchone()[0],
        )
        runtime._save(db, state)
        db.commit()
        error = None
        try:
            with tempfile.TemporaryDirectory() as work:
                packet = Path(work) / "design.json"
                packet.write_bytes(
                    encoded(
                        dict(
                            root=str(Path(root).resolve()),
                            object=obj,
                            proposed=proposed,
                        )
                    )
                )
                expired, _ = deadline._supervise(
                    packet, started + allowed, worker_module=__name__
                )
                if expired:
                    raise TimeoutError("other bucket verification deadline reached")
                reply = json.loads(packet.with_suffix(".result").read_bytes())
            if "error" in reply:
                raise ValueError(reply["error"])
            verified = reply["result"]
            result = verified["public"]
            if proposed:
                # The outer transaction includes the charge, event and session update.
                db.execute("BEGIN")
                db.execute("SAVEPOINT admit_design")
                try:
                    _propose(db, state, verified, obj, reason, source)
                except BaseException:
                    db.execute("ROLLBACK TO admit_design")
                    state = runtime._read(db)
                    raise
                finally:
                    db.execute("RELEASE admit_design")
        except Exception as exc:
            error = exc
            result = dict(complete=False, reason=str(exc))
        wall, cpu = time.monotonic() - started, max(0.0, runtime._cpu() - cpu_start)
        result["cost_seconds"] = wall
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)",
            (
                action,
                "direct",
                wall,
                cpu,
                wall * state["contract"]["budget"]["gpu_count"],
            ),
        )
        state["pending"] = None
        # The event stores the bounded public summary; the full supplied object is never a read-history field.
        audit = {
            k: result[k]
            for k in ("valid", "rewards", "added", "staged", "reason", "cost_seconds")
            if k in result
        }
        record(
            db,
            state,
            action,
            {**audit, "source": source, "evaluation_reason": reason},
            wall_seconds=wall,
            cpu_seconds=cpu,
            invocation_id=invocation,
        )
        db.commit()
        if error is not None:
            raise error
    if proposed and state["phase"] == "target_reached":
        from agenticdd.marvin.figures import ensure

        ensure(root)
    return result


def evaluate_design(root, object, reason):
    if isinstance(object, list):
        if not 1 <= len(object) <= 16 or not all(
            isinstance(obj, dict) for obj in object
        ):
            raise ValueError("Marvin may evaluate one to sixteen designs per call")
        rows = []
        for index, obj in enumerate(object):
            try:
                rows.append(_design(root, obj, reason, None))
            except (ValueError, TimeoutError) as error:
                if not rows:
                    raise
                return dict(
                    results=rows,
                    complete=False,
                    next_index=index,
                    reason=str(error),
                    cost_seconds=sum(row["cost_seconds"] for row in rows),
                )
        return dict(results=rows, cost_seconds=sum(row["cost_seconds"] for row in rows))
    return _design(root, object, reason, None)


def propose_design(root, object, reason, source):
    if source not in ("pattern", "recalled"):
        raise ValueError("proposal source must be pattern or recalled")
    return _design(root, object, reason, source)


def ask_flow(root, parent, radius, offset=0, limit=20):
    from agenticdd.core import field, flow

    _page(offset, limit)
    if (
        type(radius) not in (int, float)
        or not math.isfinite(radius)
        or not 0 < radius <= 1
    ):
        raise ValueError("radius must be in (0,1]")
    with runtime._connect(root) as db:
        state = runtime._read(db)
        fit = flow._fit(state)
        if not fit:
            raise ValueError("ask_flow requires a fitted model")
        if type(parent) is int:
            parent = next(
                (r["object"] for i, r in public_rows(db, state) if i == parent), None
            )
        if not isinstance(parent, dict):
            raise ValueError("expected a design or a public buffer index")
        task = runtime._task(state)
    screen = state["results"].get("screen", {})
    checkpoint = fit["checkpoint"]
    if screen.get("source_fit_checkpoint") == fit.get("loss_checkpoint", checkpoint):
        checkpoint = screen.get("selected_checkpoint", checkpoint)
    live = state["results"].get("live", {})
    if live.get("fit_checkpoint") == checkpoint and live.get("checkpoint"):
        checkpoint = live["checkpoint"]
    recipe = state.get("launch_recipe") or {}
    move = local_move_setting(state, recipe or None)
    sampler = recipe.get("sampler", flow._sampler(task))
    steps = recipe.get("steps", state["profile"]["steps"])
    constraints = recipe.get("constraints", {})
    n = state["profile"]["screen_draws"]
    seeds = [
        seed_for(state, "ask_flow", checkpoint, parent, radius, i) for i in range(n)
    ]
    raw = field.Policy(state["device"]).sample_many(
        task,
        field.load(root, checkpoint),
        parent,
        radius,
        seeds,
        sampler,
        steps,
        constraints,
    )
    center = task.encode(parent)
    if getattr(task, "categorical_sizes", None):
        kind = "categorical"
        tokens = np.asarray([task.categorical_tokens(r) for r in raw])
        rows = []
        for site, value in enumerate(task.categorical_tokens(center)):
            counts = np.bincount(
                tokens[:, site], minlength=task.categorical_sizes[site]
            )
            top = sorted(range(len(counts)), key=lambda v: (-counts[v], v))[:3]
            rows.append(
                dict(
                    site=site,
                    change_probability=1.0 - counts[value] / n,
                    top_values=[
                        dict(value=v, probability=float(counts[v] / n)) for v in top
                    ],
                )
            )
    else:
        kind = "continuous"
        delta = (np.asarray(raw) - np.asarray(center)).reshape(n, -1)
        rows = [
            dict(coordinate=i, mean=float(a), spread=float(b))
            for i, (a, b) in enumerate(
                zip(delta.mean(axis=0), delta.std(axis=0, ddof=1))
            )
        ]
    return dict(
        **_rows_page(rows, offset, limit),
        kind=kind,
        checkpoint=checkpoint,
        draws=n,
        radius=radius,
        sampler=sampler,
        steps=steps,
        **move,
    )


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]))
