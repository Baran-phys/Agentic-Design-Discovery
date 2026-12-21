"""Marvin-facing design, reading, and operator-consultation tools."""

from functools import partial
from pathlib import Path
import heapq
import json
import math
import time

from agenticdd.cli import schema
from agenticdd.contract import digest, encoded, score_value
from agenticdd.core import exact, ledger, runtime
from agenticdd.core.ledger import private_keys as _private_keys
from agenticdd.marvin import prompt

ORIGINS = ("prior", "optimizer", "marvin", "FlowTTD")


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise ValueError(f"{label} must be nonempty text of at most 4000 characters")
    return value


def _policy():
    return json.loads((prompt.ROOT / "floors.json").read_bytes())


def _page(offset, limit):
    maximum = _policy()["marvin_llm"]["buffer_page_max"]
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= maximum
    ):
        raise ValueError(f"expected a nonnegative offset and a limit in [1,{maximum}]")


def category(stage, origin):
    if isinstance(origin, str) and origin in ORIGINS:
        return origin
    if isinstance(origin, dict) and origin.get("design_origin") in ORIGINS:
        return origin["design_origin"]
    if stage == "propose_design":
        return "marvin"
    if stage in ("pilot", "prior"):
        return "prior"
    if stage in ("acquire", "enumerate"):
        return "optimizer"
    return "FlowTTD"


def _public_corruption(origin):
    if not isinstance(origin, dict) or "corruption" not in origin:
        return {}
    return {k: origin[k] for k in ("corruption", "radius", "effective_radius", "corruption_count") if k in origin}


def public_certificate(packet):
    """The operator retains the object and checker packet. Some class keys encode the object."""
    if packet == {"error": "ineligible certificate"}:
        return packet.copy()
    origin = packet.get("origin", {})
    group = category(packet["stage"], origin)
    public = {
        k: packet[k]
        for k in (
            "score",
            "stage",
            "raw_valid",
            "repair_changed",
            "repair_reason",
            "revision",
            "verified",
            "recipe",
        )
        if k in packet
    }
    if packet.get("fast_reward") is True:
        public["checked_score"] = packet["independent"]["score"]
    public["origin"] = group
    public["flowttd_result"] = (
        packet["stage"] == "live" and packet["recipe"].rsplit("/", 1)[-1] == "learned"
    )
    if isinstance(origin, dict):
        public.update(_public_corruption(origin))
        if origin.get("sampler") in ("categorical", "midpoint", "pcfm"):
            public["sampler"] = origin["sampler"]
        if origin.get("source") in ("pattern", "recalled", "imported"):
            public["source"] = origin["source"]
    if group == "marvin":
        public["attribution"] = "proposed by Marvin"
    return public


def read_certificate(root, index):
    """Return the verifier and independent checker's recorded agreement."""
    if type(index) is not int or index < 0:
        raise ValueError("unknown certificate")
    with runtime._connect(root) as db:
        db.execute("BEGIN")
        item = db.execute(
            "SELECT packet,objkey FROM certificates ORDER BY id LIMIT 1 OFFSET ?", (index,)
        ).fetchone()
        if not item:
            raise ValueError("unknown certificate")
        packet = json.loads(item[0])
        state = runtime._read(db)
        contract = state["contract"]
        fast = contract["discovery_protocol"] == 6 and (
            "exact_timing" in state or packet.get("fast_reward") is True
            or ("exact" in state and exact.known(db, item[1]) is not None)
        )
        if fast:
            agrees = exact.stored(db, packet, item[1], contract)
            packet["fast_reward"] = True
        else:
            agrees = not packet.get("fast_reward") and packet.get("independent") == {
                "valid": True, "key": packet["key"], "score": packet["score"]
            }
    if packet.get("contract_sha256") != digest(contract) or not agrees:
        raise ValueError(
            "stored independent certificate does not match the contract and verifier"
        )
    return dict(
        public_certificate(packet),
        index=index,
        independently_checked=True,
        verified=True,
    )


def public_rows(db, state):
    """Enumerate public class representatives. Occurrence IDs stay stable across sorts and pages."""
    private = _private_keys(state["results"].get("acquire", {}))
    target = score_value(state["contract"]["target"])
    query = (
        "SELECT o.id,o.row_json FROM classes c JOIN occurrences o ON o.id=c.row_id "
        "WHERE c.sealed=0 AND o.sealed=0 AND NOT EXISTS "
        "(SELECT 1 FROM certificates cert WHERE cert.objkey=c.key)"
    )
    for index, packet in db.execute(query):
        row = json.loads(packet)
        if row["key"] in private or score_value(row["score"]) >= target:
            continue
        yield index, row


def _fragment(row, cursor, offset, total, budget):
    start = 0
    if cursor is not None:
        if (
            type(cursor) is not dict
            or set(cursor) != {"index", "character"}
            or type(cursor["index"]) is not int
            or cursor["index"] != row["index"]
            or type(cursor["character"]) is not int
            or cursor["character"] < 0
        ):
            raise ValueError("the detail cursor does not address this public page")
        start = cursor["character"]
    source = json.dumps(
        row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if start >= len(source):
        raise ValueError("the detail cursor lies outside this design")
    length = min(len(source) - start, 8 * budget)
    while True:
        end = start + length
        continuation = (
            {"index": row["index"], "character": end} if end < len(source) else None
        )
        response = dict(
            rows=[dict(index=row["index"], json_fragment=source[start:end])],
            offset=offset,
            total=total,
            next_detail_cursor=continuation,
            next_offset=offset + 1 if offset + 1 < total else None,
            format="Concatenate json_fragment strings at this offset, then decode the JSON row.",
        )
        if prompt.tokens(encoded(response).decode()) <= budget:
            return response
        length //= 2


def read_buffer(
    root, sort="reward", origin=None, offset=0, limit=10, detail_cursor=None
):
    _page(offset, limit)
    if sort not in ("reward", "index", "recent") or origin not in (*ORIGINS, None):
        raise ValueError("invalid buffer sort or origin")
    total = 0
    with runtime._connect(root) as db:
        state = runtime._read(db)

        task = runtime._task(state)

        def eligible():
            nonlocal total
            for index, row in public_rows(db, state):
                group = category(row["stage"], row["origin"])
                if origin is not None and group != origin:
                    continue
                total += 1
                yield dict(
                    index=index,
                    object=row["object"],
                    features=task.features(row["object"]),
                    class_key=row["key"],
                    reward=row["score"],
                    origin=group,
                    stage=row["stage"],
                    **_public_corruption(row["origin"]),
                )

        def order(row):
            if sort == "reward":
                return -score_value(row["reward"]), row["index"]
            return row["index"] if sort == "index" else -row["index"]

        rows = heapq.nsmallest(offset + limit, eligible(), key=order)[offset:]
        budget = state["floors"]["marvin_llm"]["tool_response_tokens_max"]
    if detail_cursor is not None and not rows:
        raise ValueError("the detail cursor does not address this public page")
    response = dict(
        rows=rows,
        offset=offset,
        total=total,
        next_offset=offset + len(rows) if offset + len(rows) < total else None,
    )
    if rows and (
        detail_cursor is not None
        or prompt.tokens(encoded({**response, "rows": rows[:1]}).decode()) > budget - 30
    ):
        return _fragment(rows[0], detail_cursor, offset, total, budget)
    return prompt.bounded(response, budget)


def _rows_page(rows, offset, limit):
    end = offset + limit
    return prompt.bounded(
        dict(
            rows=rows[offset:end],
            offset=offset,
            total=len(rows),
            next_offset=end if end < len(rows) else None,
        )
    )


def read_yields(root):
    result = runtime.read_yields(root)
    if (
        prompt.tokens(encoded(result).decode())
        <= _policy()["marvin_llm"]["tool_response_tokens_max"]
    ):
        return result
    page = _rows_page(result["streams"], 0, 20)
    return dict(
        streams=page["rows"],
        next_offset=page["next_offset"],
        total=page["total"],
        stage="yields",
    )


def read_reference(root, section, offset=0):
    _text(section, "section")
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid reference offset")
    with runtime._connect(root) as db:
        state = runtime._read(db)
    resource = prompt.checked(root, state["prompt_receipt"], "FLOWTTD_REFERENCE.md")
    content = prompt.section(section, resource)
    # Offsets count characters, so a page never starts in the middle of a UTF-8 code point.
    length = max(0, len(content) - offset)
    budget = _policy()["marvin_llm"]["tool_response_tokens_max"]
    while True:
        end = offset + length
        response = dict(
            section=section,
            text=content[offset:end],
            offset=offset,
            next_offset=end if end < len(content) else None,
        )
        if prompt.tokens(encoded(response).decode()) <= budget:
            return response
        length //= 2


_EVENT_FIELDS = (
    "ok",
    "label",
    "output",
    "correlation",
    "shuffled_correlation",
    "train_rows",
    "heldout_rows",
    "interval",
    "binned_statistic",
    "binned_p",
    "mmd_p",
    "upper_tail_deficit",
    "upper_tail_deficit_p",
    "upper_tail_excess",
    "thresholds",
    "class_rule",
    "packing_rms",
    "parent_groups",
    "parent_sampling",
    "parent_selection_seed",
    "parent_mean_reward",
    "training_mean_reward",
    "reference_runs",
    "bins",
    "score_decision",
    "children_per_parent",
    "resamples",
    "buffer_refit_count",
    "histogram_test",
    "mmd",
    "mmd_margin",
    "decision",
    "panel_id",
    "verdict",
    "capture_allocation",
    "guards_passed",
    "upper_tail_dominance",
    "complete",
    "reason",
    "passed",
    "iterations",
    "draws",
    "training_objects",
    "split_run_counts",
    "completed_runs_by_split",
    "workers",
    "holdout_objects",
    "evaluations",
    "distinct_classes",
    "training_median",
    "best_of_k",
    "radius",
    "steps",
    "resolution_pass",
    "added",
    "approved",
    "staged",
    "valid",
    "cost_seconds",
    "default_applied",
    "paused",
    "answer",
    "deadline",
    "question",
    "floor",
    "proposed_value",
    "source",
)


def _event(packet):
    record = {
        k: packet[k]
        for k in ("action", "revision", "phase", "wall_seconds", "cpu_seconds")
        if k in packet
    }
    result = packet.get("result", {})
    record["result"] = {k: result[k] for k in _EVENT_FIELDS if k in result}
    record["result"].update(_public_corruption(result))
    if packet.get("action") == "recipe":
        record["result"].update(_public_corruption(result.get("launch_recipe")))
    return record


def read_history(root, stage, offset=0, limit=10):
    _page(offset, limit)
    if stage == "report":
        from agenticdd.marvin.figures import history

        return history(root, offset, limit)
    if stage == "yields":
        return _rows_page(runtime.read_yields(root)["streams"], offset, limit)
    with runtime._connect(root) as db:
        if stage in ("capture_evidence", "capture_verdict"):
            if "capture" not in runtime._read(db)["contract"]:
                raise ValueError("unknown history stage")
            if stage == "capture_evidence":
                fragments = []
                for record in ledger.capture_records(db):
                    content = json.dumps(record, sort_keys=True, separators=(",", ":"))
                    for start in range(0, len(content), 900):
                        fragments.append(dict(attempt=record["attempt"], start=start,
                                              content=content[start:start + 900]))
                return _rows_page(fragments, offset, limit)
        if stage == "radius_sweep":
            result = runtime._read(db)["results"].get("screen", {})
            return _rows_page(
                result.get("radius_sweep", {}).get("cells", []), offset, limit
            )
        if stage == "floors":
            table = runtime.floor_report(runtime._read(db))
            rows = [dict(floor=name, **entry) for name, entry in sorted(table.items())]
            return _rows_page(rows, offset, limit)
        if stage in ("live", "trial"):
            total = db.execute(
                "SELECT COUNT(*) FROM iterations WHERE stage=?", (stage,)
            ).fetchone()[0]
            rows = ledger.iteration_page(db, stage, offset, limit)
        else:
            actions = (
                runtime.SOURCE
                | runtime.FLOW
                | {
                    "codec",
                    "recipe",
                    "capture_verdict",
                    "prior",
                    "move_trial",
                    "recover",
                    "ask_mathematician",
                    "request_waiver",
                    "analyze",
                    "propose_design",
                    "evaluate_design",
                    "waive",
                }
            )
            if stage != "all" and stage not in actions:
                raise ValueError("unknown history stage")
            where, args = ("", ()) if stage == "all" else (" WHERE action=?", (stage,))
            total = db.execute("SELECT COUNT(*) FROM events" + where, args).fetchone()[
                0
            ]
            query = (
                "SELECT packet FROM events"
                + where
                + " ORDER BY revision LIMIT ? OFFSET ?"
            )
            rows = [
                _event(json.loads(packet))
                for (packet,) in db.execute(query, (*args, limit, offset))
            ]
        return prompt.bounded(
            dict(
                rows=rows,
                offset=offset,
                total=total,
                next_offset=offset + len(rows) if offset + len(rows) < total else None,
            )
        )


def record(db, state, action, result, **cost):
    state["revision"] += 1
    event = dict(
        action=action,
        revision=state["revision"],
        phase=state["phase"],
        result=result,
        **cost,
    )
    state["history"].append(event)
    db.execute(
        "INSERT INTO events VALUES(?,?,?)", (state["revision"], action, encoded(event))
    )
    runtime._save(db, state)


def _open_question(root, kind, fields):
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if state.get("pause"):
            raise ValueError("campaign already paused for the mathematician")
        if state.get("pending") and kind != "question":
            raise ValueError(
                "recover the pending reservation before requesting a waiver"
            )
        now = time.time()
        pause = dict(
            kind=kind, prior_phase=state["phase"], asked_at=now, deadline=None, **fields
        )
        if kind == "question":
            timeout = state["contract"]["budget"].get("mathematician_timeout_seconds")
            if timeout is not None:
                pause["deadline"] = now + timeout
        else:
            name, bound = fields["floor"], fields["proposed_value"]
            _waivable(state, name, bound)
            pause["payload"] = dict(
                campaign=state["campaign"],
                profile_digest=state["profile_digest"],
                floor=name,
                bound=bound,
                scope="campaign",
                reason=fields["reason"],
            )
        state["pause"] = pause
        result = dict(paused=True, **pause)
        record(
            db,
            state,
            "ask_mathematician" if kind == "question" else "request_waiver",
            result,
        )
        return result


def ask_mathematician(root, question, evidence, default_if_no_answer):
    return _open_question(
        root,
        "question",
        {
            "question": _text(question, "question"),
            "evidence": _text(evidence, "evidence"),
            "default_if_no_answer": _text(default_if_no_answer, "default_if_no_answer"),
        },
    )


# Only lower bounds that the workers enforce are adjustable. The requirements
# to measure a radius sweep and a step check, and every capture gate, stay fixed.
WAIVABLE_MINIMA = {
    "budget": ("data_share_min", "flowttd_share_min", "reserve_min_seconds"),
    "pilot": ("evaluations_min", "chance_valid_min"),
    "data_nevergrad": (
        "run_evaluations_min",
        "run_evaluations_per_site",
        "training_min",
        "training_per_site",
        "elite_reference_min",
        "holdout_min",
        "holdout_fraction",
    ),
    "flow_model": ("width_min", "depth_min", "heads_min"),
    "fit": ("batch_min", "fit_passes", "refit_passes", "validation_block_min"),
    "flowttd": ("live_iterations_min", "informative_fraction_min"),
}
_SCALE_PATHS = {
    "training_min": ("data_nevergrad", "training_min"),
    "elite_reference_min": ("data_nevergrad", "elite_reference_min"),
    "fit_passes": ("fit", "fit_passes"),
    "live_iterations": ("flowttd", "live_iterations_min"),
}


def waiver_path(state, name):
    """Accept an exact component-qualified minimum or one registered scale alias."""
    if not isinstance(name, str):
        raise ValueError("the floor must be a named numerical minimum")
    if (
        name in state["floors"]["waivers"]["expensive_verifier_scales"]
        and name in _SCALE_PATHS
    ):
        return _SCALE_PATHS[name]
    section, sep, key = name.partition(".")
    if sep and key in WAIVABLE_MINIMA.get(section, ()):
        return section, key
    raise ValueError(
        "floor is not waivable; use an eligible component-qualified minimum"
    )


def _waivable(state, name, value):
    section, key = waiver_path(state, name)
    current = state["floors"][section][key]
    if (
        type(value) is not type(current)
        or not math.isfinite(value)
        or not 0 < value < current
    ):
        raise ValueError(
            "waiver must lower a named floor to a positive bound of the same type"
        )


def request_waiver(root, floor, proposed_value, reason):
    return _open_question(
        root,
        "waiver",
        dict(
            floor=floor, proposed_value=proposed_value, reason=_text(reason, "reason")
        ),
    )


def approve_waiver(state, payload):
    """Called by the operator's signed waiver path inside its writer transaction."""
    pause = state.get("pause")
    if not pause or pause["kind"] != "waiver" or pause["payload"] != payload:
        raise ValueError("signed waiver does not match the pending request")
    _waivable(state, payload["floor"], payload["bound"])
    state["pause"] = None


def _answer(db, state, answer, default):
    result = dict(
        paused=False,
        question=state["pause"]["question"],
        answer=answer,
        default_applied=default,
    )
    state["pause"] = None
    record(db, state, "ask_mathematician", result)
    return result


def steer(root, answer):
    answer = _text(answer, "answer")
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        pause = state.get("pause")
        if not pause:
            return None
        if pause["kind"] == "waiver":
            if answer.strip().lower().partition(":")[0] not in ("decline", "deny"):
                raise ValueError(
                    "sign the waiver with waive or use steer 'decline: reason'"
                )
            result = dict(
                paused=False, approved=False, floor=pause["floor"], answer=answer
            )
            state["pause"] = None
            record(db, state, "request_waiver", result)
            return result
        return _answer(db, state, answer, False)


def expire(root, now=None):
    """Apply a question default once, only when its signed timeout has elapsed."""
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        pause = state.get("pause")
        if not pause or pause["kind"] != "question" or pause["deadline"] is None:
            return None
        if (time.time() if now is None else now) < pause["deadline"]:
            return None
        return _answer(db, state, pause["default_if_no_answer"], True)


def handlers(root):
    from agenticdd.marvin.designs import ask_flow, evaluate_design, propose_design

    from agenticdd.marvin.analysis_tool import analyze
    from agenticdd.marvin.problem import read_problem

    funcs = (
        read_problem,
        analyze,
        evaluate_design,
        propose_design,
        read_buffer,
        read_history,
        read_reference,
        ask_flow,
        ask_mathematician,
        request_waiver,
    )
    return {f.__name__: partial(f, Path(root)) for f in funcs}


def tools_for(root):
    page = {
        "offset": {"type": "integer", "minimum": 0},
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": _policy()["marvin_llm"]["buffer_page_max"],
        },
    }
    txt = {"type": "string"}
    from agenticdd.marvin.problem import describe

    with runtime._connect(root) as db:
        state = runtime._read(db)
    example = describe(state)
    description = (
        " Format "
        + json.dumps(example["format"])
        + ". Example "
        + json.dumps(example["valid_example"], separators=(",", ":"))
    )
    design = {"object": {"type": "object"}, "reason": txt}
    return [
        schema(
            "evaluate_design",
            "Verify one design or a list of up to sixteen." + description,
            {
                **design,
                "object": {
                    "oneOf": [
                        {"type": "object"},
                        {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 16,
                            "items": {"type": "object"},
                        },
                    ]
                },
            },
            tuple(design),
        ),
        schema(
            "propose_design",
            "Verify and propose a training design." + description,
            {**design, "source": {"enum": ["pattern", "recalled"]}},
            ("object", "reason", "source"),
        ),
        schema(
            "read_buffer",
            "Read public representatives and their origin by page.",
            {
                **page,
                "detail_cursor": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "index": {"type": "integer", "minimum": 1},
                        "character": {"type": "integer", "minimum": 0},
                    },
                    "required": ["index", "character"],
                },
                "origin": {"enum": [*ORIGINS, None]},
                "sort": {"enum": ["reward", "index", "recent"]},
            },
        ),
        schema(
            "read_history",
            "Read stage actions, iterations, or report bins.",
            {**page, "stage": txt},
            ("stage",),
        ),
        schema(
            "read_reference",
            "Read a Part B section; continue at next_offset if present.",
            {"section": txt, "offset": page["offset"]},
            ("section",),
        ),
        schema(
            "read_problem",
            "Read the mathematical adapter and verifier interface.",
            {
                "section": {"enum": ["object", "verifier", "constraints", "encodings"]},
                "offset": page["offset"],
            },
            ("section",),
        ),
        schema(
            "analyze",
            "Run a bounded Python calculation on the public buffer using numpy and scipy.",
            {"code": txt, "reason": txt},
            ("code", "reason"),
        ),
        schema(
            "ask_flow",
            "Draw from the current flow without verification. Parent is a design or public buffer index.",
            {
                "parent": {
                    "oneOf": [{"type": "object"}, {"type": "integer", "minimum": 1}]
                },
                "radius": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                **page,
            },
            ("parent", "radius"),
        ),
        schema(
            "ask_mathematician",
            "Pause for a mathematician's answer.",
            {k: txt for k in ("question", "evidence", "default_if_no_answer")},
            ("question", "evidence", "default_if_no_answer"),
        ),
        schema(
            "request_waiver",
            "Pause to request a signed reduction of one floor.",
            {"floor": txt, "proposed_value": {"type": "number"}, "reason": txt},
            ("floor", "proposed_value", "reason"),
        ),
    ]
