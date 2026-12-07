"""Public operator and Marvin entry points for an independently funded move trial."""

import argparse
from collections import Counter
import json
from pathlib import Path

from agenticdd import move_study as study
from agenticdd.contract import digest, encoded, integer, score_value
from agenticdd.move_reporting import raw_matches_repaired, verified_move_report


def parents(root, offset=0, limit=4):
    from contextlib import closing

    integer(offset, "parent page offset", 0)
    integer(limit, "parent page length", 1)
    if limit > 16:
        raise ValueError("Request at most 16 public parents")
    with closing(study._db(root)) as db:
        records = study._config(db)["snapshot"]["parents"]
    return dict(
        total=len(records),
        offset=offset,
        rows=[
            {k: row[k] for k in ("key", "score", "object") if k in row}
            for row in records[offset : offset + limit]
        ],
    )


def _summary(result):
    summary = {
        k: (
            {field: value for field, value in body.items() if field != "receipts"}
            if k in ("control", "proposal")
            else body
        )
        for k, body in result.items()
    }
    summary["verified_move_report"] = verified_move_report(result)
    return summary


# A field request pages one recorded value as canonical JSON text, even for large tensors.
OUTCOME_FIELDS = ("receipt", "parent", "raw", "move_output", "repair_input", "proposed_object", "repaired",
                  "object", "key", "verified_score", "witness", "failure")
FIELD_PAGE_CHARS = 1024


def _inline_field(row, name):
    size = len(encoded(row[name]))
    if size <= 512:
        return row[name]
    return {"field": name, "json_characters": size}


def _draw_summary(row, certificate, *, show_objects=False):
    item = {key: row[key] for key in ("index", "valid", "admissible", "charged")}
    if "failure" in row:
        item["failure"] = {key: row["failure"][key] for key in ("kind", "stage")}
    elif row["admissible"]:
        item["verified_score"] = _inline_field(row, "verified_score")
        item["class_sha256"] = digest(row["key"])
    if certificate is not None:
        item.update(receipt_hash=certificate["receipt_hash"], cumulative_charge=certificate["cost"])
    if show_objects:
        item["raw_matches_repaired"] = raw_matches_repaired(row)
        for name in ("parent", "proposed_object", "repaired", "object", "witness", "charges"):
            if name in row:
                item[name] = _inline_field(row, name)
    return item


def _arm_summary(arm, certificates):
    rows = arm["receipts"]
    scored = [row for row in rows if "failure" not in row and row["valid"] and row["admissible"]]
    failures = Counter(row["failure"]["kind"] for row in rows if "failure" in row)
    # A collection's utility can be a class count. Rank this diagnostic by its
    # explicitly named score, preserving the separate, host-reported arm utility.
    best = max(scored, key=lambda row: score_value(row["verified_score"]), default=None)
    score_counts = Counter(str(row["verified_score"]) for row in scored)
    return {
        **{key: arm[key] for key in ("utility_before", "utility", "gain", "charged", "remaining", "target_reached")},
        "score_stage": "after_repair",
        "valid_draws": len(scored),
        "invalid_candidates": failures["invalid_candidate"],
        "execution_errors": failures["execution_error"],
        "distinct_classes": len({digest(row["key"]) for row in scored}),
        "distinct_proposed_objects": len({digest(row["proposed_object"]) for row in rows if "proposed_object" in row}),
        "score_counts": dict(score_counts) if len(encoded(score_counts)) <= 1024 else None,
        "best_scored_draw": (
            _draw_summary(best, certificates.get(best["index"]), show_objects=True) if best is not None else None
        ),
    }


def _outcomes(root, request_id, arm, offset=0, limit=4, field=None, char_offset=0):
    if arm not in ("control", "proposal"):
        raise ValueError("Choose control or proposal")
    integer(offset, "offset", 0)
    integer(limit, "receipt page length", 1)
    integer(char_offset, "JSON character offset", 0)
    if limit > 16:
        raise ValueError("Request at most 16 receipts")
    if field is not None and field not in OUTCOME_FIELDS:
        raise ValueError("Choose a public receipt field")
    if field is None and char_offset:
        raise ValueError("A JSON character offset requires a field")
    result = study.receipt(root, request_id)["result"][arm]
    rows = result["receipts"]
    page = dict(request_id=request_id, arm=arm, offset=offset, total=len(rows))
    if field is not None:
        if offset >= len(rows) or (field != "receipt" and field not in rows[offset]):
            raise ValueError("No recorded field at this draw offset")
        row = rows[offset]
        value = encoded(row if field == "receipt" else row[field]).decode("ascii")
        if char_offset > len(value):
            raise ValueError("Offset past the end of the recorded field")
        end = min(char_offset + FIELD_PAGE_CHARS, len(value))
        return dict(**page, index=rows[offset]["index"], field=field, char_offset=char_offset,
                    content=value[char_offset:end], next_char_offset=end if end < len(value) else None)
    certificates = {c["index"]: c for c in result["certificates"]}
    return dict(
        **page, summary=_arm_summary(result, certificates),
        rows=[_draw_summary(row, certificates.get(row["index"]), show_objects=limit == 1)
              for row in rows[offset : offset + limit]],
    )


def _inspect(root):
    state = study.inspect(root)
    settled = next((trial for trial in reversed(state["trials"]) if not trial["pending"]), None)
    if settled:
        result = study.receipt(root, settled["request_id"])["result"]
        state["verified_move_report"] = verified_move_report(result)
    return state


def handlers(root):
    return {
        "inspect_move_trial": lambda: _inspect(root),
        "read_problem_package": lambda **kw: study.read(root, **kw),
        "read_move_parents": lambda **kw: parents(root, **kw),
        "preview_move_trial": lambda program: study.preview(root, program),
        "run_move_trial": lambda proposal, request_id: _summary(study.run(root, proposal, request_id)),
        "read_move_outcomes": lambda **kw: _outcomes(root, **kw),
    }


def _observed_pair_id(events):
    answered = None
    for event in reversed(events):
        if event["kind"] == "assistant":
            answered = event["request_id"]
            continue
        if event["kind"] in ("research_dispatched", "report_dispatched"):
            if event["request_id"] == answered:
                # Retries share a request ID. Only the last dispatch before the reply
                # supplied the context Marvin actually used.
                answered = None
                summary = event.get("context_view", {}).get("state_summary", {})
                settled = summary.get("last_settled")
                if isinstance(settled, dict) and isinstance(settled.get("request_id"), str):
                    return settled["request_id"]
            continue
        initial = event["index"] == 0 and event["kind"] == "user"
        tool = event.get("tool_name") if event["kind"] == "tool" else None
        if not initial and tool not in ("run_move_trial", "read_move_outcomes", "inspect_move_trial"):
            continue
        try:
            page = json.loads(event["content"])
        except ValueError:
            continue  # Failed tool calls are also retained in the journal.
        if not isinstance(page, dict):
            continue
        pair_id = page.get("request_id")
        if initial or tool == "inspect_move_trial":
            # Only use a pair visible in the historical prompt or inspection. A later
            # operator settlement must not retroactively change this session's finding.
            pair_id = page.get("verified_move_report", {}).get("request_id")
            if pair_id is None:
                settled = [t["request_id"] for t in page.get("trials", []) if t.get("pending") is False]
                pair_id = settled[0] if len(settled) == 1 else None
        if isinstance(pair_id, str):
            return pair_id
    return None


def published_result(root, state):
    """Keep the original reply and attach the finding for the pair visible to this session."""
    if state.get("status") != "completed" or not (root / study.STATE).is_file():
        return state
    from agenticdd.llm import host

    with host._lock(root / "host", read_only=True):
        _, events = host._load(root / "host")
    pair_id = _observed_pair_id(events)
    if pair_id is None:
        return state
    receipt = study.receipt(root, pair_id)
    return {**state, "verified_move_report": verified_move_report(receipt["result"])}


def recover(root):
    """Complete only an existing numerical reservation and reconcile its host tool response."""
    from contextlib import closing

    from agenticdd.llm import host
    from agenticdd.contract import encoded

    def idle():
        with closing(study._db(root)) as db:
            row = db.execute("SELECT id,proposal FROM trials WHERE result IS NULL").fetchone()
        if row is None:
            return {"recovered": False}
        result = study.run(root, json.loads(row[1]), row[0])
        return {"recovered": True, "trial": _summary(result)}

    def recorded(call, request_id):
        args = call.get("arguments", {})
        if call["name"] == "run_move_trial" and isinstance(args.get("request_id"), str):
            pair_id = args["request_id"]
            with closing(study._db(root)) as db:
                row = db.execute("SELECT proposal FROM trials WHERE id=?", (pair_id,)).fetchone()
            if row is not None and row[0] == encoded(args.get("proposal")):
                return _summary(study.run(root, args["proposal"], pair_id))
        return {"status": "No matching numerical reservation for interrupted call", "executed": False}

    if not (root / "host").is_dir():
        return idle()
    return host.reconcile_tools(
        root / "host", reconcile=lambda: {"instrument": "move-trial"}, recovered_result=recorded, if_idle=idle
    )


def session(root, model, provider, max_steps, append_only_limits):
    from agenticdd.llm import host
    from agenticdd.cli import schema

    page = {"offset": {"type": "integer"}, "limit": {"type": "integer"}}
    tools = [
        schema(
            "inspect_move_trial",
            "Inspect the pinned control, allowance, remaining pairs and optional evidence.",
        ),
        schema(
            "read_problem_package",
            "List or read the published mathematical package source and documentation.",
            {"member": {"type": "string"}, **page},
        ),
        schema("read_move_parents", "Inspect public starting objects and exact scores.", page),
        schema(
            "preview_move_trial",
            "Quote a proposed program and both per-draw reservations before forecasting.",
            {"program": {"type": "object"}},
            ("program",),
        ),
        schema(
            "run_move_trial",
            "Commit one fresh equal-allowance pair; reuse the request ID for retries.",
            {"proposal": {"type": "object"}, "request_id": {"type": "string"}},
            ("proposal", "request_id"),
        ),
        schema(
            "read_move_outcomes",
            "Read a settled arm’s counts, best draw and receipt page. Use limit=1 for small objects at "
            "one draw. Choose a field or 'receipt' for the entire draw at that offset; concatenate its JSON text "
            "pages using next_char_offset until null.",
            {"request_id": {"type": "string"}, "arm": {"enum": ["control", "proposal"]}, **page,
             "field": {"type": "string", "enum": list(OUTCOME_FIELDS)}, "char_offset": {"type": "integer"}},
            ("request_id", "arm"),
        ),
    ]
    prompt = """Read the public problem package and parent evidence. State a mathematical hypothesis and a
falsifiable prediction about contract utility versus the pinned control. Commit a proposal with fields
hypothesis (text), prediction (text), evidence (list of public source or receipt references), program.
The bounded program is {"edits":[{"path":[...],"value":expression},...]}. All edits are simultaneous
replacements of existing numeric leaves of the decoded candidate. Expressions are finite numeric constants,
["get","candidate",...path], ["get","parent",...path], ["add"|"sub"|"mul"|"mod",a,b], or
["randbelow",positive_integer]. The empty edits list is the identity. Both arms have the same allowance.
Call preview_move_trial before making a cost-sensitive prediction. Explain what result would change your next decision. Use one stable request_id per pair, retry
the same request after interruption. Exact scores and actual charges come from host receipts. A single
pair can win, tie or lose. Use verified_move_report.statement for the measured finding. A proposal
is the decoded edit before repair. The verifier scores the repaired object. Use the receipt for the
coordinates and score. Label any explanation as a hypothesis. A post-repair gain alone cannot
establish that the raw edit is admissible, improves the score, or disproves local optimality under
that edit. Interpret optional sequential evidence only for its reported null. This
separate experiment cannot update the live campaign, numerical settings or contract."""
    return host.create_session(
        root / "host",
        user_prompt=json.dumps(_inspect(root)),
        system_prompt=prompt,
        tools=tools,
        transport="provider" if provider else "external_host",
        model=model,
        provider=provider,
        max_steps=max_steps,
        append_only_limits=append_only_limits,
    )


def main(argv):
    p = argparse.ArgumentParser(prog="agenticdd discovery move-trial")
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("init", "inspect", "read", "preview", "run", "receipt", "report", "replay", "recover"):
        a = sub.add_parser(name)
        a.add_argument("root", type=Path)
        if name == "init":
            a.add_argument("--campaign", required=True, type=Path)
            a.add_argument(
                "--budget", required=True, type=int, help="Total separate numerical tariff allowance"
            )
            a.add_argument("--pairs", type=int, default=1)
            a.add_argument(
                "--public-member",
                required=True,
                action="append",
                help="Exact text member of the admitted wheel",
            )
            a.add_argument("--recipe", type=json.loads, help="Assert the expected incumbent recipe")
            a.add_argument(
                "--evidence-bound",
                type=int,
                help="Opt into sequential evidence for differences clipped at this magnitude",
            )
        if name == "preview":
            a.add_argument("--program", required=True, type=Path)
        if name == "read":
            a.add_argument("--member")
            a.add_argument("--offset", type=int, default=0)
            a.add_argument("--limit", type=int, default=12000)
        if name in {"run", "receipt", "report", "replay"}:
            a.add_argument("--request-id", required=True)
        if name == "run":
            a.add_argument("--proposal", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        if a.action == "init":
            out = study.initialize(
                a.root,
                a.campaign,
                a.budget,
                a.public_member,
                pairs=a.pairs,
                recipe=a.recipe,
                evidence_bound=a.evidence_bound,
            )
        elif a.action == "inspect":
            out = study.inspect(a.root)
        elif a.action == "read":
            out = study.read(a.root, a.member, a.offset, a.limit)
        elif a.action == "preview":
            out = study.preview(a.root, json.loads(a.program.read_bytes()))
        elif a.action == "run":
            out = study.run(a.root, json.loads(a.proposal.read_bytes()), a.request_id)
        elif a.action == "recover":
            out = recover(a.root)
        elif a.action == "receipt":
            out = study.receipt(a.root, a.request_id)
        elif a.action == "report":
            out = verified_move_report(study.receipt(a.root, a.request_id)["result"])
        else:
            out = study.replay(a.root, a.request_id)
    except (ValueError, KeyError, OSError, RuntimeError) as err:
        p.exit(1, f"{p.prog}: {err}\n")
    print(json.dumps(out, allow_nan=False, sort_keys=True))
