"""Operator-only, immutable re-interpretations of retained mathematical observations."""
import argparse
import json
import os
from collections import Counter
from copy import deepcopy
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

from agenticdd import comparator, cycle, development, public_contract, success
from agenticdd.contract import reward_mode, digest, encoded, score_value, validate
from agenticdd.problems import get_task
from agenticdd.stages import satisfies_constraints, verified


def _records(state):
    for split, rows in state["data"].items():
        yield "source", split, 0, rows
    if state.get("nevergrad"):
        yield "acquisition", "nevergrad_source", 0, comparator.source_receipt(state).get("public_candidates", [])

        yield "nevergrad", "nevergrad", 0, state["nevergrad"]["rows"]
    if state["baseline"]:
        yield "baseline", "baseline", 0, state["baseline"]["rows"]
    for panel_index, panel in enumerate(state["capture"]):
        yield "capture", "zero", panel_index, panel["zero_rows"]
        for ckpt, policy in panel["by_policy"].items():
            yield "capture", ckpt, panel_index, policy["rows"]
    for event in state["history"]:
        if event.get("mode") == "snapshot" and "result" in event:
            yield "snapshot", "development", event["revision"], event["result"]["receipts"]
    for arm, body in state["arms"].items():
        yield "search", arm, 0, body["rows"]


def _native(root, contract):
    # evidence() reads one SQLite transaction, including all action rows.
    state = cycle.evidence(root)
    old = state["contract"]
    if contract["version"] == old["version"] and digest(contract) != state["contract_hash"]:
        raise ValueError("A changed scientific definition requires a new contract version")
    mutable = {"version", "equivalence", "quality_bar", "task"}
    changed = {k for k in old.keys() | contract.keys() if old.get(k) != contract.get(k)}
    if changed - mutable:
        raise ValueError("Cannot rescore changes to " + ", ".join(sorted(changed - mutable)))
    old_spec = old["task"]
    spec = contract["task"]
    if {k for k in spec.keys() | old_spec.keys() if spec.get(k) != old_spec.get(k)} - {"equivalence"}:
        raise ValueError("The scoring view must use the same mathematical instance")
    approval = state.get("admission")
    if approval:
        from agenticdd.admission import resolve
        if digest(contract) != state["contract_hash"]:
            revised = Path(approval["wheel"]).parent / (digest(contract) + ".json")
            if not revised.is_file():
                raise ValueError("Missing admission approval for revised scoring contract")
            updated = json.loads(revised.read_bytes())
            if updated["approval"]["wheel_sha256"] != approval["approval"]["wheel_sha256"]:
                raise ValueError("Scoring view requires the originally approved wheel")
            approval = updated
        task = resolve(contract, approval)
    else:
        task = get_task(spec)
    validate(contract, task)
    if task.version != state["task_version"]:
        raise ValueError("Scoring view requires the original adapter version")
    rows, known = [], set()
    trial_constraints, live_constraints = development.historical_constraints(state)
    for stage, arm, panel, records in _records(state):
        expected_hash, expected_version = state["contract_hash"], old["version"]
        if stage == "acquisition":
            receipt = state["nevergrad"]["source_metadata"]
            expected_hash, expected_version = receipt["input_contract_hash"], receipt["input_contract"]["version"]
        for offset, row in enumerate(records):
            original = row.get("contract_hash", expected_hash)
            if original != expected_hash or row.get("contract_version", expected_version) != expected_version:
                raise ValueError("Record belongs to a different campaign contract")
            if "repaired_input" in row:
                obj = row["repaired_input"]
            else:
                obj = row.get("repaired", row.get("object"))
                if obj is None:
                    raise ValueError("Legacy row lacks a retained repaired object")
            checked = verified(task, deepcopy(obj), contract["invalid_reward"])
            valid = checked["valid"]
            key, score = checked["key"], checked["score"]
            if stage == "search":
                sampler_constraints = development.live_constraints_at(live_constraints, row)
            elif stage == "capture":
                sampler_constraints = state["capture"][panel]["settings"].get("constraints", contract["constraints"])
            elif stage == "snapshot":
                sampler_constraints = trial_constraints.get(panel, row.get("sampler_constraints", contract["constraints"]))
            else:
                sampler_constraints = None
            if "sampler_constraints" in row and row["sampler_constraints"] != sampler_constraints:
                raise ValueError("Receipt sampler constraints differ from registered stage settings")
            qualifies = valid and score_value(score) >= score_value(contract["quality_bar"])
            if qualifies and (success.enabled(contract) or stage == "snapshot" or reward_mode(contract) == "qualifying_new_class"):
                qualifies = satisfies_constraints(task, checked, contract, sampler_constraints)
            rows.append(dict(stage=stage, arm=arm, panel=panel, offset=offset,
                             raw_sha256=digest(row["raw"]) if "raw" in row else None,
                             repaired_sha256=digest(obj), valid=valid, score=score, key=key,
                             sampler_constraints=sampler_constraints,
                             qualifies=bool(qualifies), novel_to_source=bool(valid and stage != "source" and key not in known)))
            if valid and stage == "source":
                known.add(key)
    counts = Counter(row["stage"] for row in rows)
    return dict(source=dict(contract_hash=state["contract_hash"], contract_version=old["version"],
                            revision=state["revision"], data_hash=state["data_hash"],
                            ledger_hash=digest(state)),
                rows=rows, summary=dict(records=len(rows), by_stage=dict(counts),
                                        qualifying=sum(row["qualifies"] for row in rows)))


def _reader(name):
    if name == "campaign":
        return _native
    entries = metadata.entry_points()
    group = "agenticdd.evidence_readers"
    matches = (entries.select(group=group, name=name) if hasattr(entries, "select") else
               [ep for ep in entries.get(group, ()) if ep.name == name])
    if len(matches) != 1:
        raise ValueError(f"Expected one installed evidence reader named {name!r}")
    return next(iter(matches)).load()


def read_view(path):
    document = json.loads(Path(path).read_bytes())
    view = document["view"]
    if (view["schema"] != "agenticdd.scoring-view.v1"
            or digest(view["contract"]) != view["contract_hash"] or digest(view) != document["view_sha256"]):
        raise ValueError("Invalid scoring view schema or digest")
    return view


def rescore(root, contract, output, *, reader="campaign"):
    """Build a reproducible view; publication cannot overwrite existing files."""
    root, output = Path(root), Path(output)
    if not isinstance(contract, dict) or not isinstance(contract.get("version"), str) or not contract["version"].strip():
        raise ValueError("A named contract version is required")
    result = _reader(reader)(root, contract)
    view = dict(schema="agenticdd.scoring-view.v1", contract_hash=digest(contract), contract=contract,
                reader=reader, source=result["source"], rows=result["rows"], summary=result["summary"])
    receipt = dict(view_sha256=digest(view), contract_hash=view["contract_hash"], summary=view["summary"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(encoded(dict(view=view, view_sha256=receipt["view_sha256"])))
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o444)
            try:
                os.link(temporary, output)
            except FileExistsError:
                if digest(read_view(output)) != receipt["view_sha256"]:
                    raise ValueError("The destination already contains a different immutable view")
        finally:
            temporary.unlink(missing_ok=True)
    return receipt


def compare_views(left, right):
    left, right = read_view(left), read_view(right)
    if left["reader"] != right["reader"] or left["contract_hash"] != right["contract_hash"]:
        raise ValueError("Cannot compare observations from different contracts or readers")
    return dict(contract_hash=left["contract_hash"], left=left["summary"], right=right["summary"])


def main(argv):
    parser = argparse.ArgumentParser(prog="agenticdd discovery")
    sub = parser.add_subparsers(dest="op", required=True)
    view = sub.add_parser("rescore")
    view.add_argument("source", type=Path)
    view.add_argument("--contract", type=Path, required=True)
    view.add_argument("--output", type=Path, required=True)
    view.add_argument("--reader", default="campaign")
    compare = sub.add_parser("compare-views")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.op == "rescore":
            result = rescore(args.source, public_contract.translate(json.loads(args.contract.read_bytes())), args.output, reader=args.reader)
        else:
            result = compare_views(args.left, args.right)
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, allow_nan=False, sort_keys=True))
