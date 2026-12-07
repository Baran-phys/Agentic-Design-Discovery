"""Protocol 3 public observations, provenance and post-settlement training candidates."""
import json

from agenticdd.contract import encoded, score_value
from agenticdd.stages import seed_parent


def page(db, offset, limit):
    total = db.execute("SELECT COUNT(*) FROM public_draws").fetchone()[0]
    rows = db.execute("SELECT body FROM public_draws ORDER BY id LIMIT ? OFFSET ?", (limit, offset))
    public = []
    for body, in rows:
        row = json.loads(body)
        if row.pop("withheld", False):
            row = {field: row[field] for field in ("stage", "arm", "revision", "offset")}
            row["withheld"] = True
        public.append(row)
    return dict(kind="buffer", offset=offset, total=total, rows=public)


def protected_keys(state):
    split = state.get("training_validation")
    if split is None:
        return set()
    return set(split["heldout_keys"]).union(r["key"] for r in state["data"]["reference"])


def training_candidates(state, name):
    if name != "nft":
        return list(state["arms"][name]["promoted"].values())
    original = {r["key"] for r in state["data"]["train"]}
    eligible = (r for k,r in state["public_buffer"]["representatives"].items() if k not in original)
    # Train on diverse elites rather than letting abundant inferior control draws swamp the source.
    # Limit new classes to one corpus worth and give priority to high verified scores.
    return sorted(eligible, key=lambda r: (-score_value(r["score"]), r["key"]))[:len(state["data"]["train"])]


def add(state, db, task, stage, arm, revision, rows, *, first_offset=0):
    buffer = state["public_buffer"]
    excluded_keys = protected_keys(state)
    held_roots = set(state["training_validation"]["heldout_roots"])
    for offset, row in enumerate(rows, first_offset):
        origin = dict(stage=stage, arm=arm, revision=revision, offset=offset)
        if stage == "search":
            origin.update(arm=row["action_arm"], offset=row["action_offset"], action_id=row["action_id"])
        obj = row.get("object", row.get("repaired"))
        score = row["score"] if "score" in row else row["verified_score"]
        withheld = row["key"] in excluded_keys or row.get("root") in held_roots
        eligible = (row["valid"] and row.get("admissible", True)
                    and not withheld
                    and task.admissible(obj, state["contract"]["constraints"]))
        observed = {**origin, "object":obj, "key":row["key"], "score":score, "valid":row["valid"],
                    "eligible":bool(eligible), "withheld": withheld, "witness":row.get("witness")}
        for field in ("root", "step", "seed", "repair_seed", "parent_key", "policy_hash", "iteration", "group", "occurrence"):
            if field in row:
                observed[field] = row[field]
        db.execute("INSERT INTO public_draws(body) VALUES (?)", (encoded(observed),))
        buffer["occurrences"] += 1
        if not eligible:
            continue
        key = row["key"]
        old = buffer["representatives"].get(key)
        if old is not None and score_value(old["score"]) >= score_value(score):
            continue
        selected = dict(object=obj, key=key, score=score, witness=row["witness"], origin=origin)
        if "root" in row:
            selected["root"] = row["root"]
        buffer["representatives"][key] = selected
        if "nft" in state["arms"]:
            seed_parent(state["arms"]["nft"]["archive"], selected, origin)


def initialize(state, db, task, receipt):
    db.execute("CREATE TABLE public_draws(id INTEGER PRIMARY KEY, body BLOB NOT NULL)")
    state["public_buffer"] = {"occurrences":0, "representatives":{}}
    if receipt is None:
        add(state, db, task, "source", "provided", 0, state["data"]["train"])
    else:
        path = getattr(receipt, "ledger_path", None)
        if path is None:
            raise ValueError("Protocol 3 requires the authenticated acquisition observation ledger")
        with path.open("rb") as stream:
            add(state, db, task, "acquisition", "nevergrad_source", 0,
                (row for row in map(json.loads, stream) if row["split"] == "train"))


def publish(state, db, task, event, result, ng_before, action_cursor):
    stage, revision = event["action"], event["revision"]
    if event.get("mode") == "snapshot":
        add(state, db, task, "development", "snapshot", revision, result["receipts"])
    elif stage == "capture":
        panel = state["capture"][-1]
        for checkpoint, group in panel["by_policy"].items():
            names = [name for name, value in panel["arm_checkpoints"].items() if value == checkpoint]
            add(state, db, task, stage, "+".join(sorted(names)), revision, group["rows"])
        add(state, db, task, stage, "zero_field", revision, panel["zero_rows"])
    elif stage == "baseline":
        add(state, db, task, stage, "random_start", revision, state["baseline"]["rows"])
    elif stage == "search":
        offsets = dict(db.execute("SELECT arm,COUNT(*) FROM actions WHERE id<=? GROUP BY arm", (action_cursor,)))
        def settled_actions():
            query = "SELECT id,arm,body FROM actions WHERE id>? ORDER BY id"
            for ident, owner, body in db.execute(query, (action_cursor,)):
                offset = offsets.get(owner, 0)
                offsets[owner] = offset + 1
                yield dict(json.loads(body), action_arm=owner, action_offset=offset, action_id=ident)
        add(state, db, task, stage, None, revision, settled_actions())
    if "nevergrad" in state:
        add(state, db, task, "classical", state["nevergrad"]["optimizer"], revision,
            state["nevergrad"]["rows"][ng_before:], first_offset=ng_before)
    if stage == "fit" and "nft" in state["arms"]:
        for row in state["public_buffer"]["representatives"].values():
            seed_parent(state["arms"]["nft"]["archive"], row, row["origin"])
