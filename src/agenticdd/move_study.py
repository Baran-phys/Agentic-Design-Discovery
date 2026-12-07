"""One independently funded, paired development experiment on a pinned campaign snapshot."""

import fcntl
import io
import json
import secrets
import sqlite3
import tempfile
import zipfile
from contextlib import closing, contextmanager
from fractions import Fraction
from hashlib import sha256
from pathlib import Path, PurePosixPath

from agenticdd import cycle, development
from agenticdd.contract import digest, encoded, integer, keys

STATE = "move-trial.sqlite3"


def public_sources(wheel, members, *, expected_sha256=None):
    """The operator publishes individual text members of the admitted wheel."""
    if not members or len(members) > 64 or len(set(members)) != len(members):
        raise ValueError("Select 1 to 64 distinct public source or documentation members")
    sources = {}
    archive_bytes = Path(wheel).read_bytes()
    if expected_sha256 is not None and sha256(archive_bytes).hexdigest() != expected_sha256:
        raise ValueError("Public source differs from the admitted wheel")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for name in members:
            path = PurePosixPath(name)
            metadata = (
                len(path.parts) == 2 and path.parent.name.endswith(".dist-info") and path.name == "METADATA"
            )
            if (
                path.is_absolute()
                or path.as_posix() != name
                or ".." in path.parts
                or (path.suffix not in {".py", ".md", ".rst", ".txt"} and not metadata)
                or "\\" in name
            ):
                raise ValueError("Invalid public package member")
            if name not in archive.namelist() or archive.getinfo(name).file_size > 256_000:
                raise ValueError(f"Unknown or oversized public member {name}")
            sources[name] = archive.read(name).decode("utf-8")
    return sources


def _db(root, *, read_only=False):
    mode = "ro" if read_only else "rw"
    return sqlite3.connect((Path(root) / STATE).resolve().as_uri() + f"?mode={mode}", uri=True)


def create_database(root, config, checkpoint, sources):
    from agenticdd.paired_moves import TARIFF_VERSION

    config = dict(config, tariff_version=TARIFF_VERSION)
    with closing(sqlite3.connect(root / STATE)) as db, db:
        db.execute("CREATE TABLE setup(config BLOB, checkpoint BLOB, sources BLOB)")
        db.execute("INSERT INTO setup VALUES (?,?,?)", (encoded(config), checkpoint, encoded(sources)))
        db.execute("""CREATE TABLE trials(
            id TEXT PRIMARY KEY, proposal BLOB NOT NULL, stream TEXT NOT NULL UNIQUE,
            result BLOB, charge INTEGER NOT NULL DEFAULT 0)""")


def _incumbent(state):
    contract = state["contract"]
    for row in reversed(state["history"]):
        if row.get("action") == "capture" and row.get("outcome") == "search":
            break
        if (
            row.get("action") == "search"
            and row.get("mode", "live") == "live"
            and row.get("outcome") in {"search", "refit"}
        ):
            # The live sampler/constraints are already in the snapshot. Include the
            # actual sibling grouping even when it wasn't a SMAC hyperparameter.
            return {
                k: row["settings"][k]
                for k in ("radius", "local_action", "group_size")
                if k in row["settings"]
            }, f"live revision {row['revision']}"
    default = contract["research"]["default_recipe"]
    return {k: v for k, v in default.items() if k not in {"steps", "sampler", "constraint_index"}}, (
        "contract default with the actual captured sampler"
    )


def initialize(root, campaign, budget, members, *, pairs=1, recipe=None, evidence_bound=None):
    """Open the source database read-only and copy only the numerical starting state."""
    from agenticdd.admission import resolve
    from agenticdd.policy import FlowPolicy

    root, campaign = Path(root).resolve(), Path(campaign).resolve()
    if campaign == root or campaign in root.parents:
        raise ValueError("Use a separate trial directory outside the source campaign")
    integer(budget, "study budget", 2)
    integer(pairs, "pair count", 1)
    if pairs > 1024 or budget % (2 * pairs):
        raise ValueError(
            "The study budget must split evenly between both arms of every pair (up to 1024 pairs)"
        )
    if evidence_bound is not None:
        integer(evidence_bound, "positive clipping bound for sequential evidence", 1)
    source = (campaign / "discovery.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source, uri=True)) as db:
        db.execute("BEGIN")
        state = cycle._load(db)
        if (
            state["pending"]
            or state["phase"] not in {"search", "refit"}
            or "development_snapshot" not in state
            or not state.get("admission")
            or "target" not in state["contract"].get("terminal_utility", {})
        ):
            raise ValueError(
                "A settled, post-capture snapshot with an admitted package and contract target is required"
            )
        contract = state["contract"]
        record = state["admission"]
        from agenticdd.policy_tasks import policy_task
        task = policy_task(contract, resolve(contract, record))
        if type(development.strategy(task)) is not development.FrozenParentStrategy:
            raise ValueError("This experiment requires the frozen-parent sampling strategy")
        if state["policy_version"] != FlowPolicy.for_task(task, state["device"]).version:
            raise ValueError("Checkpoint belongs to another policy implementation")
        # Freeze the actual current arm including its live archive and latest NFT checkpoint.
        development.freeze(state, task)
        snapshot = state["development_snapshot"]
        checkpoint = cycle._Checkpoints(db).get(snapshot["checkpoint"])
    current, recipe_source = _incumbent(state)
    if recipe is not None and encoded(recipe) != encoded(current):
        raise ValueError("Requested control differs from the current campaign recipe")
    sources = public_sources(record["wheel"], members, expected_sha256=record["approval"]["wheel_sha256"])
    cfg = dict(
        contract=contract,
        contract_hash=digest(contract),
        snapshot=snapshot,
        snapshot_hash=digest(snapshot),
        recipe=current,
        recipe_source=recipe_source,
        campaign_revision=state["revision"],
        source_data_hash=state["data_hash"],
        source_phase=state["phase"],
        admission=record,
        package_hash=record["approval"]["wheel_sha256"],
        budget=budget,
        pairs=pairs,
        allowance=budget // (2 * pairs),
        evidence={"clip": evidence_bound} if evidence_bound else None,
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / "study"
        staged.mkdir()
        create_database(staged, cfg, checkpoint, sources)
        if root.exists():
            raise ValueError("Trial directory already exists")
        staged.rename(root)
    return inspect(root)


def _config(db):
    cfg = json.loads(db.execute("SELECT config FROM setup").fetchone()[0])
    if digest(cfg["contract"]) != cfg["contract_hash"] or digest(cfg["snapshot"]) != cfg["snapshot_hash"]:
        raise ValueError("Move study snapshot or contract pin changed")
    return cfg


def read(root, member=None, offset=0, limit=12000):
    integer(offset, "source offset", 0)
    integer(limit, "source page length", 1)
    if limit > 16000:
        raise ValueError("Source page exceeds 16000 characters")
    with closing(_db(root)) as db:
        cfg = _config(db)
        sources = json.loads(db.execute("SELECT sources FROM setup").fetchone()[0])
    if member is None:
        return {"package_sha256": cfg["package_hash"], "members": sorted(sources)}
    if not isinstance(member, str) or member not in sources:
        raise ValueError("Member is outside the published package view")
    content = sources[member]
    return dict(
        member=member,
        package_sha256=cfg["package_hash"],
        offset=offset,
        total=len(content),
        sha256=sha256(content.encode()).hexdigest(),
        content=content[offset : offset + limit],
    )


def _exact_e_value(value):
    # Python limits conversion of large integers to decimal strings. Hex is exact
    # and has linear conversion cost even over hundreds of rational-valued pairs.
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 2048:
        return f"{value.numerator:#x}/{value.denominator:#x}"
    return str(value)


def evidence(spec, results):
    """Fixed betting fraction for the conditional null E[clip(D,-B,B) | past] <= 0."""
    if spec is None:
        return None
    bound = spec["clip"]
    wealth = Fraction(1)
    peak = wealth
    n = 0
    incomplete = 0
    for result in results:
        if not result["complete"]:
            # Outcome-dependent truncation can selectively hide a loss. The
            # smallest possible full-horizon factor is valid on every path.
            wealth /= 2
            incomplete = 1
            break
        delta = Fraction(result["paired_gain_difference"])
        wealth *= 1 + max(-bound, min(delta, bound)) / (2 * Fraction(bound))
        peak = max(peak, wealth)
        n += 1
    return dict(
        complete_pairs=n,
        incomplete_pairs=incomplete,
        e_value=_exact_e_value(wealth),
        maximum=_exact_e_value(peak),
        clip=bound,
        incomplete_rule="Use the minimum possible factor 1/2 and end the study",
        null="Conditional expected paired utility difference clipped to [-clip,clip] is nonpositive",
        unit="one complete fresh equal-allowance pair; one locked move in this study",
    )


def _results(db):
    for (data,) in db.execute("SELECT result FROM trials WHERE result IS NOT NULL ORDER BY rowid"):
        yield json.loads(data)


def _terminal(cfg, result):
    return not result["complete"] or (
        cfg["contract"].get("terminal_utility", {}).get("stop_scope") == "any_public_hit"
        and any(result[arm]["target_reached"] for arm in ("control", "proposal"))
    )


def _settled_context(db, trial):
    from agenticdd.move_reporting import verified_move_report

    registration, result = db.execute("SELECT proposal,result FROM trials WHERE id=?", (trial["request_id"],)).fetchone()
    proposal = json.loads(registration)
    result = json.loads(result)
    summary = {**trial, "hypothesis": proposal["hypothesis"], "prediction": proposal["prediction"]}
    summary.update({key: result[key] for key in ("complete", "paired_gain_difference", "program_hash")})
    summary["verified_move_report"] = verified_move_report(result)
    for arm in ("control", "proposal"):
        outcome = result[arm]
        certificates = outcome["certificates"]
        summary[arm] = {
            **{key: outcome[key] for key in ("utility_before", "utility", "gain", "charged", "failures", "target_reached")},
            "draws": len(outcome["receipts"]),
            "last_certificate": {
                key: certificates[-1][key] for key in ("index", "cost", "verified_score", "receipt_hash")
            } if certificates else None,
        }
    return summary


def inspect(root, *, for_context=False):
    with closing(_db(root, read_only=True)) as db:
        db.execute("BEGIN")
        cfg = _config(db)
        trials = db.execute("SELECT id,charge,result IS NULL FROM trials ORDER BY rowid").fetchall()
        charged = sum(charge for _, charge, _ in trials)
        reserved = 2 * cfg["allowance"] * sum(pending for _, _, pending in trials)
        sequential = evidence(cfg["evidence"], _results(db))
        history = [dict(request_id=i, charged=c, pending=bool(p)) for i, c, p in trials]
        trial_state = {"trials": history}
        if for_context:
            settled = next((trial for trial in reversed(history) if not trial["pending"]), None)
            trial_state = {
                "trial_count": len(history),
                "pending": next((trial for trial in history if trial["pending"]), None),
                "last_settled": _settled_context(db, settled) if settled else None,
            }
    return {
        **{
            k: cfg[k]
            for k in (
                "recipe",
                "recipe_source",
                "campaign_revision",
                "source_data_hash",
                "source_phase",
                "tariff_version",
                "snapshot_hash",
                "contract_hash",
                "package_hash",
                "budget",
                "pairs",
                "allowance",
            )
            if k in cfg
        },
        "problem": {
            field: cfg["contract"][field]
            for field in (
                "task",
                "version",
                "objective",
                "hard_constraints",
                "constraints",
                "repair",
                "verifier",
                "equivalence",
                "known_bounds",
                "quality_bar",
                "terminal_utility",
            )
            if field in cfg["contract"]
        },
        "proposal_tariff": "scalar-edits-v1; one separate tariff unit per executed VM work unit",
        "sampler": cfg["snapshot"].get("sampler"),
        "objective": cfg["contract"].get("terminal_utility"),
        "utility_before": cfg["snapshot"].get("utility_before"),
        "checkpoint": cfg["snapshot"]["checkpoint"],
        "parents": len(cfg["snapshot"].get("parents", [])),
        "charged": charged,
        "reserved": reserved,
        "remaining": cfg["budget"] - charged - reserved,
        **trial_state,
        "sequential_evidence": sequential,
    }


def _validate_proposal(proposal):
    from agenticdd.move_program import work_bound

    if not isinstance(proposal, dict):
        raise ValueError("Expected Marvin proposal object")
    keys(proposal, {"hypothesis", "prediction", "evidence", "program"})
    for field in ("hypothesis", "prediction"):
        if not isinstance(proposal[field], str) or not proposal[field].strip() or len(proposal[field]) > 4096:
            raise ValueError(f"Supply a concise {field} before spending")
    refs = proposal["evidence"]
    if (
        not isinstance(refs, list)
        or not 1 <= len(refs) <= 16
        or any(not isinstance(ref, str) or not ref.strip() or len(ref) > 1024 for ref in refs)
    ):
        raise ValueError("Cite the public evidence behind this move")
    work_bound(proposal["program"])


def _task(cfg):
    from agenticdd.admission import resolve

    from agenticdd.policy_tasks import policy_task
    return policy_task(cfg["contract"], resolve(cfg["contract"], cfg["admission"]))


def _arguments(cfg, proposal):
    from agenticdd.paired_moves import TARIFF_VERSION

    if cfg.get("tariff_version") != TARIFF_VERSION:
        raise ValueError("This host does not implement the pinned move-trial tariff")
    return dict(
        contract=cfg["contract"],
        snapshot=cfg["snapshot"],
        recipe=cfg["recipe"],
        allowance=cfg["allowance"],
        program=proposal["program"],
    )


def _quote(cfg, proposal):
    from agenticdd.paired_moves import quote

    return quote(task=_task(cfg), **_arguments(cfg, proposal))


def preview(root, program):
    """Quote this program and both per-draw costs without sampling or reserving."""
    with closing(_db(root)) as db:
        cfg = _config(db)
    return _quote(cfg, {"program": program})


def _execute(root, cfg, proposal, stream):
    from agenticdd.paired_moves import run_pair
    from agenticdd.policy import FlowPolicy

    with closing(_db(root)) as db:
        checkpoint = db.execute("SELECT checkpoint FROM setup").fetchone()[0]

    class PinnedCheckpoint:
        def get(self, key):
            if key != cfg["snapshot"]["checkpoint"] or sha256(checkpoint.encode()).hexdigest() != key:
                raise ValueError("Frozen checkpoint digest mismatch")
            return checkpoint

    task = _task(cfg)
    return run_pair(
        task=task,
        policy=FlowPolicy.for_task(task, cfg["snapshot"]["device"]),
        store=PinnedCheckpoint(),
        stream=stream,
        **_arguments(cfg, proposal),
    )


@contextmanager
def _writer(root):
    with (root / "move.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _receipt(result, request_id, proposal, cfg, stream):
    return dict(
        result,
        request_id=request_id,
        program_hash=digest(proposal["program"]),
        contract_hash=cfg["contract_hash"],
        snapshot_hash=cfg["snapshot_hash"],
        stream=stream,
    )


def run(root, proposal, request_id):
    root = Path(root)
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
        raise ValueError("Supply a stable request ID of at most 128 characters")
    _validate_proposal(proposal)
    body = encoded(proposal)
    with _writer(root), closing(_db(root)) as db:
        cfg = _config(db)
        existing = db.execute(
            "SELECT proposal,stream,result FROM trials WHERE id=?", (request_id,)
        ).fetchone()
        if existing:
            saved, stream, result = existing
            if body != saved:
                raise ValueError("Request ID is already bound to another proposal")
            if result is not None:
                return json.loads(result)
        else:
            count = db.execute("SELECT count(*) FROM trials").fetchone()[0]
            last = db.execute("SELECT proposal,result FROM trials ORDER BY rowid DESC LIMIT 1").fetchone()
            if last and last[1] is None:
                raise ValueError("Resume the pending request before starting another pair")
            if count >= cfg["pairs"] or (last and _terminal(cfg, json.loads(last[1]))):
                raise ValueError("Study has reached its pair limit or a terminal public hit")
            if last and last[0] != body:
                raise ValueError("The hypothesis, prediction, evidence and move are locked for this study")
            _quote(cfg, proposal)
            stream = secrets.token_hex(16)
            db.execute("INSERT INTO trials(id,proposal,stream) VALUES (?,?,?)", (request_id, body, stream))
            db.commit()  # Durable reservation before any numerical work.
        result = _execute(root, cfg, proposal, stream)
        costs = [result[arm]["charged"] for arm in ("control", "proposal")]
        if any(type(c) is not int or not 0 <= c <= cfg["allowance"] for c in costs) or result[
            "charged"
        ] != sum(costs):
            raise ValueError("Paired worker exceeded or misreported its authorized charges")
        result = _receipt(result, request_id, proposal, cfg, stream)
        db.execute(
            "UPDATE trials SET result=?,charge=? WHERE id=?", (encoded(result), sum(costs), request_id)
        )
        db.commit()
        return result


def receipt(root, request_id):
    with closing(_db(root, read_only=True)) as db:
        cfg = _config(db)
        row = db.execute("SELECT proposal,result FROM trials WHERE id=?", (request_id,)).fetchone()
    if not row or row[1] is None:
        raise ValueError("No completed trial with this request ID")
    return dict(
        registration=json.loads(row[0]),
        result=json.loads(row[1]),
        provenance={
            key: cfg[key]
            for key in (
                "package_hash",
                "source_data_hash",
                "source_phase",
                "campaign_revision",
                "recipe_source",
                "tariff_version",
            )
            if key in cfg
        },
    )


def replay(root, request_id):
    item = receipt(root, request_id)
    with closing(_db(root)) as db:
        cfg = _config(db)
    saved = item["result"]
    measured = _execute(root, cfg, item["registration"], saved["stream"])
    reconstructed = _receipt(measured, request_id, item["registration"], cfg, saved["stream"])
    if encoded(reconstructed) != encoded(saved):
        raise ValueError("Numerical replay disagrees with the settled trial")
    return dict(request_id=request_id, matched=True, receipt_sha256=digest(saved))
