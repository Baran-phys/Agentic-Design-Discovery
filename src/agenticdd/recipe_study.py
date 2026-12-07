"""Host-owned development trials on the five frozen N=21 fields."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager

from agenticdd import recipe_adviser


STATE = "recipe-study.json"
WORKER = Path(__file__).with_name("n21_recipe_oracle.py")
# The original v1 ledger omitted this field. Its published evaluator digest is immutable.
INITIAL_V1_ORACLE_SHA256 = "da44dc0b5391f90e07cbc5bf6feb61d69dd4b762585b1007853d46ce9fd01e1d"
FITS = tuple(range(632101, 632106))
ARMS = ("flow", "zero", "gaussian", "identity")
PARENTS = {"development": 32, "confirmation": 64}
SIBLINGS = 16
OBJECTIVE = {
    "direction": "maximize",
    "gate": ("For each of five fits the learned draws must reach the parent hit rate and yield more "
             "distinct qualifying new classes than each of zero field, Gaussian and identity."),
    "all_pass": "One plus the sum of distinct qualifying new learned classes per fit divided by all learned draws.",
    "any_fail": ("Minus the sum, over fits, of missing quality hits and additional distinct classes required "
                 "to pass the gate, divided by all learned draws."),
    "uncertainty": ("The reported standard deviation measures spread among the trees of the fitted forest. "
                    "Its coverage on fresh parents or optimizer seeds has not been calibrated."),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    """Atomically publish a complete JSON document; never expose partial receipts."""
    data = json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


def radius_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.01 <= value <= 0.28:
        raise ValueError("Radius must be between 0.01 and 0.28")
    return round(float(value), 13)


def registration(path):
    if not WORKER.is_file():
        raise ValueError("the recipe study is not part of this release: its worker script is not published")
    spec = read(path)
    required = {"profile", "profile_sha256", "device", "oracle_python", "seed", "trials"}
    if not isinstance(spec, dict) or set(spec) - {"oracle_sha256"} != required:
        raise ValueError("Expected profile, profile_sha256, device, oracle_python, seed and trials")
    profile = (path.parent / spec["profile"]).resolve(strict=True)
    if sha(profile) != spec["profile_sha256"]:
        raise ValueError("Frozen oracle profile digest mismatch")
    native = read(profile)
    if not isinstance(native, dict) or native.get("schema") != "cf-n21-radius-oracle-v1":
        raise ValueError("A native frozen N=21 oracle profile is required")
    fits = native.get("checkpoints", {})
    panels = native.get("panels", {})
    if (native.get("floor_ticks") != 173280913 or set(fits) != {str(s) for s in FITS}
            or set(panels) != set(PARENTS)):
        raise ValueError("Profile must bind both panels, the N=21 quality floor and all five fields")
    panel_hashes = [panels[split]["panel_sha256"] for split in PARENTS]
    if len(set(panel_hashes)) != 2 or any(
        not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
        for value in [*fits.values(), *panel_hashes]
    ):
        raise ValueError("Expected distinct panel digests and valid SHA-256 digests for every frozen field")
    python = (path.parent / spec["oracle_python"]).absolute()
    if not python.is_file() or not os.access(python, os.X_OK) or spec["device"] not in ("cpu", "cuda"):
        raise ValueError("Provide the frozen worker Python executable and cpu or cuda device")
    integer(spec["trials"], 1, 256, "Development trial budget")
    integer(spec["seed"], 0, 2**32-1, "Optimizer seed")
    digest = sha(WORKER)
    if spec.get("oracle_sha256", digest) != digest:
        raise ValueError("Frozen worker digest differs from the requested registration")
    return dict(spec, profile=str(profile), oracle_python=str(python), oracle_sha256=digest)


def bound_registration(spec):
    return {"oracle_sha256": INITIAL_V1_ORACLE_SHA256, **spec}


def require_registered_worker(spec):
    if sha(WORKER) != bound_registration(spec)["oracle_sha256"]:
        raise ValueError("Frozen worker differs from the registered evaluator")


def initialize(root, spec):
    root.mkdir(exist_ok=False, parents=True)
    write(root / STATE, {"schema": "agenticdd.frozen-n21-recipes.v1", "registration": spec, "history": []})


def snapshot(root):
    state = read(root / STATE)
    rows = state["history"]
    spec = state["registration"]
    pending = next((r["number"] for r in rows if r["status"] == "reserved"), None)
    best = max((row for row in rows if row["status"] == "complete"),
               key=lambda row: (row["utility"], -row["radius"]), default=None)
    incumbent = {key: best[key] for key in ("number", "radius", "utility")} if best else None
    return {"study": "frozen-n21", "optimizer": "SMAC3", "incumbent": incumbent,
            "profile_sha256": spec["profile_sha256"], "seed": spec["seed"],
            "oracle_sha256": bound_registration(spec)["oracle_sha256"],
            "revision": len(rows), "spent": len(rows), "budget": spec["trials"], "pending": pending,
            "unit": "one development radius on five frozen fits", "repairs_per_trial": 10240,
            "history": rows, "objective": OBJECTIVE}


_SUGGEST = object()


def advice(root, radius=_SUGGEST):
    view = snapshot(root)
    measured = [row for row in view["history"] if row["status"] == "complete"]
    if radius is not _SUGGEST:
        return recipe_adviser.predict(measured, radius=radius_value(radius), seed=view["seed"])
    if view["pending"] is not None or view["spent"] >= view["budget"]:
        raise ValueError("No available development trial")
    excluded = [row["radius"] for row in view["history"] if row["status"] == "failed"]
    proposal = recipe_adviser.suggest(measured, seed=view["seed"], limit=view["budget"], exclude=excluded)
    return proposal


@contextmanager
def locked(root):
    with (root / "recipe.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield lock


def summarize(result, radius, split, profile_sha):
    n = PARENTS[split]
    draws = n * SIBLINGS
    expected_calls = len(FITS) * len(ARMS) * draws
    if (result["split"] != split or result["radius"] != radius or result["profile_sha256"] != profile_sha
            or result["parents"] != n or result["repairs"] != expected_calls
            or [row["seed"] for row in result["fits"]] != list(FITS)):
        raise ValueError("Frozen result differs from the reserved panel, recipe or cost")
    total_distinct = total_missing = passed = 0
    metrics = []
    for row in result["fits"]:
        if row["draws"] != draws or row["repairs"] != len(ARMS)*draws or row["parent_count"] != n:
            raise ValueError("Unexpected fit denominators")
        hit = integer(row["hits"], 0, draws, "Learned hits")
        parent_hits = integer(row["parent_hits"], 0, n, "Source hits")
        distinct = row["distinct_new"]
        if set(distinct) != set(ARMS):
            raise ValueError("Expected the learned and three fixed control counts")
        for arm in ARMS:
            integer(distinct[arm], 0, hit if arm == "flow" else draws, "Distinct classes")
        gap = hit - parent_hits*SIBLINGS
        advantage = distinct["flow"] - max(distinct[a] for a in ARMS[1:])
        qualifies = gap >= 0 and advantage > 0
        if row["quality_hit_surplus"] != gap or row["distinct_advantage"] != advantage or row["passed"] is not qualifies:
            raise ValueError("Independent reconstruction of the native gate disagreed")
        total_distinct += distinct["flow"]
        total_missing += max(0, -gap) + max(0, 1-advantage)
        passed += int(qualifies)
        metrics.append({"seed": row["seed"], "parent_hits": parent_hits, "hits": hit, "distinct_new": distinct,
                        "quality_hit_surplus": gap, "distinct_advantage": advantage, "passed": qualifies})
    utility = (1 + total_distinct/(len(FITS)*draws)) if passed == len(FITS) else -total_missing/(len(FITS)*draws)
    return {"utility": utility, "metrics": {"passes": passed, "learned_classes": total_distinct, "fits": metrics,
                                             "repairs": expected_calls, "panel_sha256": result["panel_sha256"]}}


def check_native_receipt(result, profile, split, device, registered_digest):
    registration = read(profile)
    if registration.get("schema") != "cf-n21-radius-oracle-v1":
        raise ValueError("A native frozen N=21 oracle profile is required")
    fits = {str(fit["seed"]): fit["fit_sha256"] for fit in result["fits"]}
    if (fits != registration["checkpoints"] or result["device"] != device
            or result["panel_sha256"] != registration["panels"][split]["panel_sha256"]
            or result["oracle_sha256"] != registered_digest):
        raise ValueError("Frozen worker, checkpoint, device or parent panel differs from registration")


def load_result(spec, radius, split, dest):
    profile = Path(spec["profile"])
    if sha(profile) != spec["profile_sha256"]:
        raise ValueError("Frozen oracle profile digest mismatch")
    result = read(dest / "result.json")
    check_native_receipt(result, profile, split, spec["device"], bound_registration(spec)["oracle_sha256"])
    return summarize(result, radius, split, spec["profile_sha256"])


def run_worker(spec, radius, split, dest, pass_fds=()):
    profile = Path(spec["profile"])
    if sha(profile) != spec["profile_sha256"]:
        raise ValueError("Frozen oracle profile digest mismatch")
    require_registered_worker(spec)
    args = [spec["oracle_python"], str(WORKER), "evaluate", "--profile", str(profile), "--radius", str(radius),
            "--split", split, "--result-dir", str(dest), "--device", spec["device"]]
    log = dest.with_suffix(".log")
    with log.open("x") as output:
        subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, check=True, pass_fds=pass_fds)
    return load_result(spec, radius, split, dest)


def evaluate(root, radius, expected_revision):
    from agenticdd.llm.host import current_tool_call
    radius = radius_value(radius)
    with locked(root) as lock:
        state = read(root / STATE)
        spec, rows = state["registration"], state["history"]
        integer(expected_revision, 0, 256, "Expected revision")
        if expected_revision != len(rows):
            raise ValueError("Stale study revision")
        if any(r["status"] == "reserved" for r in rows):
            raise ValueError("An interrupted trial is pending operator recovery")
        if len(rows) >= spec["trials"]:
            raise ValueError("Development budget exhausted")
        if any(r["radius"] == radius for r in rows):
            raise ValueError("Already charged this radius on this panel")
        if sha(Path(spec["profile"])) != spec["profile_sha256"]:
            raise ValueError("Frozen oracle profile digest mismatch")
        require_registered_worker(spec)
        measured = [row for row in rows if row["status"] == "complete"]
        forecast = recipe_adviser.predict(measured, radius=radius, seed=spec["seed"])
        row = {"number": len(rows) + 1, "radius": radius, "status": "reserved", "forecast": forecast}
        if current_tool_call() is not None:
            row["marvin_call"] = current_tool_call()
        dest = root / f"trial-{row['number']:03d}"
        rows.append(row)
        write(root / STATE, state)
        start = time.monotonic()
        try:
            summary = run_worker(spec, radius, "development", dest, pass_fds=(lock.fileno(),))
            row.update(status="complete", **summary, result_sha256=sha(dest / "result.json"))
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__} (see operator trial log)")
            with dest.with_suffix(".log").open("a") as log:
                print(exc, file=log)
            raise RuntimeError(f"Charged development trial {row['number']} failed. See {dest.name}.log") from exc
        finally:
            row["elapsed_seconds"] = time.monotonic() - start
            write(root / STATE, state)
        return row


def recover(root, revision):
    """Reconcile a worker after host interruption without launching it again."""
    with locked(root):
        state = read(root / STATE)
        rows = state["history"]
        if not rows or rows[-1]["status"] != "reserved" or revision != len(rows):
            raise ValueError("No interrupted reservation at that revision")
        row = rows[-1]
        result = root / f"trial-{row['number']:03d}" / "result.json"
        try:
            summary = load_result(state["registration"], row["radius"], "development", result.parent)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="failed", error=f"Interrupted worker: {exc}")
        else:
            row.update(status="complete", **summary, result_sha256=sha(result))
        write(root / STATE, state)
        return row
