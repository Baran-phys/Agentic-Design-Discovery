"""Marvin's own programs as a source of data.

In the data stage Marvin may pass a Python program with the settings of the
``acquire`` action. The program defines ``generate(seed)`` and returns a list of
designs. The host runs it once per run in the analysis sandbox (numpy and scipy,
no network, no files, a CPU limit), verifies every returned design exactly and
records it in the ledger. A program run is treated like an optimizer run: its
designs enter the training, held-out or sealed reference sets by run, under the
same per-run cap and the same elite threshold. Runs are divided between the
three sets in proportion to what each needs.
"""
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

PREFIX = "program:"
MARKER = "AGENTICDD-PROGRAM-OUTPUT:"
DESIGNS_PER_RUN_MAX = 16
RUNS_PER_CALL_MAX = 64
CODE_BYTES_MAX = 65536
RUN_SECONDS = 31

HARNESS = '''

# ---- appended by the host: call generate(seed) and print its designs
import json as _json
_designs = generate({seed})
if isinstance(_designs, dict):
    _designs = [_designs]
print()
print({marker!r} + _json.dumps(list(_designs)))
'''


def validate_settings(settings):
    """Take the two program settings out of the acquire settings and check them."""
    code = settings.pop("program", None)
    runs = settings.pop("program_runs", None)
    if code is None and runs is None:
        return {}
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > CODE_BYTES_MAX:
        raise ValueError("program must be Python source of at most 64 KiB that defines generate(seed)")
    if "def generate" not in code:
        raise ValueError("program must define generate(seed), which returns a list of designs")
    if type(runs) is not int or not 1 <= runs <= RUNS_PER_CALL_MAX:
        raise ValueError(f"program_runs must be an integer in [1, {RUNS_PER_CALL_MAX}]")
    return {"program": code, "program_runs": runs}


def identity(code):
    return sha256(code.encode()).hexdigest()


def name(code):
    return PREFIX + identity(code)[:12]


def is_program(optimizer):
    return isinstance(optimizer, str) and optimizer.startswith(PREFIX)


SPLIT_ORDER = ("train", "reference", "heldout", "probe")
SAFETY = 1.25  # the held-out sets get a quarter more than their share, because the elite threshold is set by training
FUTILE_RUNS = 16  # Nevergrad runs in a row that add nothing to a sealed set before the stage stops and says so


def split_shares(training_kept, reference_goal, heldout_goal, elite_fraction, caps=None, probe_runs=0):
    """How many runs each set still needs, as weights for dividing the program runs of one call.

    The arguments are what is missing: kept training designs, and elite designs of the two sealed sets.

    Only a fraction of the kept designs passes the elite threshold, so a set that must hold
    g elite designs needs about g / elite_fraction kept designs. ``caps`` gives the number of
    designs a run may contribute to each set. The probe set takes runs only when Nevergrad is
    switched off (``probe_runs`` > 0); otherwise Nevergrad fills it.
    """
    caps = caps or {}
    shares = {
        "train": training_kept / caps.get("train", 1),
        "reference": SAFETY * reference_goal / elite_fraction / caps.get("reference", 1),
        "heldout": SAFETY * heldout_goal / elite_fraction / caps.get("heldout", 1),
        "probe": float(probe_runs),
    }
    shares = {k: v for k, v in shares.items() if v > 0}
    return shares or {"train": 1.0}  # every set is full: further runs can only improve the training elite


def next_split(counts, shares):
    """The set that is furthest behind its share; ``counts`` holds the runs each set already has."""
    return min((k for k in SPLIT_ORDER if k in shares),
               key=lambda k: ((counts.get(k, 0) + 0.5) / shares[k], SPLIT_ORDER.index(k)))


def store(root, code):
    """Keep the program with the campaign, under its hash."""
    folder = Path(root) / "programs"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (identity(code) + ".py")
    if not path.is_file():
        path.write_text(code, encoding="utf-8")
    return path


def parse_output(text):
    """The list of designs a run printed, or (None, reason)."""
    at = text.rfind(MARKER)
    if at < 0:
        return None, "the program did not return from generate(seed)"
    try:
        designs = json.loads(text[at + len(MARKER):].strip().splitlines()[0])
    except (ValueError, IndexError):
        return None, "the returned designs are not JSON (numpy arrays must be converted with .tolist())"
    if not isinstance(designs, list) or not all(isinstance(d, dict) for d in designs):
        return None, "generate(seed) must return a list of designs, each an object as evaluate_design takes it"
    if len(designs) > DESIGNS_PER_RUN_MAX:
        return None, f"a run may return at most {DESIGNS_PER_RUN_MAX} designs"
    return designs, None


def run_once(code, seed, deadline):
    """One sandboxed run. Returns (designs or None, reason, seconds)."""
    from agenticdd.marvin.analysis_tool import execute

    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="agenticdd-program-") as workdir:
            work = Path(workdir).resolve()
            (work / "input").mkdir()
            result = execute(work, code + HARNESS.format(seed=int(seed), marker=MARKER),
                             min(deadline, time.monotonic() + RUN_SECONDS), fit_context=False)
    except Exception as error:  # the sandbox itself failed; the run yields nothing
        return None, f"sandbox: {error}", time.monotonic() - started
    seconds = time.monotonic() - started
    if not result.get("ok"):
        return None, "the program failed: " + str(result.get("output", ""))[-600:], seconds
    if result.get("truncated"):
        return None, "the returned designs are too large: one run may print at most 32 KiB", seconds
    designs, reason = parse_output(str(result.get("output", "")))
    return designs, reason, seconds


def run_many(code, seeds, workers, deadline):
    """Run the program once per seed, several at a time; results keep the order of the seeds."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda seed: run_once(code, seed, deadline), seeds))
