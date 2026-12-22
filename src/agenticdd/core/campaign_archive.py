"""Offline, non-destructive transport of one settled protocol 6 database."""

from contextlib import ExitStack, closing, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import tempfile

from agenticdd.contract import digest, encoded
from agenticdd.core import archive_stream as stream, ledger, runtime
from agenticdd.marvin.prompt import FILES


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _directory(path):
    path = Path(path).absolute()
    _check(not path.is_symlink() and path.is_dir(), "expected an existing private directory")
    return path.resolve()


def _regular(path):
    info = path.lstat()
    _check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "expected a single regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _sidecars(path):
    for suffix in ("-wal", "-shm", "-journal"):
        _check(not os.path.lexists(str(path) + suffix), "pending SQLite sidecar")


@contextmanager
def _offline(root, *, restore=False):
    """Keep both locks until publication. SQLite only opens our scratch copy."""
    lock_path, path = root / "discovery.lock", root / runtime.DATABASE
    lock_identity = _regular(lock_path)
    with ExitStack() as stack:
        lock = stack.enter_context(lock_path.open("rb"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _sidecars(path)
        source = None
        if os.path.lexists(path):
            if restore:
                raise FileExistsError(path)
            before = _regular(path)
            # POSIX needs a writable descriptor for an exclusive record lock.
            # Do not open a second descriptor of this inode during the operation.
            source = stack.enter_context(path.open("r+b"))
            fcntl.lockf(source, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _check(source.read(20)[18:20] == b"\x01\x01", "expected a rollback-journal SQLite database")
            source.seek(0)

        def unchanged():
            _sidecars(path)
            _check(_regular(lock_path) == lock_identity, "changed campaign lock")
            if source is not None:
                _check(before == _regular(path), "changed source database")
            elif os.path.lexists(path):
                raise FileExistsError(path)

        unchanged()
        yield source, unchanged


_FOLDERS = ("marvin-reference", "checkpoints", "fit-corpora", "programs", "source-roots")


def _companions(root):
    files = {}
    for folder in _FOLDERS:
        directory = root / folder
        if not os.path.lexists(directory):
            continue
        for path in _directory(directory).iterdir():
            before = _regular(path)
            pin = stream.file_hash(path)
            _check(before == _regular(path), "changed campaign file")
            if folder != "marvin-reference":
                expected = pin + (".py" if folder == "programs" else "")
                _check(path.name == expected, f"changed {folder} artifact")
            files[str(path.relative_to(root))] = pin
    return files


# Read only the metadata needed to authorize transport. No occurrence or
# training packets are read, and no user code or verifier is loaded.
_REFS = {
    f"results.{stage}.{name}": folder
    for folder, names in (
        ("checkpoints", ("checkpoint", "fit_checkpoint", "start_checkpoint",
                         "loss_checkpoint", "nft_reference_checkpoint")),
        ("fit-corpora", ("corpus", "supervised_corpus")),
    )
    for stage in ("fit", "refit", "live")
    for name in names
}
_REFS.update({"results.screen.fit_checkpoint": "checkpoints",
              "results.screen.selected_checkpoint": "checkpoints",
              "results.screen.source_fit_checkpoint": "checkpoints"})
_FIELDS = ("contract", "root", "campaign", "seed", "mode", "revision", "phase",
           "started", "ended", "prompt_receipt.sha256", "exact_final", "exact.owed", *_REFS)


def _references(db, files):
    # Project identifiers only, including traces from completed acquisition runs.
    programs = [pin[:12] for name, pin in files.items() if name.startswith("programs/")]
    for field, attr, folder in (
        ("acquire.roots", "trace_sha256", "source-roots"),
        ("acquire.roots", "optimizer", "programs"),
        ("acquire.program_runs", "program", "programs"),
        ("fit.selection_candidates", "checkpoint", "checkpoints"),
        ("refit.selection_candidates", "checkpoint", "checkpoints"),
        ("screen.small_probes", "checkpoint", "checkpoints"),
        ("screen.radius_sweep.cells", "checkpoint", "checkpoints"),
    ):
        for pin, in db.execute(
            "SELECT json_extract(r.value, ?) FROM session, json_each(state, ?) r",
            ("$." + attr, "$.results." + field),
        ):
            if folder == "programs":
                if attr == "optimizer" and not str(pin).startswith("program:"):
                    continue
                _check(isinstance(pin, str) and pin.startswith("program:") and
                       programs.count(pin[8:]) == 1, "missing or ambiguous program")
            else:
                _check(isinstance(pin, str) and files.get(f"{folder}/{pin}") == pin,
                       f"missing {folder} artifact")


def _binding(db, root, files):
    paths = ",".join("?" for _ in _FIELDS)
    rows = db.execute(f"""
        SELECT json_extract(state,{paths}),
               json_type(state,'$.exact_timing'),
               json_type(state,'$.pending'), json_type(state,'$.pause'),
               json_type(state,'$.ordinary_check'), id
        FROM session
    """, ["$." + key for key in _FIELDS]).fetchmany(2)
    _check(len(rows) == 1 and rows[0][-1] == 1, "missing or ambiguous campaign session")
    raw, timing, pending, pause, ordinary, _ = rows[0]
    state = dict(zip(_FIELDS, json.loads(raw)))
    contract = state["contract"]
    _check(isinstance(contract, dict) and contract.get("discovery_protocol") == 6,
           "archive requires protocol 6")
    ledger.bind(db, contract)
    campaign = digest([contract, state["seed"], state["mode"], str(root)])
    _check(state["root"] == str(root) and state["campaign"] == campaign, "campaign identity mismatch")
    _check(type(state["revision"]) is int and state["revision"] >= 0 and
           state["phase"] in runtime.TERMINAL - {"interrupted"} and
           all(type(t) in (float, int) and math.isfinite(t) for t in (state["started"], state["ended"])) and
           state["ended"] >= state["started"] and
           all(t in (None, "null") for t in (pending, pause, ordinary)), "campaign has not settled")
    if timing is None:
        _check(state["exact_final"] is None and not state["exact.owed"], "outstanding final checks")
    else:
        _check(timing == "object" and state["exact_final"] == "settled" and state["exact.owed"] is False,
               "missing or outstanding final checks")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='pending_targets'").fetchone():
        _check(not db.execute("SELECT 1 FROM pending_targets LIMIT 1").fetchone(), "pending target checks")
    pins = state["prompt_receipt.sha256"]
    _check(isinstance(pins, dict) and set(pins) == set(FILES) and
           all(files.get("marvin-reference/" + name) == pins[name] and pins[name] for name in FILES),
           "missing or changed campaign reference")
    for key, folder in _REFS.items():
        pin = state[key]
        if pin is not None:
            _check(isinstance(pin, str) and files.get(f"{folder}/{pin}") == pin, f"missing {folder} artifact")
    _references(db, files)
    return dict(format="agenticdd-archive-v1", campaign=campaign, contract_sha256=digest(contract),
                revision=state["revision"], storage=contract.get("ledger_storage", "legacy"),
                artifacts_sha256=digest(files))


def _validate(root, restored, files):
    with restored.open("rb") as f:
        _check(f.read(20)[18:20] == b"\x01\x01", "invalid database header")
    with closing(sqlite3.connect(restored.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        _check(db.execute("PRAGMA quick_check(1)").fetchone() == ("ok",), "damaged database")
        return _binding(db, root, files)


def _name(codec):
    _check(isinstance(codec, str) and codec in stream.EXTENSIONS, "invalid archive codec")
    return "ledger." + stream.EXTENSIONS[codec]


def pack(root, dest, codec="lzma"):
    root, dest = _directory(root), Path(dest).absolute()
    name = _name(codec)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    parent = _directory(dest.parent)
    dest = parent / dest.name
    # Different spellings or a bind mount can designate the same directory.
    # Check the object, including a direct alias of a companion directory.
    for ancestor in dest.parents:
        if ancestor.samefile(root):
            top = dest.relative_to(ancestor).parts[0].casefold()
            _check(top not in _FOLDERS and not top.startswith(runtime.DATABASE),
                   "archive destination conflicts with campaign files")
        for folder in _FOLDERS:
            companion = root / folder
            _check(not companion.exists() or not ancestor.samefile(companion),
                   "archive destination is inside campaign files")
    with _offline(root) as (source, unchanged), tempfile.TemporaryDirectory(dir=parent) as work:
        _check(source is not None, "missing campaign database")
        size = os.fstat(source.fileno()).st_size
        stream.require_space(parent, size + stream.pack_reserve(size))
        files = _companions(root)
        staged = Path(work) / "archive"
        staged.mkdir(mode=0o700)
        packed, copy = staged / name, Path(work) / runtime.DATABASE
        receipt = stream.compress(source, packed, codec)
        stream.restore(packed, copy, receipt)
        receipt.update(_validate(root, copy, files))
        _check(stream.fingerprint(source) == receipt["sha256"] and _companions(root) == files,
               "campaign changed during packing")
        with stream.atomic_output(staged / "receipt.json") as out:
            out.write(encoded(receipt))
        unchanged()
        stream.publish(staged, dest)
        return receipt


def _read_receipt(path):
    _check(_regular(path)[2] <= stream.CHUNK, "oversized archive receipt")
    raw = path.read_bytes()
    receipt = json.loads(raw)
    _check(isinstance(receipt, dict) and encoded(receipt) == raw, "invalid archive receipt")
    _name(receipt.get("codec"))
    for key in ("bytes", "compressed_bytes"):
        _check(type(receipt.get(key)) is int and receipt[key] > 0, "invalid archive byte count")
    for key in ("sha256", "compressed_sha256"):
        _check(isinstance(receipt.get(key), str) and len(receipt[key]) == 64, "invalid archive digest")
    return receipt


def _recover(root, dest, *, publish):
    root, dest = _directory(root), _directory(dest)
    with _offline(root, restore=publish) as (source, unchanged), tempfile.TemporaryDirectory(dir=root) as work:
        path = dest / "receipt.json"
        receipt = _read_receipt(path)
        packed = dest / _name(receipt["codec"])
        before = _regular(packed)
        files = _companions(root)
        if source is not None:
            _check(stream.fingerprint(source) == receipt["sha256"], "archive differs from original")
        copy = Path(work) / runtime.DATABASE
        stream.restore(packed, copy, receipt)
        binding = _validate(root, copy, files)
        keys = ("codec", "bytes", "sha256", "compressed_bytes", "compressed_sha256")
        expected = dict(binding, **{k: receipt[k] for k in keys})
        _check(encoded(receipt) == encoded(expected), "archive does not match this campaign")
        _check(before == _regular(packed) and _read_receipt(path) == receipt and _companions(root) == files,
               "changed archive or campaign")
        unchanged()
        if publish:
            stream.publish(copy, root / runtime.DATABASE)
        return receipt


def verify(root, dest):
    return _recover(root, dest, publish=False)


def restore(root, dest):
    return _recover(root, dest, publish=True)
