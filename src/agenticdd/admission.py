"""Operator-only installation, qualification and approval of mathematical problem wheels."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zipimport
from threading import RLock
from importlib import metadata
from pathlib import Path

from agenticdd import problems, public_contract
from agenticdd.contract import digest, encoded, validate
from agenticdd.stages import verified

NAMESPACE = "agenticdd-problem-v1"
CHECKERS = "agenticdd.discovery_checkers"
# Trust anchor shipped with the host for one bundled example package (not part of this release).
# Receipt files and adjacent approval.json files are controlled by the caller.
_BUNDLED_CURVE_APPROVAL = {
    "schema": NAMESPACE,
    "contract_sha256": "30b0fe0a3940cb9c65224e69c99ad380548b1acce8bd4141a6142c2a1b604dc9",
    "wheel_sha256": "a807cda6eb2f10ccc0803a6f68d40e800d1b73ebb18b04f6d831c5801e0ca260",
    "host_adapter_sha256": "335c7d91f4697671ee16e827e0cd64e745d61ada2d46850caff9477edf7c5658",
}
_LOADED_WHEELS = {}
_ENTRY_LOCK = RLock()


class _WheelFinder:
    """Expose just this entry's package to Python's standard, locked import machinery."""
    def __init__(self, wheel, module):
        self.importer = zipimport.zipimporter(str(wheel))
        self.top = module.split(".", 1)[0]

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.top:
            from importlib.util import spec_from_loader
            return spec_from_loader(fullname, self.importer)
        return None


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def approval_payload(wheel, contract):
    """The mathematician signs these canonical JSON bytes, without a trailing newline."""
    return {"schema": NAMESPACE, "contract_sha256": digest(contract), "wheel_sha256": hash_file(wheel),
            "host_adapter_sha256": hash_file(problems.__file__)}


def _verify_approval(payload, signature):
    trusted = os.environ.get("AGENTICDD_ALLOWED_SIGNERS")
    if not trusted or not Path(trusted).is_file():
        raise ValueError("the operator must configure AGENTICDD_ALLOWED_SIGNERS")
    with tempfile.NamedTemporaryFile() as packet:
        packet.write(signature.encode("ascii"))
        packet.flush()
        result = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", trusted, "-I", "mathematician",
                                 "-n", NAMESPACE, "-s", packet.name], input=encoded(payload), capture_output=True)
    if result.returncode:
        raise ValueError("mathematician approval did not verify for this contract and wheel")


def approval_status(record):
    """Signed receipts predate the optional mode field."""
    return record.get("mode", "signed") if record else "unsigned_development"


def _verify_admission(payload, record):
    mode = approval_status(record)
    if mode == "signed":
        if not isinstance(record.get("signature"), str) or not record["signature"]:
            raise ValueError("signed admission requires a detached signature")
        _verify_approval(payload, record["signature"])
    elif mode == "bundled":
        if "signature" in record:
            raise ValueError("a bundled receipt cannot contain a signature")
        if payload != _BUNDLED_CURVE_APPROVAL:
            raise ValueError("this contract, wheel and host adapter do not match the bundled approval")
    else:
        raise ValueError("unknown problem-wheel admission mode")


def _receipt_path(record):
    suffix = ".bundled.json" if approval_status(record) == "bundled" else ".json"
    return Path(record["wheel"]).parent / (record["approval"]["contract_sha256"] + suffix)


def _check_install(wheel, site):
    """Compare every runnable file and entry point against the authorized wheel, including added files."""
    with zipfile.ZipFile(wheel) as archive:
        members = {n for n in archive.namelist() if not n.endswith("/")}
        info_dirs = {n.split("/")[0] for n in members if n.endswith(".dist-info/WHEEL")}
        if len(info_dirs) != 1 or not wheel.name.endswith("-py3-none-any.whl"):
            raise ValueError("admission requires a universal pure Python wheel")
        info = info_dirs.pop()
        generated = {info + "/" + s for s in ("INSTALLER", "RECORD", "REQUESTED", "direct_url.json")}
        actual = set()
        for path in site.rglob("*"):
            if path.is_symlink():
                raise ValueError("installed wheel contains an unpinned symlink")
            if path.is_file():
                relative = path.relative_to(site).as_posix()
                if "__pycache__" in path.parts and path.suffix == ".pyc":
                    continue
                actual.add(relative)
        if actual - generated != members - generated:
            raise ValueError("installed files differ from the approved wheel")
        for name in members - generated:
            if (site / name).read_bytes() != archive.read(name):
                raise ValueError(f"installed file differs from its wheel pin: {name}")


def _entry(site, name, group):
    entries = [entry for dist in metadata.distributions(path=[str(site)]) for entry in dist.entry_points
               if entry.name == name and entry.group == group]
    if len(entries) != 1:
        raise ValueError(f"expected exactly one {group} entry for {name} in the approved wheel")
    entry = entries[0]
    module = entry.value.split(":")[0]
    # Load from the approved archive itself to avoid executing mutable bytecode caches.
    # Installed metadata and files are compared with the wheel before resolving this entry.
    archives = list(site.parent.glob("*.whl"))
    if len(archives) != 1:
        raise ValueError("the installation must contain exactly one wheel")
    wheel = archives[0].resolve()
    fingerprint = hash_file(wheel)
    with _ENTRY_LOCK:
        finder = _WheelFinder(wheel, module)
        if finder.find_spec(finder.top) is None:
            raise ValueError(f"wheel does not supply the entry point module {module}")
        sys.meta_path.insert(0, finder)
        try:
            target = entry.load()
        finally:
            sys.meta_path.remove(finder)
        loaded = sys.modules[module]
        origin = Path(loaded.__file__).resolve()
        if wheel not in origin.parents and _LOADED_WHEELS.get(loaded) != fingerprint:
            raise ValueError(f"active module {module} is shadowing the approved wheel")
        _LOADED_WHEELS[loaded] = fingerprint
        return target


def _replay_worker():
    spec, site, objects = json.load(sys.stdin)
    checker = _entry(Path(site), spec["name"], CHECKERS)
    print(json.dumps([checker(spec, obj) for obj in objects], allow_nan=False))


def independent_replay(spec, site, objects, timeout=60):
    """Run the registered second implementation in a separate interpreter."""
    # Use the same host checkout/interpreter as the caller, but a fresh import table for the checker.
    source = str(Path(__file__).resolve().parents[1])
    command = [sys.executable, "-c", "import sys; sys.path.insert(0,sys.argv[1]); "
               "from agenticdd.admission import _replay_worker; _replay_worker()", source]
    result = subprocess.run(command, input=encoded([spec, str(site), objects]), capture_output=True, timeout=timeout)
    if result.returncode:
        raise ValueError("independent checker process failed: " + result.stderr.decode(errors="replace")[-512:])
    return json.loads(result.stdout)


def replay_class_claim(contract, site, task, source, source_hash, baseline, prior, row, candidate):
    """Authenticate class membership against exact objects, including both source splits and the archive prefix."""
    objects = {}
    def expect(obj, valid, score, key):
        verdict = {"valid": True, "score": score, "key": key} if valid else {"valid": False}
        token = encoded(obj)
        if token in objects and encoded(objects[token][1]) != encoded(verdict):
            raise ValueError("Independent class replay found contradictory labels for the same object")
        objects[token] = (obj, verdict)

    raw_source, known = {}, set()
    for split, rows in source.items():
        raw_source[split] = []
        for r in rows:
            obj = r.get("repaired_input", r["object"])
            raw_source[split].append({"root": r["root"], "object": obj})
            expect(obj, True, r["score"], r["key"])
            known.add(r["key"])
    if digest(raw_source) != source_hash:
        raise ValueError("Independent class replay found a changed source panel")
    for r in baseline:
        expect(r.get("repaired_input", r["object"]), r["valid"], r["score"], r["key"])
    expect(candidate["object"], True, candidate["score"], candidate["key"])
    expect(candidate["repaired_input"], True, candidate["score"], candidate["key"])
    snapshot = set(known)
    from agenticdd.contract import score_value
    bar = score_value(contract["quality_bar"])
    for r, sampler_constraints in prior:
        obj = r["repaired_input"]
        expect(obj, r["valid"], r["verified_score"], r["key"])
        if task.repair(r["raw"], contract["repair"], r["repair_seed"]) != obj:
            raise ValueError("Earlier archive input differs from its fixed repair")
        if (r["valid"] and score_value(r["verified_score"]) >= bar
                and task.admissible(r["repaired"], contract["constraints"])
                and task.admissible(r["repaired"], sampler_constraints)):
            snapshot.add(r["key"])
    if contract.get("discovery_reward") == "qualifying_new_class":
        expect(row["parent"], True, row["parent_score"], row["parent_key"])
        if row["parent_key"] not in snapshot:
            raise ValueError("Independent class replay found an unknown archive parent")
    # Use bounded fresh processes. Common baseline objects are replayed once per claim.
    items = list(objects.values())
    for i in range(0, len(items), 64):
        group = items[i:i + 64]
        verdicts = independent_replay(contract["task"], site, [obj for obj, _ in group])
        if encoded(verdicts) != encoded([expected for _, expected in group]):
            raise ValueError("Independent checker disagrees with a witness, source or archive class")
    return known, snapshot


def _qualify(task, site, contract):
    validate(contract, task)
    methods = ("prior", "random_start", "encode", "decode", "repair", "admissible", "verify", "features", "constraints")
    if not all(callable(getattr(task, name, None)) for name in methods) or not task.symmetry_group:
        raise ValueError("missing adapter operations or mathematical symmetry declaration")
    examples = task.qualification_examples
    if set(examples) != {"valid", "invalid", "equivalent"}:
        raise ValueError("provide valid, invalid and equivalent qualification examples")
    objs = [examples[k] for k in ("valid", "invalid", "equivalent")]
    raw = task.prior(0)
    objs.extend([task.decode(task.encode(objs[0])), task.repair(raw, contract["repair"], 0)])
    rows = [verified(task, obj, contract["invalid_reward"]) for obj in objs]
    if [r["valid"] for r in rows] != [True, False, True, True, True]:
        raise ValueError("qualification verdicts or adapter round trip failed")
    if any((rows[j]["score"], rows[j]["key"]) != (rows[0]["score"], rows[0]["key"]) for j in (2, 3)):
        raise ValueError("qualification equivalence or encode/decode round trip failed")
    replayed = independent_replay(problems.task_specification(task), site, objs)
    expected = [{"valid": True, "score": r["score"], "key": r["key"]} if r["valid"] else {"valid": False} for r in rows]
    if encoded(replayed) != encoded(expected):
        raise ValueError("independent checker and adapter disagree")
    return {"equivalence": True, "independent_replay": True, "examples_sha256": digest(objs),
            "verdicts_sha256": digest(expected)}


def _task(site, contract):
    spec = contract["task"]
    task = _entry(site, spec["name"], problems.ENTRY_POINT_GROUP)(json.loads(encoded(spec)))
    if problems.task_specification(task) != spec:
        raise ValueError("installed task does not implement the approved specification")
    return task


def _install_wheel(wheel, registry, wheel_sha256):
    registry.mkdir(parents=True, exist_ok=True)
    target = registry / wheel_sha256
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=registry) as tmp:
            stage = Path(tmp) / "install"
            stage.mkdir()
            saved = stage / wheel.name
            shutil.copyfile(wheel, saved)
            if hash_file(saved) != wheel_sha256 or not saved.name.endswith("-py3-none-any.whl"):
                raise ValueError("wheel differs from the approved pure Python artifact")
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
                            "--no-input", "--disable-pip-version-check", "--target", str(stage / "site"), str(saved)],
                           capture_output=True, check=True)
            _check_install(saved, stage / "site")
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    site = target / "site"
    saved = target / wheel.name
    return saved, site, target


def admit(wheel, contract, signature_path, registry):
    wheel, registry = Path(wheel).resolve(), Path(registry).resolve()
    provenance = ({"signature": Path(signature_path).read_text(encoding="ascii")}
                  if signature_path is not None else {"mode": "bundled"})
    payload = approval_payload(wheel, contract)
    _verify_admission(payload, provenance)
    saved, site, target = _install_wheel(wheel, registry, payload["wheel_sha256"])
    if approval_payload(saved, contract) != payload:
        raise ValueError("retained wheel pin differs")
    _check_install(saved, site)
    task = _task(site, contract)
    qualified = _qualify(task, site, contract)
    receipt = {"approval": payload, **provenance, "wheel": str(saved), "installation": str(site),
               "qualification": qualified, "adapter_version": task.version}
    with tempfile.NamedTemporaryFile(dir=target, delete=False) as out:
        out.write(encoded(receipt))
    os.replace(out.name, _receipt_path(receipt))
    return receipt


def resolve(contract, record):
    """Recheck the installed task against the host bundle pin or the operator's trusted signers."""
    if not isinstance(record, dict):
        record = json.loads(Path(record).read_bytes())
    wheel, site = Path(record["wheel"]).resolve(), Path(record["installation"]).resolve()
    if wheel.parent != site.parent or site.name != "site" or list(site.parent.glob("*.whl")) != [wheel]:
        raise ValueError("inconsistent wheel and installation pins")
    payload = approval_payload(wheel, contract)
    if payload != record["approval"]:
        raise ValueError("contract, adapter host or installed wheel differs from the approved pin")
    _verify_admission(payload, record)
    _check_install(wheel, site)
    task = _task(site, contract)
    if task.version != record["adapter_version"]:
        raise ValueError("adapter version changed")
    if _qualify(task, site, contract) != record["qualification"]:
        raise ValueError("stored qualification differs from independent replay")
    task.admission = record
    return task


def main(argv):
    parser = argparse.ArgumentParser(prog="agenticdd discovery admit")
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--print-approval", action="store_true", help="emit the bytes to sign")
    parser.add_argument("--signature", type=Path, help="detached signature; omit for the host-pinned curve bundle")
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args(argv)
    contract = public_contract.translate(json.loads(args.contract.read_bytes()))
    if contract.get("discovery_protocol") in (4, 5, 6):
        from agenticdd.core.artifacts import admission_command
        return admission_command(args, contract)
    if args.print_approval:
        sys.stdout.buffer.write(encoded(approval_payload(args.wheel, contract)))
        return
    if args.registry is None:
        parser.error("supply the operator registry")
    receipt = admit(args.wheel, contract, args.signature, args.registry)
    print(json.dumps({"receipt": str(_receipt_path(receipt)), "approval_status": approval_status(receipt),
                      "qualification": receipt["qualification"]}, sort_keys=True))
