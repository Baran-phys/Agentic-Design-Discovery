"""Operator admission against independently built wheels and a disposable trust root."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agenticdd.contract import encoded

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable










@pytest.fixture(scope="module")
def wheels(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("problem-wheels")
    builders = [sys.executable, shutil.which("python3")]
    builder = next((exe for exe in builders if exe and subprocess.run(
        [exe, "-c", "import setuptools, wheel"], capture_output=True
    ).returncode == 0), None)
    if not builder:
        pytest.fail("building admission test wheels requires setuptools and wheel")
    for package in ("sign-determinant", "h-vector"):
        source = tmp / package
        shutil.copytree(ROOT / "examples" / "discovery" / "packages" / package, source)
        subprocess.run([builder, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                        "--no-index", "--wheel-dir", str(tmp), str(source)], check=True,
                       env=dict(os.environ, SOURCE_DATE_EPOCH="1700000000"))
    return list(tmp.glob("*.whl"))


def signing_key(tmp):
    key = tmp / "fixture_key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    allowed = tmp / "allowed_signers"
    allowed.write_text("mathematician " + key.with_suffix(".pub").read_text())
    return key, allowed


@pytest.mark.parametrize("name", ["sign-determinant", "h-vector"])
def test_wheel_admission_approval_fixture_and_drift(tmp_path, monkeypatch, wheels, name):
    from agenticdd import admission

    wheel = next(w for w in wheels if name.replace("-", "_") in w.name)
    contract = json.loads((ROOT / "examples/discovery/packages" / name / "contract.json").read_text())
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    manifest = admission.approval_payload(wheel, contract)
    signature = tmp_path / "manifest"
    signature.write_bytes(encoded(manifest))
    subprocess.run(["ssh-keygen", "-Y", "sign", "-q", "-f", str(key), "-n", admission.NAMESPACE, str(signature)], check=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    command = [PYTHON, "-m", "agenticdd", "discovery", "admit", "--wheel", str(wheel),
               "--contract", str(ROOT / "examples/discovery/packages" / name / "contract.json")]
    payload = subprocess.run(command + ["--print-approval"], env=env, capture_output=True, check=True).stdout
    assert payload == encoded(manifest)
    installed = subprocess.run(command + ["--signature", str(signature.with_suffix(".sig")), "--registry",
                                          str(tmp_path / "registry")], env=env, capture_output=True, check=True)
    receipt_file = Path(json.loads(installed.stdout)["receipt"])
    receipt = json.loads(receipt_file.read_bytes())
    task = admission.resolve(contract, receipt_file)
    assert task.name == name
    assert receipt["qualification"]["equivalence"] and receipt["qualification"]["independent_replay"]
    assert task.verify(task.decode(task.encode(task.qualification_examples["valid"])))["valid"]
    with pytest.raises(ValueError, match="contract|approval"):
        admission.resolve(dict(contract, budget=contract["budget"] + 1), receipt)
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    _, untrusted = signing_key(wrong)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(untrusted))
    with pytest.raises(ValueError, match="approval"):
        admission.resolve(contract, receipt)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    installed = Path(receipt["installation"])
    source = next(installed.rglob("*.py"))
    source.write_text(source.read_text() + "\n# drift\n")
    with pytest.raises(ValueError, match="wheel|pin|installed"):
        admission.resolve(contract, receipt)

def test_cannot_invent_qualification_receipt(tmp_path, monkeypatch, wheels):
    from agenticdd import admission

    wheel = next(w for w in wheels if "h_vector" in w.name)
    contract = json.loads((ROOT / "examples/discovery/packages/h-vector/contract.json").read_text())
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    packet = tmp_path / "approval"
    packet.write_bytes(encoded(admission.approval_payload(wheel, contract)))
    subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", admission.NAMESPACE, str(packet)], check=True)
    receipt = admission.admit(wheel, contract, packet.with_suffix(".sig"), tmp_path / "registry")
    forged = dict(receipt, qualification={"independent_replay": True})
    with pytest.raises(ValueError, match="qualification"):
        admission.resolve(contract, forged)


def test_private_install_does_not_register_marvin_selectable_code(tmp_path, monkeypatch, wheels):
    from agenticdd import admission, problems
    wheel = next(w for w in wheels if "h_vector" in w.name)
    contract = json.loads((ROOT / "examples/discovery/packages/h-vector/contract.json").read_text())
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    packet = tmp_path / "approval"
    packet.write_bytes(encoded(admission.approval_payload(wheel, contract)))
    subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", admission.NAMESPACE, str(packet)], check=True)
    receipt = admission.admit(wheel, contract, packet.with_suffix(".sig"), tmp_path / "registry")
    before = admission.resolve(contract, receipt)
    assert before.name == "h-vector"
    with pytest.raises(ValueError, match="unknown mathematical task"):
        problems.get_task(contract["task"])


def test_full_group_independent_keys_across_determinant_equivalences():
    from importlib import util
    from random import Random
    from agenticdd.problems import SignDeterminant
    spec = util.spec_from_file_location("independent_sign_reference",
        ROOT / "examples/discovery/packages/sign-determinant/cf_sign_determinant.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = Random(23)
    for n in (2, 3, 5, 6):
        rows = [[rng.choice([-1, 1]) for _ in range(n)] for _ in range(n)]
        for eq in ("labelled", "signed-rows", "signed-rows-columns", "signed-rows-columns-transpose"):
            instance = {"name":"sign-determinant","order":n,"equivalence":eq}
            adapter = SignDeterminant(instance)
            for matrix in (rows, [[r[(j+1) % n] for j in range(n)] for r in reversed(rows)]):
                obj = {"matrix":matrix}
                expected = adapter.verify(obj)
                assert module.replay(instance, obj) == {k:expected[k] for k in ("valid", "score", "key")}


def test_internally_consistent_but_wrong_adapter_keys_fail_qualification(tmp_path, monkeypatch, wheels):
    from agenticdd import admission
    wheel = next(w for w in wheels if "h_vector" in w.name)
    contract = json.loads((ROOT / "examples/discovery/packages/h-vector/contract.json").read_text())
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    packet = tmp_path / "approval"
    packet.write_bytes(encoded(admission.approval_payload(wheel, contract)))
    subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", admission.NAMESPACE, str(packet)], check=True)
    receipt = admission.admit(wheel, contract, packet.with_suffix(".sig"), tmp_path / "registry")
    task = admission.resolve(contract, receipt)
    verify = task.verify

    def wrong(obj):
        row = verify(obj)
        if row["valid"]:
            row["key"] = "one class for every valid object"
        return row

    monkeypatch.setattr(task, "verify", wrong)
    with pytest.raises(ValueError, match="independent checker"):
        admission._qualify(task, Path(receipt["installation"]), contract)


def test_signed_campaign_certification_recomputes_source_keys(tmp_path, monkeypatch):
    from test_discovery_cycle import start, step, FIT, CAPTURE, SEARCH
    from agenticdd import admission, cycle
    from contextlib import closing

    advance, task, _ = start(tmp_path)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH)):
        step(tmp_path, advance, action, settings)
    # This fixture isolates the independent checker boundary. Real wheel/signature integration is tested above.
    monkeypatch.setattr(admission, "resolve", lambda contract, receipt: task)
    monkeypatch.setattr(admission, "independent_replay", lambda spec, site, objs: [
        {"valid":True,"score":abs(x),"key":str(abs(x))} for x in objs])
    with closing(cycle._db(tmp_path)) as db:
        state = cycle._load(db)
        state["admission"] = {"installation":"fixture"}
        cycle._save(db, state)
    assert cycle.replay_certificate(tmp_path, 0)["verified"]
    for split in ("train", "reference"):
        with closing(cycle._db(tmp_path)) as db:
            state = cycle._load(db)
            witness = state["data"][split][0]
            key = witness["key"]
            witness["key"] = "false"
            cycle._save(db, state)
        with pytest.raises(ValueError, match="independent|Independent"):
            cycle.replay_certificate(tmp_path, 0)
        with closing(cycle._db(tmp_path)) as db:
            state = cycle._load(db)
            state["data"][split][0]["key"] = key
            cycle._save(db, state)


def test_signed_novelty_rebuilds_archive_before_affected_iteration(tmp_path, monkeypatch):
    from test_discovery_cycle import start, step, FIT, CAPTURE, SEARCH
    from agenticdd import admission, cycle
    from contextlib import closing

    advance, task, _ = start(tmp_path, discovery_reward="qualifying_new_class", baseline_trials=400)
    for action, settings in (("baseline", {}), ("fit", FIT), ("capture", CAPTURE), ("search", SEARCH)):
        step(tmp_path, advance, action, settings)
    monkeypatch.setattr(admission, "resolve", lambda contract, receipt: task)
    monkeypatch.setattr(admission, "independent_replay", lambda spec, site, objs: [
        {"valid": True, "score": abs(x), "key": str(abs(x))} for x in objs])
    with closing(cycle._db(tmp_path)) as db:
        state = cycle._load(db)
        state["admission"] = {"installation": "fixture"}
        i = next(i for i, cert in enumerate(state["certificates"]) if cert["iteration"] == 1)
        arm = state["certificates"][i]["arm"]
        cycle._save(db, state)
    assert cycle.replay_certificate(tmp_path, i)["verified"]
    with closing(cycle._db(tmp_path)) as db:
        for index, body in db.execute("SELECT id,body FROM actions WHERE arm=? ORDER BY id", (arm,)):
            row = json.loads(body)
            if row["iteration"] == 0 and row["archive_admitted"]:
                row["archive_admitted"] = False
                db.execute("UPDATE actions SET body=? WHERE id=?", (encoded(row), index))
                db.commit()
                break
        else:
            pytest.fail("fixture must admit a class in its first iteration")
    with pytest.raises(ValueError, match="Independent witness replay disagrees with archive membership"):
        cycle.replay_certificate(tmp_path, i)
