"""Version 4 wheel provenance and independent certificate replay."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from agenticdd import admission, problems
from agenticdd.contract import digest, encoded
from agenticdd.policy_tasks import _CategoricalSigns
from agenticdd.core import exact
from agenticdd.core.profile import approval, verify_signature


def qualified(checked, actual, *, fast):
    expected = [
        {k: row[k] for k in ("valid", "key", "score")} if row["valid"] else {"valid": False}
        for row in checked
    ]
    if not fast:
        return actual == expected and [r["valid"] for r in actual] == [True, False, True] and actual[0] == actual[2]
    return (
        isinstance(actual, list) and len(actual) == 3
        and checked[0]["valid"] is True and checked[1]["valid"] is False and checked[2]["valid"] is True
        and actual[1] == {"valid": False} and actual[1]["valid"] is False
        and expected[0] == expected[2] and actual[0] == actual[2]
        and all(exact.verdict(checked[i], actual[i])[0] == "confirmed" for i in (0, 2))
    )


def admission_command(args, c):
    payload = approval(args.wheel, c)
    if args.print_approval:
        sys.stdout.buffer.write(encoded(payload))
        return
    if not args.registry or not args.signature:
        raise ValueError(
            "protocol 4 admission requires a registry and mathematician signature"
        )
    signature = args.signature.read_text()
    verify_signature(payload, signature, version=c["discovery_protocol"])
    saved, site, directory = admission._install_wheel(
        args.wheel.resolve(), args.registry.resolve(), c["verifier"]["wheel_sha256"]
    )
    record = dict(
        signature=signature,
        approval=payload,
        wheel=str(saved),
        installation=str(site),
        protocol=c["discovery_protocol"],
        host_adapter_sha256=admission.hash_file(problems.__file__),
    )
    task = resolve(c, record)
    examples = task.qualification_examples
    objs = [examples[k] for k in ("valid", "invalid", "equivalent")]
    fast = exact.enabled(task, c["discovery_protocol"])
    actual = admission.independent_replay(c["design_type"], site, objs, timeout=None if fast else 60)
    checked = [task.verify(obj) for obj in objs]
    if not qualified(checked, actual, fast=fast):
        raise ValueError("independent qualification failed")
    output = directory / (digest(payload) + f".v{record['protocol']}.json")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as packet:
        packet.write(encoded(record))
    os.replace(packet.name, output)
    print(
        json.dumps(
            {
                "receipt": str(output),
                "approval_status": "signed",
                "qualification": actual,
            }
        )
    )


def resolve(c, record=None):
    spec = c["design_type"]
    if record:
        wheel, site = (
            Path(record["wheel"]).resolve(),
            Path(record["installation"]).resolve(),
        )
        if site != wheel.parent / "site" or list(wheel.parent.glob("*.whl")) != [wheel]:
            raise ValueError("inconsistent wheel and installation pins")
        if (
            record.get("protocol") != c["discovery_protocol"]
            or approval(wheel, c) != record["approval"]
        ):
            raise ValueError("mathematical brief or verifier changed")
        if record["host_adapter_sha256"] != admission.hash_file(problems.__file__):
            raise ValueError("host adapter provenance changed")
        verify_signature(
            record["approval"], record["signature"], version=c["discovery_protocol"]
        )
        admission._check_install(wheel, site)
        task = admission._task(site, {"task": spec})
    else:
        task = problems.get_task(spec)
    if task.verifier != c["verifier"]["name"]:
        raise ValueError("verifier identity mismatch")
    if task.name == "sign-determinant" and not getattr(task, "categorical_sizes", None):
        task = _CategoricalSigns(task)
    from agenticdd.core.source_codecs import bind_geometry, with_codecs

    return with_codecs(bind_geometry(task, spec))


def repair_settings(task):
    if task.name == "ff-curves":
        return {"validity_steps": 4, "ascent_steps": 0}
    if task.name == "unit-cube-packing":
        return {"steps": 0, "step_size": 0.1}
    if task.name == "sign-determinant":
        return {"steps": 0}
    return {}


def qualification_checker(resources, contract, record, task):
    if record and contract["discovery_protocol"] == 5:
        from agenticdd.sampling.checker import Checker

        return Checker(resources, contract["design_type"], record["installation"])
    return lambda obj: independent(contract, record, task, obj)


def independent(c, record, task, obj, *, timeout=None):
    if timeout is not None and timeout <= 0:
        raise subprocess.TimeoutExpired("independent replay", timeout)
    if record:
        return admission.independent_replay(
            c["design_type"], record["installation"], [obj],
            timeout=timeout if exact.enabled(task, c.get("discovery_protocol")) else 60,
        )[0]
    if timeout is not None:
        # Keep the checker in the supervised process group. run kills and
        # reaps this child on timeout, including during interpreter startup.
        command = [sys.executable, "-c",
                   "import sys, json; sys.path.insert(0,sys.argv[1]); "
                   "from agenticdd.core.artifacts import independent,resolve; "
                   "c,obj=json.load(sys.stdin); print(json.dumps(independent(c,None,resolve(c),obj)))",
                   str(Path(__file__).resolve().parents[2])]
        done = subprocess.run(command, input=encoded([c, obj]), capture_output=True,
                              timeout=timeout, check=True)
        return json.loads(done.stdout)
    from importlib.metadata import entry_points

    entries = entry_points().select(group=admission.CHECKERS, name=task.name)
    if len(entries) == 1:
        return next(iter(entries)).load()(c["design_type"], obj)
    if task.name == "sign-determinant":
        # Separate exact rational Gaussian elimination for the development-only built-in.
        from fractions import Fraction

        if not task.admissible(obj, c["constraints"]):
            return {"valid": False}
        a = [list(map(Fraction, r)) for r in obj["matrix"]]
        determinant = 1
        for j in range(len(a)):
            pivot = next((i for i in range(j, len(a)) if a[i][j]), None)
            if pivot is None:
                determinant = 0
                break
            if pivot != j:
                a[j], a[pivot] = a[pivot], a[j]
                determinant = -determinant
            den = a[j][j]
            determinant *= den
            for i in range(j + 1, len(a)):
                fac = a[i][j] / den
                for k in range(j + 1, len(a)):
                    a[i][k] -= fac * a[j][k]
        return dict(
            valid=True, score=int(abs(determinant)), key=task.verify(obj)["key"]
        )
    raise ValueError(
        "a registered independent checker is required to certify this result"
    )
