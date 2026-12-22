"""Immutable host policy and the mathematical inputs Marvin cannot revise."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from agenticdd.contract import encoded, score_value
from agenticdd import admission
from agenticdd.core.floor_reporting import PROFILE, floor_report as floor_report

FIELDS = {"design_type", "verifier", "score", "constraints", "target", "budget"}
WAIVER_NAMESPACE = "agenticdd-operator-waiver-v4"


def floor_profile(version=4):
    if version == 6:
        from agenticdd.marvin.numeric import project

        return project(
            json.loads((PROFILE.parent.parent / "marvin" / "floors.json").read_bytes())
        )
    policy = json.loads(PROFILE.read_bytes())
    if version == 5:
        overrides = json.loads(
            (PROFILE.parent.parent / "sampling" / "floors.json").read_bytes()
        )
        policy.update(overrides)
    elif version != 4:
        raise ValueError("unsupported physical-budget protocol")
    del policy["reporting"]
    return policy


def mathematical_payload(contract):
    fields = FIELDS | ({"capture", "capture_margin"} if "capture" in contract else set())
    fields |= {"parent_selection", "ledger_storage"} & contract.keys()
    return {name: contract[name] for name in sorted(fields)}


def validate_contract(c):
    optional = {"capture", "capture_margin"} & c.keys()
    if optional:
        if c.get("discovery_protocol") != 6:
            raise ValueError("capture and capture_margin require protocol 6")
        if c.get("capture") not in ("evidence", "gate"):
            raise ValueError("capture must be evidence or gate when capture settings are present")
        margin = c.get("capture_margin")
        if type(margin) not in (int, float) or not 0 <= margin < 1:
            raise ValueError("capture_margin must be a number in [0,1) when capture is set")
    if "ledger_storage" in c:
        from agenticdd.core.occurrence_codec import STORAGE

        if c.get("discovery_protocol") != 6:
            raise ValueError("ledger_storage requires protocol 6")
        if c["ledger_storage"] != STORAGE:
            raise ValueError(f'ledger_storage must be "{STORAGE}"')
        optional.add("ledger_storage")
    if "parent_selection" in c:
        from agenticdd.sampling.parent_selection import validate

        if c.get("discovery_protocol") != 6:
            raise ValueError("parent_selection requires protocol 6")
        validate(c["parent_selection"])
        optional |= {"parent_selection"}
    if (
        set(c) != FIELDS | {"discovery_protocol"} | optional
        or type(c["discovery_protocol"]) is not int
        or c["discovery_protocol"] not in (4, 5, 6)
    ):
        raise ValueError(
            "protocol 4 requires exactly the mathematical brief and physical budget"
        )
    if not all(
        isinstance(c[k], dict)
        for k in ("design_type", "verifier", "score", "constraints", "budget")
    ):
        raise ValueError("invalid mathematical brief")
    if not c["design_type"].get("name") or not c["verifier"].get("name"):
        raise ValueError("design type and verifier identity are required")
    s = c["score"]
    if s.get("direction") != "maximize":
        raise ValueError("the discovery score must be oriented so larger is better")
    target, invalid = score_value(c["target"]), score_value(s["invalid"])
    if invalid > target:
        raise ValueError("invalid reward exceeds the target")
    if s.get("bounds") is not None:
        if len(s["bounds"]) != 2:
            raise ValueError("expected lower and upper score bounds")
        lo, hi = map(score_value, s["bounds"])
        if not lo < hi or not lo <= invalid <= target <= hi:
            raise ValueError("score bounds, invalid reward and target disagree")
    b = c["budget"]
    timeout = "mathematician_timeout_seconds"
    if c["discovery_protocol"] == 6 and timeout in b:
        if (
            type(b[timeout]) not in (int, float)
            or not math.isfinite(b[timeout])
            or b[timeout] < 0
        ):
            raise ValueError(f"{timeout} must be finite and nonnegative")
    optional = {timeout} if c["discovery_protocol"] == 6 else set()
    if set(b) - optional != {"wall_seconds", "cpu_count", "gpu_count"}:
        raise ValueError("budget requires wall_seconds, cpu_count and gpu_count")
    if (
        type(b["wall_seconds"]) not in (int, float)
        or not math.isfinite(b["wall_seconds"])
        or b["wall_seconds"] <= 0
    ):
        raise ValueError("wall_seconds must be finite and positive")
    if (
        type(b["cpu_count"]) is not int
        or b["cpu_count"] < 1
        or type(b["gpu_count"]) is not int
        or b["gpu_count"] < 0
    ):
        raise ValueError("invalid CPU/GPU allocation")
    return c


def verify_signature(payload, signature, *, operator=False, version=4):
    key = (
        "AGENTICDD_OPERATOR_ALLOWED_SIGNERS"
        if operator
        else "AGENTICDD_ALLOWED_SIGNERS"
    )
    signers = os.environ.get(key)
    if not signers or not Path(signers).is_file():
        raise ValueError(f"configure {key} for signed admission")
    with tempfile.NamedTemporaryFile() as packet:
        packet.write(signature.encode("ascii"))
        packet.flush()
        result = subprocess.run(
            [
                "ssh-keygen",
                "-Y",
                "verify",
                "-f",
                signers,
                "-I",
                "operator" if operator else "mathematician",
                "-n",
                f"agenticdd-operator-waiver-v{version}"
                if operator
                else f"agenticdd-problem-v{version}",
                "-s",
                packet.name,
            ],
            input=encoded(payload),
            capture_output=True,
        )
    if result.returncode:
        raise ValueError("detached signature did not verify")


def approval(wheel, contract):
    validate_contract(contract)
    if contract["verifier"].get("wheel_sha256") != admission.hash_file(wheel):
        raise ValueError(
            "verifier.wheel_sha256 must identify the exact verification artifact"
        )
    return mathematical_payload(contract)
