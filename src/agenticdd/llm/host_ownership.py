"""One host-session writer on a shared POSIX filesystem, including during inference."""

import contextlib
import fcntl
import json
import os
import socket
import sys
import uuid
from pathlib import Path


def _linux_process(pid):
    """Return the boot, PID namespace, process start tick and state when available."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/pid")
        # comm may contain a closing parenthesis. Fields 3 and 22 follow it.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return boot, namespace, fields[19], fields[0]
    except (OSError, UnicodeError, IndexError):
        return None, None, None, None


def _liveness(owner, current):
    if owner["host"] != current["host"]:
        return "remote_unverified"
    if sys.platform.startswith("linux") and owner["boot"] is None:
        return "local_unverified"
    if owner["boot"] is not None:
        if current["boot"] is None:
            return "local_unverified"
        if owner["boot"] != current["boot"]:
            return "inactive"
        if owner["namespace"] != current["namespace"]:
            return "local_unverified"
    try:
        os.kill(owner["pid"], 0)
    except ProcessLookupError:
        return "inactive"
    except PermissionError:
        return "local_unverified"
    _, _, start, state = _linux_process(owner["pid"])
    if state == "Z" or (
        owner["start"] is not None and start is not None and start != owner["start"]
    ):
        return "inactive"
    return "local_pid_present"


def _sync_directory(root):
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _owner(raw):
    try:
        owner = json.loads(raw)
        if not isinstance(owner["host"], str) or not owner["host"]:
            raise ValueError
        if type(owner["pid"]) is not int or not 0 < owner["pid"] <= 2**31 - 1:
            raise ValueError
        if (
            not isinstance(owner["token"], str)
            or uuid.UUID(owner["token"]).hex != owner["token"]
        ):
            raise ValueError
        if any(
            owner[key] is not None and not isinstance(owner[key], str)
            for key in ("boot", "namespace", "start")
        ):
            raise ValueError
        return owner
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            "unreadable writer claim owns this host session; preserve it for inspection"
        ) from exc


def _local_process():
    pid = os.getpid()
    boot, namespace, start, _ = _linux_process(pid)
    return dict(
        host=socket.gethostname(), pid=pid, boot=boot, namespace=namespace, start=start
    )


def pending_writer(path, token):
    """Describe a matching claim without probing a PID on another host."""
    if not token:
        return None
    try:
        owner = _owner(os.readlink(Path(path) / ".writer-owner"))
    except FileNotFoundError:
        return None
    if token != owner["token"]:
        return None
    return dict(
        host=owner["host"],
        pid=owner["pid"],
        liveness=_liveness(owner, _local_process()),
    )


@contextlib.contextmanager
def session_writer(path):
    """Publish the complete claim atomically. Only its node may reclaim a dead owner."""
    root = Path(path)
    claim = root / ".writer-owner"
    current = dict(_local_process(), token=uuid.uuid4().hex)
    raw = json.dumps(current, separators=(",", ":"))
    # The existing flock serializes same-node stale-owner removal and preserves old
    # local lock users. Exclusive creation of the symlink arbitrates across nodes.
    with (root / ".provider.lock").open("r+") as local:
        try:
            fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another writer owns this host session") from None
        while True:
            try:
                os.symlink(raw, claim)
                break
            except FileExistsError:
                try:
                    previous = os.readlink(claim)
                except FileNotFoundError:
                    continue  # The previous owner released before the read.
                owner = _owner(previous)
                if _liveness(owner, current) != "inactive":
                    raise RuntimeError(
                        f"writer {owner['host']} pid {owner['pid']} owns this host session; "
                        "recover on its owner node after the process ends"
                    ) from None
                claim.unlink()
        try:
            _sync_directory(root)
            yield current["token"]
        finally:
            if os.readlink(claim) != raw:
                raise RuntimeError(
                    "host writer ownership changed during a live operation"
                )
            claim.unlink()
            _sync_directory(root)
