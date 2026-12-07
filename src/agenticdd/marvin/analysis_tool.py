"""Export public observations and account for Marvin's isolated numerical calculations."""

from array import array
import ctypes
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np

from agenticdd.contract import encoded, score_value
from agenticdd.core import runtime
from agenticdd.marvin import prompt
from agenticdd.marvin.tools import _text, category, public_rows, record


def export_buffer(directory, db, state, deadline=float("inf")):
    """Write all public representatives without materializing the full buffer in RAM."""
    from contextlib import ExitStack
    from zipfile import ZipFile

    task = runtime._task(state)
    count = 0
    lengths = dict(origin=1, class_key=1, run_id=1, rewards_exact=1)

    def remaining():
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "public buffer export exceeded the other-bucket reservation"
            )

    for _, row in public_rows(db, state):
        remaining()
        origin = row["origin"]
        values = dict(
            class_key=row["key"],
            run_id=str(origin.get("root", "")) if isinstance(origin, dict) else "",
            origin=category(row["stage"], origin),
            rewards_exact=str(row["score"]),
        )
        for key, value in values.items():
            lengths[key] = max(lengths[key], len(value))
        count += 1
    with (
        tempfile.TemporaryDirectory(dir=directory.parent) as spool,
        ExitStack() as stack,
    ):
        streams = {}

        def append(key, value):
            array = np.asarray(
                value, dtype=(f"U{lengths[key]}" if key in lengths else np.float64)
            )
            if key not in streams:
                out = stack.enter_context((Path(spool) / (key + ".npy")).open("wb"))
                np.lib.format.write_array_header_1_0(
                    out,
                    dict(
                        descr=array.dtype.str,
                        fortran_order=False,
                        shape=(count, *array.shape),
                    ),
                )
                streams[key] = (out, array.shape)
            out, shape = streams[key]
            if shape != array.shape:
                raise ValueError(
                    f"{key} must have a fixed shape within the active codec"
                )
            out.write(array.tobytes())

        with (directory / "buffer.json").open("wb") as out:
            out.write(b"[")
            for i, (_, row) in enumerate(public_rows(db, state)):
                remaining()
                origin = row["origin"]
                run = origin.get("root") if isinstance(origin, dict) else None
                entry = dict(
                    object=row["object"],
                    encoded=task.encode(row["object"]),
                    reward=row["score"],
                    features=task.features(row["object"]),
                    origin=category(row["stage"], origin),
                    class_key=row["key"],
                    run_id=run,
                )
                if i:
                    out.write(b",")
                out.write(encoded(entry))
                for key in ("encoded", "features", "class_key", "origin"):
                    append(key, entry[key])
                append("run_id", "" if run is None else str(run))
                append("rewards", float(score_value(row["score"])))
                append("rewards_exact", str(row["score"]))
            out.write(b"]")
        if not streams:
            np.savez(
                directory / "buffer.npz",
                **{
                    k: np.empty(0, dtype=str if k in lengths else float)
                    for k in ("encoded", "features", "rewards", *lengths)
                },
            )
            return
        stack.close()
        with ZipFile(directory / "buffer.npz", "w", allowZip64=True) as archive:
            for path in sorted(Path(spool).iterdir()):
                remaining()
                archive.write(path, path.name)


def mac_resident(pid):
    # proc_taskinfo begins with virtual size and resident size, in bytes.
    info = ctypes.create_string_buffer(256)
    n = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo(pid, 4, 0, info, len(info))
    return int.from_bytes(info.raw[8:16], sys.byteorder) if n >= 16 else None


def check_mounts(mountinfo):
    """Validate the mounts visible to the submitted program against a closed list."""
    required = {"/", "/input", "/tmp"}
    seen = set()
    for line in mountinfo.splitlines():
        before, after = line.split(" - ", 1)
        _, _, _, _, target, options, *_ = before.split()
        filesystem = after.split()[0]
        readonly = "ro" in options.split(",")
        if target in seen:
            raise RuntimeError(f"unexpected stacked analysis mount at {target}")
        seen.add(target)
        if target == "/":
            allowed = readonly and filesystem in {
                "squashfs",
                "erofs",
                "fuse.squashfuse",
                "fuse.squashfuse_ll",
            }
        elif target == "/input":
            allowed = readonly
        elif target == "/tmp":
            allowed = not readonly
        else:
            allowed = False
        if not allowed:
            raise RuntimeError(
                f"unexpected analysis mount: {target} ({filesystem}, {options})"
            )
    if not required <= seen:
        raise RuntimeError("missing required analysis mounts")


def check_handles(fds, inputs, scratch, stdout, stderr):
    if len(fds) != 4:
        raise RuntimeError("expected four analysis boundary descriptors")
    for fd, path in zip(fds[:2], (inputs, scratch)):
        actual = os.fstat(fd)
        if not stat.S_ISDIR(actual.st_mode) or not os.path.samestat(
            actual, path.stat()
        ):
            raise RuntimeError("the analysis mount is bound to an unexpected directory")
    for fd, stream in zip(fds[2:], (stdout, stderr)):
        actual = os.fstat(fd)
        if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(
            actual, os.fstat(stream.fileno())
        ):
            raise RuntimeError("analysis requires regular, private output files")


def authorize_container(control, inputs, scratch, stdout, stderr, request):
    """Check kernel credentials, namespace mounts, and their actual backing directories."""
    size = struct.calcsize("3i")
    space = socket.CMSG_SPACE(size) + socket.CMSG_SPACE(array("i").itemsize * 4)
    ready, messages, flags, _ = control.recvmsg(5, space)
    fds = array("i")
    try:
        credentials = []
        for level, kind, data in messages:
            if level != socket.SOL_SOCKET:
                continue
            if kind == socket.SCM_RIGHTS:
                fds.frombytes(data)
            elif kind == socket.SCM_CREDENTIALS:
                credentials.append(struct.unpack("3i", data))
        if flags & socket.MSG_CTRUNC or ready != b"ready":
            raise RuntimeError("analysis container exited before the isolation check")
        if len(credentials) != 1 or credentials[0][1] != os.geteuid():
            raise RuntimeError("could not authenticate analysis process")
        process = Path("/proc") / str(credentials[0][0])
        namespaces = ["mnt", "pid", "ipc"]
        if request["private_network"]:
            namespaces.append("net")
        for name in namespaces:
            if (process / "ns" / name).samefile(Path("/proc/self/ns") / name):
                raise RuntimeError(f"analysis process shares the host {name} namespace")
        check_mounts((process / "mountinfo").read_text())
        check_handles(fds, inputs, scratch, stdout, stderr)
    finally:
        for fd in fds:
            os.close(fd)
    control.sendall(encoded(request))
    control.shutdown(socket.SHUT_WR)


def get_output(stdout, stderr, *, success):
    stdout.seek(0)
    if success:
        return stdout.read(32769)
    # Keep the Python exception even when the launcher wrote many diagnostics.
    end = stderr.seek(0, os.SEEK_END)
    stderr.seek(max(0, end - 8192))
    return stdout.read(24576) + stderr.read(8192)


def execute(work, code, deadline, *, fit_context=True):
    scratch = work / "scratch"
    inputs = work / "input"
    scratch.mkdir()
    packages = work / "packages"
    packages.mkdir()
    for name in ("numpy", "scipy"):
        directory = Path(importlib.util.find_spec(name).origin).resolve().parent
        (packages / name).symlink_to(directory)
        for lib in (
            directory.parent / (name + ".libs"),
            directory.parent / (name + ".dylibs"),
        ):
            if lib.is_dir():
                (packages / lib.name).symlink_to(lib)
    bootstrap = Path(__file__).with_name("analysis_worker.py")
    env = dict(
        PATH="/usr/bin:/bin",
        HOME=str(scratch),
        TMPDIR=str(scratch),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        LC_ALL="C",
    )
    image = os.environ.get("AGENTICDD_ANALYSIS_IMAGE")
    container = shutil.which("apptainer")
    request = dict(code=code, packages=str(packages), export=str(inputs))
    if container:
        if not image or not Path(image).is_file():
            raise ValueError(
                "Apptainer requires a configured math-only AGENTICDD_ANALYSIS_IMAGE"
            )
        backend = "Apptainer"
        network = os.environ.get("AGENTICDD_ANALYSIS_NETWORK", "namespace")
        if network not in ("namespace", "seccomp"):
            raise ValueError("unknown Apptainer network-isolation setting")
        config = os.environ.get("AGENTICDD_ANALYSIS_APPTAINER_CONFIG")
        if config is not None and not Path(config).is_file():
            raise ValueError("configured Apptainer policy file does not exist")
        command = [
            container,
            *(["--config", str(Path(config).resolve())] if config else []),
            "exec",
            "--containall",
            "--cleanenv",
            "--no-home",
            "--no-init",
            "--no-mount",
            "hostfs,bind-paths,cwd,home,proc,sys,dev,devpts,tmp",
            *(["--net", "--network", "none"] if network == "namespace" else []),
            "--no-privs",
            "--bind",
            f"{inputs}:/input:ro",
            "--bind",
            f"{scratch}:/tmp:rw",
            "--env",
            "OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,TMPDIR=/tmp",
            "--pwd",
            "/tmp",
            str(Path(image).resolve()),
            "python",
            "-I",
            "-c",
            bootstrap.read_text(),
            "--container",
        ]
        request.update(
            container=True,
            private_network=network == "namespace",
            packages="/input",
            export="/input",
        )
    else:
        backend = "isolated Python / " + (
            "Seatbelt" if sys.platform == "darwin" else "Landlock and seccomp"
        )
        for path in inputs.iterdir():
            (scratch / path.name).symlink_to(path)
        command = [sys.executable, "-I", "-S", str(bootstrap)]
    from contextlib import ExitStack

    with (
        tempfile.TemporaryFile() as stdout,
        tempfile.TemporaryFile() as stderr,
        tempfile.TemporaryFile() as program,
        ExitStack() as stack,
    ):
        program.write(encoded(request))
        program.seek(0)
        if container:
            control, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            stack.enter_context(control)
            stack.enter_context(child)
            control.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        proc = subprocess.Popen(
            command,
            cwd=scratch,
            env=env,
            stdin=child if container else program,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            close_fds=True,
        )
        reason = None
        measured_rss = False
        try:
            if container:
                child.close()
                control.settimeout(max(0.01, deadline - time.monotonic()))
                try:
                    authorize_container(
                        control, inputs, scratch, stdout, stderr, request
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    reason = str(exc)
            while not reason and proc.poll() is None:
                if time.monotonic() >= deadline:
                    reason = "time limit"
                    break
                if sys.platform == "darwin":
                    rss = mac_resident(proc.pid)
                    if rss is None:
                        # macOS discards proc_taskinfo during exit, before
                        # waitpid can reap the child. Confirm completion within
                        # one normal monitoring interval, with the same deadline.
                        if measured_rss:
                            try:
                                proc.wait(
                                    timeout=min(
                                        0.02, max(0, deadline - time.monotonic())
                                    )
                                )
                                break
                            except subprocess.TimeoutExpired:
                                pass
                        reason = "memory monitoring unavailable"
                        break
                    measured_rss = True
                    if rss > 2_000_000_000:
                        reason = "memory limit"
                        break
                time.sleep(0.02)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        output = get_output(stdout, stderr, success=proc.returncode == 0 and not reason)
    truncated = len(output) > 32768
    text = output[:32768].decode(errors="replace")
    if reason:
        text += "\n" + reason
    result = dict(
        ok=proc.returncode == 0 and not reason,
        output=text,
        backend=backend,
        label="computed, not certified",
        truncated=truncated,
    )
    # The result of ``analyze`` goes into Marvin's context and is cut to fit it. A caller that
    # parses the output itself (a program run) takes all of it, up to the 32 KiB above.
    while fit_context and prompt.tokens(encoded(result).decode()) > 1930:
        result["truncated"] = True
        result["output"] = result["output"][: max(1, len(result["output"]) * 3 // 4)]
    return result


def analyze(root, code, reason):
    _text(reason, "reason")
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > 65536:
        raise ValueError("expected a short Python program of at most 64 KiB")
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if state.get("pause") or state["pending"]:
            raise ValueError("campaign paused or reservation pending")
        allowed = runtime._budget(state, db, "analyze", {})
        if allowed <= 0:
            raise ValueError("other bucket or physical budget exhausted")
        started = time.monotonic()
        cpu = runtime._cpu()
        invocation = uuid.uuid4().hex
        state["pending"] = dict(
            action="analyze",
            settings={},
            started=time.time(),
            revision=state["revision"],
            allowed_seconds=allowed,
            invocation_id=invocation,
            charge_rowid_before_action=db.execute(
                "SELECT COALESCE(MAX(rowid),0) FROM charges"
            ).fetchone()[0],
        )
        runtime._save(db, state)
        db.commit()
        try:
            with tempfile.TemporaryDirectory(prefix="agenticdd-analysis-") as workdir:
                work = Path(workdir).resolve()
                inputs = work / "input"
                inputs.mkdir()
                export_buffer(inputs, db, state, deadline=started + allowed)
                result = execute(
                    work, code, min(started + allowed, time.monotonic() + 31)
                )
        except Exception as error:
            result = dict(ok=False, output=str(error), label="computed, not certified")
        elapsed = time.monotonic() - started
        used = max(0, runtime._cpu() - cpu)
        state["pending"] = None
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)",
            ("analyze", "direct", elapsed, used, 0),
        )
        result["cost_seconds"] = elapsed
        record(
            db,
            state,
            "analyze",
            dict(result, code=code, reason=reason),
            wall_seconds=elapsed,
            cpu_seconds=used,
            invocation_id=invocation,
        )
        db.commit()
        return result
