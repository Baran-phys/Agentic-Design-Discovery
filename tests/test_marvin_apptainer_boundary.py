"""Marvin can receive code only after the actual Apptainer filesystem is checked."""

import pytest
from agenticdd.marvin import analysis_tool

ROOT = "1 0 7:0 / / ro,nodev - squashfs /dev/loop0 ro\n"
INPUT = "2 1 8:0 /work/input /input ro,nodev - ext4 /dev/sda1 rw\n"
WORK = "3 1 8:0 /work/scratch /tmp rw,nodev - ext4 /dev/sda1 rw\n"


def test_readonly_math_image_with_only_export_and_scratch_is_admitted():
    analysis_tool.check_mounts(ROOT + INPUT + WORK)


@pytest.mark.parametrize(
    "bad",
    [
        ROOT.replace("ro,nodev", "rw,nodev") + INPUT + WORK,
        ROOT + INPUT.replace("ro,nodev", "rw,nodev") + WORK,
        ROOT + INPUT,
        INPUT + WORK,
        ROOT + INPUT + WORK + "4 1 8:0 /work /site ro - ext4 /dev/sda1 rw\n",
        ROOT + INPUT + WORK + "4 1 0:7 / /proc rw - proc proc rw\n",
        ROOT + INPUT + WORK + "4 1 8:0 /work /tmp/other ro - ext4 /dev/sda1 rw\n",
    ],
)
def test_container_rejects_writable_or_unexpected_mounts(bad):
    with pytest.raises(RuntimeError):
        analysis_tool.check_mounts(bad)


def test_mount_and_output_descriptors_identify_the_authorized_files(tmp_path):
    import os
    from contextlib import ExitStack

    inputs = tmp_path / "input"
    scratch = tmp_path / "scratch"
    inputs.mkdir()
    scratch.mkdir()
    with ExitStack() as stack:
        stdout = stack.enter_context((tmp_path / "out").open("w+b"))
        stderr = stack.enter_context((tmp_path / "err").open("w+b"))
        directories = [os.open(path, os.O_RDONLY) for path in (inputs, scratch)]
        for fd in directories:
            stack.callback(os.close, fd)
        fds = [*directories, stdout.fileno(), stderr.fileno()]
        analysis_tool.check_handles(fds, inputs, scratch, stdout, stderr)
        for wrong in (fds[::-1], fds[:-1], [*fds[:3], stdout.fileno()]):
            with pytest.raises(RuntimeError):
                analysis_tool.check_handles(wrong, inputs, scratch, stdout, stderr)


def test_launcher_stderr_is_separate_and_failed_programs_report_the_exception(tmp_path):
    with (
        (tmp_path / "out").open("w+b") as stdout,
        (tmp_path / "err").open("w+b") as stderr,
    ):
        stdout.write(b"17\n")
        stderr.write(b"Apptainer startup warning\n")
        assert analysis_tool.get_output(stdout, stderr, success=True) == b"17\n"
        stderr.write(b"PermissionError: test access denied\n")
        failed = analysis_tool.get_output(stdout, stderr, success=False)
        assert failed.startswith(b"17\n") and failed.endswith(b"test access denied\n")


def test_identity_check_rejects_an_ordinary_process_before_sending_code(
    tmp_path, monkeypatch
):
    from array import array
    import os
    import socket
    import struct

    # Synthetic kernel control data lets this rejection path run on macOS too.
    monkeypatch.setattr(socket, "SCM_CREDENTIALS", 0x7F00, raising=False)
    monkeypatch.setattr(analysis_tool.Path, "samefile", lambda *_: True)
    source = (tmp_path / "test").open("w+b")
    try:
        duplicates = [os.dup(source.fileno()) for _ in range(4)]

        class Peer:
            def recvmsg(self, *_):
                return (
                    b"ready",
                    [
                        (
                            socket.SOL_SOCKET,
                            socket.SCM_CREDENTIALS,
                            struct.pack("3i", os.getpid(), os.geteuid(), os.getegid()),
                        ),
                        (
                            socket.SOL_SOCKET,
                            socket.SCM_RIGHTS,
                            array("i", duplicates).tobytes(),
                        ),
                    ],
                    0,
                    None,
                )

            def sendall(self, _):
                pytest.fail("the program reached a process sharing a host namespace")

        with pytest.raises(RuntimeError, match="shares the host mnt namespace"):
            analysis_tool.authorize_container(
                Peer(),
                tmp_path,
                tmp_path,
                source,
                source,
                {"private_network": False, "code": "print(1)"},
            )
        for fd in duplicates:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        source.close()
