"""Trusted bootstrap for Marvin's short numerical programs. Invoked with python -I -S."""

import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import sys
import sysconfig


def hard_limit(which, requested):
    _, hard = resource.getrlimit(which)
    limit = min(hard, requested) if hard >= 0 else requested
    resource.setrlimit(which, (limit, limit))


def landlock(readable, writable):
    """Allow only numerical runtime files, the immutable export and private scratch."""
    libc = ctypes.CDLL(None, use_errno=True)

    def syscall(number, *args):
        value = libc.syscall(number, *args)
        if value < 0:
            raise OSError(ctypes.get_errno(), "Landlock isolation unavailable")
        return value

    if os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("unsupported Linux architecture for analysis isolation")
    abi = syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError("analysis requires Landlock ABI 3 or higher")
    rights = (1 << 15) - 1
    rules = ctypes.c_uint64(rights)
    fd = syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("rights", ctypes.c_uint64), ("parent", ctypes.c_int32)]

    for directory, access in [(p, 12) for p in readable] + [(writable, rights & ~1)]:
        path = Path(directory)
        if not path.exists():
            continue
        handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(access if path.is_dir() else 4, handle)
            syscall(445, fd, 1, ctypes.byref(rule), 0)
        finally:
            os.close(handle)
    if libc.prctl(38, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "could not set no_new_privs")
    syscall(446, fd, 0)
    os.close(fd)


def linux_syscalls():
    """Numerical functions may read mapped packages and compute, with no network or new processes."""
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp initialization failed")
    names = """read write readv writev pread64 pwrite64 lseek close close_range fstat newfstatat stat statx lstat
    access faccessat faccessat2 open openat readlink readlinkat getcwd chdir fchdir getdents64
    mmap mremap munmap mprotect madvise brk msync ftruncate truncate fsync fdatasync
    mkdir mkdirat unlink unlinkat rmdir rename renameat renameat2 umask
    fcntl ioctl dup dup2 dup3 pipe pipe2 poll ppoll select pselect6
    rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack clock_gettime gettimeofday time clock_nanosleep nanosleep
    futex futex_waitv sched_yield sched_getaffinity getpid gettid getppid getuid getgid geteuid getegid
    getrandom getrusage sysinfo uname times exit exit_group restart_syscall"""
    try:
        for name in names.split():
            nr = sec.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
                raise RuntimeError("could not install numerical syscall rule")
        if sec.seccomp_load(ctx):
            raise RuntimeError("could not load numerical syscall filter")
    finally:
        sec.seccomp_release(ctx)


def seatbelt(readable, writable):
    library = ctypes.CDLL("/usr/lib/libsandbox.dylib")
    paths = " ".join("(subpath " + json.dumps(str(p)) + ")" for p in readable)
    profile = (
        f"(version 1)(deny default)(allow sysctl-read)(allow signal (target self))"
        f"(allow file-read* file-map-executable {paths} (subpath {json.dumps(writable)}))"
        f"(allow file-write* (subpath {json.dumps(writable)}))(deny file-link)"
    )
    error = ctypes.c_char_p()
    if library.sandbox_init(profile.encode(), 0, ctypes.byref(error)):
        raise RuntimeError("could not establish macOS Seatbelt isolation")


def main():
    container = sys.argv[1:] == ["--container"]
    if container:
        from array import array
        import socket

        # Only the trusted bootstrap owns the handshake descriptor. Marvin
        # begins with regular stdout/stderr and no inherited socket or dirfd.
        os.closerange(3, os.sysconf("SC_OPEN_MAX"))
        with socket.socket(fileno=0) as control:
            directories = [
                os.open(path, os.O_DIRECTORY | os.O_PATH | os.O_CLOEXEC)
                for path in ("/input", "/tmp")
            ]
            try:
                control.sendmsg(
                    [b"ready"],
                    [
                        (
                            socket.SOL_SOCKET,
                            socket.SCM_RIGHTS,
                            array("i", [*directories, 1, 2]),
                        )
                    ],
                )
            finally:
                for fd in directories:
                    os.close(fd)
            with control.makefile("rb") as program:
                request = json.load(program)
        for name in ("buffer.json", "buffer.npz"):
            os.symlink("/input/" + name, name)
    else:
        request = json.load(sys.stdin)
    hard_limit(resource.RLIMIT_CPU, 30)
    hard_limit(resource.RLIMIT_FSIZE, 16 * 1024**2)
    if sys.platform.startswith("linux"):
        hard_limit(resource.RLIMIT_AS, 2_000_000_000)
    numerical = Path(request["packages"])
    sys.path.insert(0, str(numerical))
    import encodings.idna  # noqa: F401
    import socket  # noqa: F401
    import numpy  # noqa: F401
    import scipy.spatial  # noqa: F401
    import scipy.stats  # noqa: F401

    # For ordinary isolated Python the OS file filter limits paths to these files.
    # In Apptainer the host has checked the complete mount table and both private binds.
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    readable = [
        p for p in stdlib.iterdir() if p.name not in ("site-packages", "dist-packages")
    ]
    readable.extend(
        [numerical, Path(request["export"]), Path("/dev/urandom"), Path("/dev/null")]
    )
    for package in (numpy, scipy):
        directory = Path(package.__file__).resolve().parent
        readable.extend(
            [
                directory,
                directory.with_suffix(".libs"),
                directory.with_suffix(".dylibs"),
            ]
        )
    if sys.platform == "darwin":
        seatbelt(readable + ["/System/Library", "/usr/lib"], os.getcwd())
    elif sys.platform.startswith("linux"):
        ctypes.CDLL("libseccomp.so.2")
        if not container:
            landlock(readable, os.getcwd())
        linux_syscalls()
    else:
        raise RuntimeError("no analysis sandbox on this operating system")
    exec(compile(request["code"], "<Marvin>", "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    main()
