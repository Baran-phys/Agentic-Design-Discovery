"""Write-once, atomic publication of a file; the host uses it to repair a torn journal."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid


@contextlib.contextmanager
def _parent(root, relative):
    if not isinstance(relative, str) or not relative or len(relative) > 1024 or "\x00" in relative:
        raise ValueError("invalid evidence path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("invalid evidence path")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd, path.name
    finally:
        os.close(fd)


def _read(root, relative, limit, *, tail=False):
    with _parent(root, relative) as (directory, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("evidence must be a regular file with one link")
        if info.st_size > limit and not tail:
            raise ValueError("evidence exceeds its byte allowance")
        if tail:
            stream.seek(max(0, info.st_size - limit))
        raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("evidence changed beyond its byte allowance")
        return raw, info.st_size


def _write_once(root, relative, raw):
    """Publish atomically; an existing immutable copy must match byte for byte."""
    with _parent(root, relative) as (directory, name):
        temporary = ".recovery-" + uuid.uuid4().hex
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory,
                        follow_symlinks=False)
            except FileExistsError:
                existing, _ = _read(root, relative, len(raw))
                if existing != raw:
                    raise ValueError("immutable recovery evidence differs")
            os.fsync(directory)
        finally:
            os.unlink(temporary, dir_fd=directory)
