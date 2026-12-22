"""Lossless file transport. The caller owns the database lock and the receipt."""

from contextlib import contextmanager
import ctypes
from hashlib import sha256
import lzma
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zlib


CHUNK = 1024 * 1024
EXTENSIONS = {"gzip": "gz", "lzma": "xz"}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require_space(directory, needed):
    if shutil.disk_usage(directory).free < needed:
        raise OSError(f"insufficient free space, need {needed} bytes")


def pack_reserve(size):
    # Allow for incompressible input, framing and allocation rounding.
    return size + size // 50 + CHUNK


def publish(staged, destination):
    """Atomically publish a file or directory with no second link after a crash."""
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(staged), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        # Absolute paths ignore the directory file descriptors.
        result = libc.renameat2(-1, os.path.abspath(src), -1, os.path.abspath(dst), 1)  # RENAME_NOREPLACE
    else:
        raise OSError("atomic no-replace rename unavailable on this system")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))
    sync_directory(destination.parent)


@contextmanager
def atomic_output(path):
    """Publish a private, durable file only if no entry owns the final name."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".ledger-")
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        publish(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def fingerprint(stream):
    stream.seek(0)
    h = sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return fingerprint(stream)


def compress(source, target, codec):
    """Leave source open. Closing another descriptor can drop SQLite locks."""
    if codec not in EXTENSIONS:
        raise ValueError("unknown archive codec")
    encoder = (zlib.compressobj(6, wbits=31) if codec == "gzip"
               else lzma.LZMACompressor(format=lzma.FORMAT_XZ, preset=1))
    size = os.fstat(source.fileno()).st_size
    require_space(target.parent, pack_reserve(size))
    source.seek(0)
    original, compressed = sha256(), sha256()
    with atomic_output(target) as output:
        for block in iter(lambda: source.read(CHUNK), b""):
            original.update(block)
            payload = encoder.compress(block)
            output.write(payload)
            compressed.update(payload)
        if source.tell() != size:
            raise ValueError("source size changed")
        end = encoder.flush()
        output.write(end)
        compressed.update(end)
        packed = output.tell()
    return dict(codec=codec, bytes=size, sha256=original.hexdigest(),
                compressed_bytes=packed, compressed_sha256=compressed.hexdigest())


def restore(packed, target, record):
    """Decode one stream with bounded memory. Check both identities before publication."""
    size, codec = record["bytes"], record["codec"]
    if codec not in EXTENSIONS or type(size) is not int or size < 0:
        raise ValueError("invalid codec or size")
    if packed.is_symlink() or packed.stat().st_size != record["compressed_bytes"]:
        raise ValueError("wrong archive size or path")
    require_space(target.parent, size)
    decoder = (zlib.decompressobj(wbits=31) if codec == "gzip" else
               lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 * CHUNK))
    original, compressed = sha256(), sha256()
    with packed.open("rb") as stream, atomic_output(target) as output:
        for block in iter(lambda: stream.read(CHUNK), b""):
            if decoder.eof:
                raise ValueError("trailing data")
            compressed.update(block)
            while True:
                try:
                    data = decoder.decompress(block, min(CHUNK, size - output.tell() + 1))
                except (lzma.LZMAError, zlib.error) as error:
                    raise ValueError("corrupt archive") from error
                if output.tell() + len(data) > size:
                    raise ValueError("restored size exceeds receipt")
                output.write(data)
                original.update(data)
                if decoder.eof:
                    if decoder.unused_data:
                        raise ValueError("trailing data")
                    break
                if codec == "gzip":
                    block = decoder.unconsumed_tail
                    if not block:
                        break
                elif decoder.needs_input:
                    break
                else:
                    block = b""
        if not decoder.eof or output.tell() != size:
            raise ValueError("truncated stream or wrong size")
        if (compressed.hexdigest() != record["compressed_sha256"]
                or original.hexdigest() != record["sha256"]):
            raise ValueError("archive or restored ledger hash mismatch")
