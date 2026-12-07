"""Exact certificate parsing with bounded resources; no numerical imports."""
import hashlib
import json
import math
import errno
import os
import re
import stat
import time
from fractions import Fraction
from pathlib import Path

MAX_CERTIFICATE_BYTES = 8 * 1024 * 1024
MAX_INTEGER_DIGITS = 1000
_READ_CHUNK_BYTES = 64 * 1024
RATIONAL = re.compile(r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)(?:/[1-9][0-9]*)?\Z")


class VerificationLimit(Exception):
    """Resources or stable input were unavailable; no complete verdict."""


class VerificationBudget:
    """Bound exact arithmetic between operations and before denominator growth.

    Python cannot interrupt a single integer arithmetic operation in process.
    The denominator bound limits its input size, while the wall-clock checks
    stop subsequent operations. This is not a hard real-time process limit.
    """

    def __init__(self, wall_seconds=30.0, max_denominator_bits=100000):
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ValueError("verification wall_seconds must be finite and positive")
        if type(max_denominator_bits) is not int or max_denominator_bits < 1:
            raise ValueError("max_denominator_bits must be a positive integer")
        self.wall_seconds = float(wall_seconds)
        self.max_denominator_bits = max_denominator_bits
        self.started = time.monotonic()
        self.deadline = self.started + self.wall_seconds
        self.progress = {}

    def check(self):
        if time.monotonic() >= self.deadline:
            raise VerificationLimit("verification wall-clock limit reached; no complete verdict")

    def check_denominator_bits(self, bits):
        self.check()
        self.progress["denominator_bits_upper_bound"] = bits
        if bits > self.max_denominator_bits:
            raise VerificationLimit("certificate exceeds the exact-arithmetic denominator-bit budget")

    def report(self):
        return {
            **self.progress,
            "verification_resources": {
                "wall_seconds": self.wall_seconds,
                "max_denominator_bits": self.max_denominator_bits,
                "elapsed_seconds": time.monotonic() - self.started,
                "deadline_kind": "checked_between_bounded_arithmetic_operations",
            },
        }


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def parse_rational(value):
    if not isinstance(value, str) or len(value) > 2 * MAX_INTEGER_DIGITS + 2 or not RATIONAL.fullmatch(value):
        raise ValueError("expected a canonical bounded rational string")
    parts = value.split("/")
    if any(len(x.lstrip("-")) > MAX_INTEGER_DIGITS for x in parts):
        raise ValueError("rational integer exceeds verifier digit limit")
    result = Fraction(value)
    if str(result) != value:
        raise ValueError("rational must be reduced and canonical")
    return result


def _file_signature(info):
    return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode), info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _read_candidate_file(path):
    """Capture bounded bytes from an observed-stable regular file.

    Nonblocking open prevents a FIFO from blocking before its type can be
    checked. No-follow protects the final path component; this function is not
    a filesystem sandbox. Descriptor and path observations detect observed
    replacement/modification, not arbitrary adversarial change-and-restore.
    Ordinary regular-file I/O is not a hard wall-clock deadline: callers that
    require one still need the separate verifier-process timeout.
    """
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise VerificationLimit("safe nonblocking certificate-file reads are unavailable")
    try:
        initial = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise VerificationLimit("certificate path could not be inspected: " + str(exc)) from exc
    if not stat.S_ISREG(initial.st_mode):
        raise ValueError("certificate path must refer directly to a regular file")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise VerificationLimit("certificate path changed to a symbolic link before opening") from exc
        raise VerificationLimit("certificate could not be opened for stable reading: " + str(exc)) from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or _file_signature(initial) != _file_signature(before):
            raise VerificationLimit("certificate changed between path inspection and opening")
        if before.st_size > MAX_CERTIFICATE_BYTES:
            raise VerificationLimit("certificate exceeds verifier file-byte allowance")
        named_before = os.stat(path, follow_symlinks=False)
        if _file_signature(named_before) != _file_signature(before):
            raise VerificationLimit("certificate path changed before reading; no stable input verdict")
        pieces, size = [], 0
        while True:
            # Read at most MAX+1 bytes even if the file grows after fstat.
            block = os.read(descriptor, min(_READ_CHUNK_BYTES, MAX_CERTIFICATE_BYTES + 1 - size))
            if not block:
                break
            size += len(block)
            if size > MAX_CERTIFICATE_BYTES:
                raise VerificationLimit("certificate exceeds verifier file-byte allowance")
            pieces.append(block)
        after = os.fstat(descriptor)
        named_after = os.stat(path, follow_symlinks=False)
        if (_file_signature(before) != _file_signature(after)
                or _file_signature(after) != _file_signature(named_after)
                or size != before.st_size):
            raise VerificationLimit("certificate changed while reading; no stable input verdict")
        return b"".join(pieces)
    except OSError as exc:
        raise VerificationLimit("certificate stability or reading could not be established: " + str(exc)) from exc
    finally:
        os.close(descriptor)


def load_candidate(candidate):
    from_file = isinstance(candidate, (str, Path))
    if from_file:
        try:
            value = json.loads(_read_candidate_file(Path(candidate)).decode("utf-8"))
        except RecursionError as exc:
            raise ValueError("certificate exceeds supported JSON nesting depth") from exc
    else:
        value = candidate
    if not isinstance(value, dict):
        raise ValueError("certificate must be a JSON object")
    try:
        encoded = canonical_json(value).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("certificate exceeds supported JSON nesting depth") from exc
    if len(encoded) > MAX_CERTIFICATE_BYTES:
        if from_file:
            raise VerificationLimit("canonical certificate exceeds verifier byte allowance")
        raise ValueError("certificate exceeds verifier byte limit")
    return value


def verifier_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()
