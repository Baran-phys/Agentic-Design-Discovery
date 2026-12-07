"""Bounded file acquisition for the independent checker.

Authored during the pilot; execute only after scored sessions have ended.
No generated adapter or numerical search is involved in these regressions.
"""
import errno
import json
import os
from pathlib import Path

import pytest

from agenticdd.verification import common, verify


PROBLEM = "determinant-2-q-rank-at-most-2-v1"


def certificate():
    return {"schema_version": "agenticdd.tensor-certificate.v1",
            "problem_id": PROBLEM, "field": "Q",
            "factors": [[["1", "0"], ["0", "1"]], [["0", "-1"], ["1", "0"]]]}


def record_descriptors(monkeypatch):
    opened = []
    original_open = os.open

    def bounded_open(path, flags, *args, **kwargs):
        # Assert before opening: accidentally dropping nonblocking mode must
        # fail the FIFO regression without blocking the test runner itself.
        assert flags & os.O_NOFOLLOW
        assert flags & os.O_NONBLOCK
        descriptor = original_open(path, flags, *args, **kwargs)
        opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(common.os, "open", bounded_open)
    return opened


def assert_closed(descriptors):
    for descriptor in descriptors:
        with pytest.raises(OSError) as failure:
            os.fstat(descriptor)
        assert failure.value.errno == errno.EBADF


def assert_incomplete(result):
    assert result["status"] == "verification_incomplete", result
    assert result["valid"] is False and result["conclusive"] is False
    assert result["coefficients_checked"] == 0
    assert "candidate_hash" not in result


def test_regular_certificate_preserves_exact_verdict_and_canonical_hash(tmp_path, monkeypatch):
    value = certificate()
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    descriptors = record_descriptors(monkeypatch)
    from_file = verify(PROBLEM, path)
    from_memory = verify(PROBLEM, value)
    assert from_file["valid"] and from_file["status"] == "exact_identity_verified"
    assert from_file["coefficients_checked"] == 4
    assert from_file["candidate_hash"] == from_memory["candidate_hash"] == common.digest(value)
    assert_closed(descriptors)


@pytest.mark.parametrize("kind", ["fifo", "directory", "device", "symlink"])
def test_nonregular_inputs_reject_without_reading_or_blocking(tmp_path, monkeypatch, kind):
    path = tmp_path / "input"
    if kind == "fifo":
        os.mkfifo(path)  # No writer is started.
    elif kind == "directory":
        path.mkdir()
    elif kind == "device":
        path = Path("/dev/zero")
        if not path.exists():
            pytest.skip("The controlled character-device fixture is unavailable")
    else:
        target = tmp_path / "target.json"
        target.write_text(json.dumps(certificate()))
        path.symlink_to(target)
    descriptors = record_descriptors(monkeypatch)

    def forbidden_read(*args, **kwargs):
        raise AssertionError("A nonregular certificate must be rejected before reading")

    def forbidden_read_text(*args, **kwargs):
        raise AssertionError("Certificate acquisition must not regress to unbounded read_text")

    monkeypatch.setattr(common.os, "read", forbidden_read)
    monkeypatch.setattr(Path, "read_text", forbidden_read_text)
    result = verify(PROBLEM, path)
    assert result["status"] == "rejected", result
    assert result["valid"] is False and result["conclusive"] is True
    assert "candidate_hash" not in result
    assert_closed(descriptors)


@pytest.mark.parametrize("payload", [b"\xff", b"{", b"[]", b"null"])
def test_malformed_regular_input_is_rejected_and_descriptor_closed(tmp_path, monkeypatch, payload):
    path = tmp_path / "certificate.json"
    path.write_bytes(payload)
    descriptors = record_descriptors(monkeypatch)
    result = verify(PROBLEM, path)
    assert result["status"] == "rejected"
    assert result["valid"] is False and result["conclusive"] is True
    assert "candidate_hash" not in result
    assert_closed(descriptors)


def test_oversized_regular_file_is_incomplete_without_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "MAX_CERTIFICATE_BYTES", 32)
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * 33)
    descriptors = record_descriptors(monkeypatch)

    def forbidden_read(*args, **kwargs):
        raise AssertionError("Known oversized input must not be read")

    monkeypatch.setattr(common.os, "read", forbidden_read)
    assert_incomplete(verify(PROBLEM, path))
    assert_closed(descriptors)


def test_growth_after_initial_stat_reads_no_more_than_maximum_plus_one(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "MAX_CERTIFICATE_BYTES", 32)
    path = tmp_path / "growing.json"
    path.write_bytes(b"{}")
    descriptors = record_descriptors(monkeypatch)
    real_read = os.read
    requests, returned = [], []

    def growing_read(descriptor, count):
        if not requests:
            with path.open("ab") as stream:
                stream.write(b" " * 64)
        requests.append(count)
        value = real_read(descriptor, count)
        returned.append(len(value))
        return value

    monkeypatch.setattr(common.os, "read", growing_read)
    assert_incomplete(verify(PROBLEM, path))
    assert requests and sum(returned) <= 33
    assert all(0 < count <= 33 for count in requests)
    assert_closed(descriptors)


@pytest.mark.parametrize("change", ["in_place", "replace", "remove"])
def test_mutation_is_inconclusive_even_if_the_captured_bytes_form_valid_json(tmp_path, monkeypatch, change):
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(certificate()))
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(path.read_bytes())
    before = path.stat()
    descriptors = record_descriptors(monkeypatch)
    real_read = os.read
    changed = [False]

    def mutating_read(descriptor, count):
        value = real_read(descriptor, count)
        if not changed[0]:
            changed[0] = True
            if change == "in_place":
                # Same length/content, with an explicit metadata change: even
                # benign observed mutation must not silently count as stable.
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000))
            elif change == "replace":
                os.replace(replacement, path)
            else:
                path.unlink()
        return value

    monkeypatch.setattr(common.os, "read", mutating_read)
    assert_incomplete(verify(PROBLEM, path))
    assert_closed(descriptors)


def test_path_replacement_before_first_read_is_detected(tmp_path, monkeypatch):
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(certificate()))
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(path.read_bytes())
    descriptors = record_descriptors(monkeypatch)
    real_fstat = os.fstat
    changed = [False]

    def replacing_fstat(descriptor):
        result = real_fstat(descriptor)
        if not changed[0]:
            changed[0] = True
            os.replace(replacement, path)
        return result

    monkeypatch.setattr(common.os, "fstat", replacing_fstat)
    assert_incomplete(verify(PROBLEM, path))
    monkeypatch.setattr(common.os, "fstat", real_fstat)
    assert_closed(descriptors)


@pytest.mark.parametrize("replacement", ["fifo", "symlink"])
def test_replacement_between_path_inspection_and_open_is_incomplete(tmp_path, monkeypatch, replacement):
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(certificate()))
    target = tmp_path / "target.json"
    target.write_bytes(path.read_bytes())
    real_open = os.open
    descriptors = []

    def replacing_open(name, flags, *args, **kwargs):
        # A swap after the initial stat must neither block opening a FIFO nor
        # treat a changed path as a conclusive malformed-certificate verdict.
        assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW
        path.unlink()
        if replacement == "fifo":
            os.mkfifo(path)
        else:
            path.symlink_to(target)
        descriptor = real_open(name, flags, *args, **kwargs)
        descriptors.append(descriptor)
        return descriptor

    monkeypatch.setattr(common.os, "open", replacing_open)
    assert_incomplete(verify(PROBLEM, path))
    assert_closed(descriptors)


def test_read_error_is_nonconclusive_and_closes_descriptor(tmp_path, monkeypatch):
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(certificate()))
    descriptors = record_descriptors(monkeypatch)

    def denied_read(*args):
        raise PermissionError(errno.EACCES, "simulated read denial")

    monkeypatch.setattr(common.os, "read", denied_read)
    assert_incomplete(verify(PROBLEM, path))
    assert_closed(descriptors)


def test_existing_dispatch_deadline_still_applies_after_bounded_file_acquisition(tmp_path, monkeypatch):
    path = tmp_path / "certificate.json"
    path.write_text(json.dumps(certificate()))
    descriptors = record_descriptors(monkeypatch)
    real_read = os.read
    clock = [0.0]

    def delayed_read(descriptor, count):
        value = real_read(descriptor, count)
        clock[0] = 2.0
        return value

    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.os, "read", delayed_read)
    assert_incomplete(verify(PROBLEM, path, wall_seconds=1.0))
    assert_closed(descriptors)
