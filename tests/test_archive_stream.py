"""Byte recovery and publication tests on disposable data only."""

import gzip
import hashlib
import lzma
import os

import pytest


@pytest.mark.parametrize("codec", ["gzip", "lzma"])
def test_streaming_roundtrip(tmp_path, codec):
    from agenticdd.core import archive_stream as a

    data = os.urandom(1_200_000) + b"\0" * 2_500_000
    source = tmp_path / "source"
    source.write_bytes(data)
    packed, restored = tmp_path / "packed", tmp_path / "restored"
    with source.open("rb") as stream:
        record = a.compress(stream, packed, codec)
        assert not stream.closed
    assert record["bytes"] == len(data)
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["compressed_sha256"] == hashlib.sha256(packed.read_bytes()).hexdigest()
    assert record["compressed_bytes"] == packed.stat().st_size
    assert (gzip if codec == "gzip" else lzma).decompress(packed.read_bytes()) == data
    assert packed.stat().st_mode & 0o077 == 0
    a.restore(packed, restored, record)
    assert restored.read_bytes() == source.read_bytes() == data
    assert restored.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("codec", ["gzip", "lzma"])
@pytest.mark.parametrize("damage", ["truncated", "trailing", "size", "compressed", "content", "limit"])
def test_bad_stream_never_published(tmp_path, codec, damage):
    from agenticdd.core import archive_stream as a

    src, packed, out = (tmp_path / p for p in ("src", "packed", "out"))
    src.write_bytes(b"a" * 2_000_000)
    with src.open("rb") as stream:
        info = a.compress(stream, packed, codec)
    if damage in ("truncated", "trailing"):
        bad = packed.read_bytes()[:-1] if damage == "truncated" else packed.read_bytes() + b"other"
        packed.write_bytes(bad)
        info.update(compressed_bytes=len(bad), compressed_sha256=hashlib.sha256(bad).hexdigest())
    elif damage == "compressed":
        info["compressed_sha256"] = "0"*64
    elif damage == "content":
        info["sha256"] = "0"*64
    elif damage == "limit":
        info["bytes"] = 1
    else:
        info["bytes"] += 1
    with pytest.raises(ValueError):
        a.restore(packed, out, info)
    assert set(tmp_path.iterdir()) == {src, packed}


def test_no_overwrite_even_if_name_appears_during_write(tmp_path):
    from agenticdd.core import archive_stream as a

    path = tmp_path / "out"
    with pytest.raises(FileExistsError):
        with a.atomic_output(path) as f:
            f.write(b"draft")
            path.write_bytes(b"other")
    assert path.read_bytes() == b"other"
    with pytest.raises(KeyboardInterrupt):
        with a.atomic_output(tmp_path / "partial") as f:
            f.write(b"partial")
            raise KeyboardInterrupt
    assert list(tmp_path.iterdir()) == [path]


def test_short_space_preserves_source(tmp_path, monkeypatch):
    from agenticdd.core import archive_stream as a

    src, packed = tmp_path / "data", tmp_path / "packed"
    src.write_bytes(b"sample")
    with src.open("rb") as stream:
        monkeypatch.setattr(a.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 1}))
        with pytest.raises(OSError, match="space"):
            a.compress(stream, packed, "gzip")
    assert not packed.exists()
    assert src.read_bytes() == b"sample"


def test_reject_unknown_codec_and_existing_target(tmp_path):
    from agenticdd.core import archive_stream as a

    src, packed = tmp_path / "data", tmp_path / "packed"
    src.write_bytes(b"sample")
    with src.open("rb") as stream:
        with pytest.raises(ValueError, match="codec"):
            a.compress(stream, packed, "zip")
        info = a.compress(stream, packed, "gzip")
        with pytest.raises(FileExistsError):
            a.compress(stream, packed, "gzip")
    with pytest.raises(FileExistsError):
        a.restore(packed, src, info)
    assert src.read_bytes() == b"sample"
