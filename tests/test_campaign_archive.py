"""Offline database transport with disposable campaign folders."""
import base64
import fcntl
import json
import os
import sqlite3

import pytest

from agenticdd.core import field, flow, runtime
from test_core_host import brief


def finished(root, /, compact=False, **changes):
    contract = dict(brief(7), discovery_protocol=6)
    if compact:
        contract["ledger_storage"] = "compact-v1"
    runtime.create(root, contract, development=True)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state.update(phase="qualified", ended=state["started"] + 5)
        checkpoint = field.store(root, base64.b64encode(b"private fixture"))
        state["results"]["fit"] = dict(checkpoint=checkpoint, corpus=flow._store_corpus(state, []))
        state.update(changes)
        runtime._save(db, state)
    return root / runtime.DATABASE


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("codec", ["lzma","gzip"])
def test_restore_is_exact_and_cannot_replace_a_database(tmp_path, compact, codec):
    from agenticdd.core import campaign_archive as archive
    root, dest = tmp_path / "campaign", tmp_path / "out"
    path = finished(root, compact)
    data = path.read_bytes()
    receipt = archive.pack(root, dest, codec)
    assert receipt == json.loads((dest / "receipt.json").read_bytes())
    assert receipt["bytes"] == len(data) and receipt["codec"] == codec
    assert "private fixture" not in str(receipt)
    assert receipt["storage"] == ("compact-v1" if compact else "legacy")
    assert dest.stat().st_mode & 0o077 == 0
    assert path.read_bytes() == data
    assert archive.verify(root, dest) == receipt
    with pytest.raises(FileExistsError):
        archive.restore(root, dest)
    with pytest.raises(FileExistsError):
        archive.pack(root, dest, codec)
    path.rename(tmp_path / "kept")
    assert archive.verify(root, dest) == receipt and not path.exists()
    assert archive.restore(root, dest) == receipt and path.read_bytes() == data
    assert runtime.inspect(root)["phase"] == "qualified"


@pytest.mark.parametrize("changes", [
    {"phase":"live"}, {"phase":"interrupted"}, {"pending":{"action":"live"}},
    {"ordinary_check":{"revision":2}}, {"exact_final":"started"}, {"exact_timing":{}},
    {"pause":{"question":"continue?"}}, {"ended":None}, {"root":"other"},
])
def test_unsettled_or_unbound_campaign_is_refused(tmp_path, changes):
    from agenticdd.core import campaign_archive as archive
    root, dest = tmp_path / "campaign", tmp_path / "out"
    path = finished(root, **changes)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        archive.pack(root, dest)
    assert path.read_bytes() == before and not dest.exists()


@pytest.mark.parametrize("damage", ["-wal","-shm","-journal","locked","hardlink","symlink",
                                    "layout","protocol","checkpoint","corpus","reference"])
def test_dangerous_source_is_refused(tmp_path, damage):
    from agenticdd.core import campaign_archive as archive
    root, dest = tmp_path / "campaign", tmp_path / "out"
    path = finished(root)
    with (root / "discovery.lock").open("rb") as lock:
        if damage.startswith("-"):
            path.with_name(path.name + damage).touch()
        elif damage == "locked":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif damage == "hardlink":
            os.link(path, tmp_path / "link")
        elif damage == "symlink":
            path.symlink_to(path.rename(tmp_path / "target"))
        elif damage in ("layout","protocol"):
            with runtime._connect(root, write=True) as db:
                state = runtime._read(db)
                if damage == "layout":
                    state["contract"]["ledger_storage"] = "compact-v1"
                else:
                    state["contract"]["discovery_protocol"] = 5
                runtime._save(db, state)
        else:
            folder = {"checkpoint":"checkpoints", "corpus":"fit-corpora", "reference":"marvin-reference"}[damage]
            next((root / folder).iterdir()).rename(tmp_path / "kept")
        before = path.read_bytes()
        with pytest.raises((OSError,ValueError)):
            archive.pack(root, dest)
        assert not dest.exists() and path.read_bytes() == before


@pytest.mark.parametrize("damage", ["receipt","stream","manifest","companion","other","symlink","sidecar"])
def test_restore_revalidates_inputs(tmp_path, damage):
    from agenticdd.core import campaign_archive as archive
    root, dest = tmp_path / "campaign", tmp_path / "out"
    path = finished(root)
    receipt = archive.pack(root, dest)
    path.rename(tmp_path / "kept")
    name = dest / "receipt.json"
    if damage == "receipt":
        name.write_text(json.dumps(dict(receipt, sha256="0"*64)))
    elif damage == "stream":
        (dest / "ledger.xz").write_bytes(b"damage")
    elif damage == "manifest":
        name.write_text(json.dumps(dict(receipt, bytes=True)))
    elif damage == "companion":
        next((root / "checkpoints").iterdir()).write_bytes(b"changed")
    elif damage == "other":
        root = tmp_path / "other"
        path = finished(root)
        path.rename(tmp_path / "second")
    elif damage == "sidecar":
        path.with_name(path.name+"-wal").touch()
    else:
        name.symlink_to(name.rename(tmp_path / "real"))
    with pytest.raises((ValueError, OSError, sqlite3.Error)):
        archive.restore(root, dest)
    assert not path.exists()


@pytest.mark.parametrize("damage", ["wal", "owed", "pending-target", "program", "changed-by-writer"])
def test_pack_rejects_unsettled_or_changing_inputs(tmp_path, monkeypatch, damage):
    from agenticdd.core import archive_stream, campaign_archive
    root, dest = tmp_path / "campaign", tmp_path / "archive"
    path = finished(root, **({"exact": {"owed": True}, "exact_timing": {}, "exact_final": "settled"}
                             if damage == "owed" else {}))
    if damage == "wal":
        with path.open("r+b") as f:
            f.seek(18)
            f.write(b"\x02\x02")
    elif damage == "pending-target":
        with runtime._connect(root, write=True) as db:
            db.execute("CREATE TABLE pending_targets(objkey TEXT)")
            db.execute("INSERT INTO pending_targets VALUES('unchecked')")
    elif damage == "program":
        (root / "programs").mkdir()
        (root / "programs" / ("a" * 64 + ".py")).write_text("different")
    elif damage == "changed-by-writer":
        original = archive_stream.compress

        def change(*args):
            receipt = original(*args)
            path.with_name(path.name + "-journal").touch()
            return receipt

        monkeypatch.setattr(archive_stream, "compress", change)
    with pytest.raises(ValueError):
        campaign_archive.pack(root, dest)
    assert not dest.exists()


def test_restore_never_replaces_a_concurrent_database(tmp_path, monkeypatch):
    from agenticdd.core import archive_stream, campaign_archive
    root, dest = tmp_path / "campaign", tmp_path / "archive"
    path = finished(root)
    campaign_archive.pack(root, dest)
    path.rename(tmp_path / "kept")
    original = archive_stream.restore

    def change(*args):
        original(*args)
        path.write_bytes(b"other writer")

    monkeypatch.setattr(archive_stream, "restore", change)
    with pytest.raises(FileExistsError):
        campaign_archive.restore(root, dest)
    assert path.read_bytes() == b"other writer"


def test_missing_selected_screen_checkpoint_blocks_pack(tmp_path):
    from agenticdd.core import campaign_archive
    root = tmp_path / "campaign"
    finished(root)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state["results"]["screen"] = dict(selected_checkpoint="a" * 64)
        runtime._save(db, state)
    with pytest.raises(ValueError, match="checkpoints"):
        campaign_archive.pack(root, tmp_path / "out")


@pytest.mark.parametrize("subdir", ["checkpoints", "marvin-reference", "agenticdd.sqlite3-wal", "alias",
                                    "programs", "source-roots"])
def test_pack_never_publishes_to_an_input_path(tmp_path, subdir):
    from agenticdd.core import campaign_archive
    root = tmp_path / "campaign"
    finished(root)
    if subdir == "alias":
        alias = tmp_path / "alias"
        alias.symlink_to(root / "fit-corpora")
        dest = alias / "new"
    elif subdir.endswith("-wal") or subdir in ("programs", "source-roots"):
        dest = root / subdir
    else:
        dest = root / subdir / "new"
    with pytest.raises(ValueError):
        campaign_archive.pack(root, dest)
    assert not dest.exists()


@pytest.mark.parametrize("stage,field,key,token", [
    ("acquire", "roots", "trace_sha256", "a" * 64),
    ("acquire", "program_runs", "program", "program:" + "a" * 12),
    ("fit", "selection_candidates", "checkpoint", "a" * 64),
    ("refit", "selection_candidates", "checkpoint", "a" * 64),
    ("screen", "small_probes", "checkpoint", "a" * 64),
])
def test_pack_requires_referenced_artifacts(tmp_path, stage, field, key, token):
    from agenticdd.core import campaign_archive
    root = tmp_path / "campaign"
    finished(root)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state["results"].setdefault(stage, {})[field] = [{key: token}]
        runtime._save(db, state)
    with pytest.raises(ValueError, match="missing"):
        campaign_archive.pack(root, tmp_path / "out")


@pytest.mark.parametrize("operation", ["pack", "restore"])
def test_death_immediately_after_publication_leaves_a_verifiable_copy(tmp_path, operation):
    import subprocess
    import sys
    from agenticdd.core import campaign_archive
    root, dest = tmp_path / "campaign", tmp_path / "archive"
    path = finished(root, compact=True)
    data = path.read_bytes()
    if operation == "restore":
        campaign_archive.pack(root, dest)
        path.rename(tmp_path / "original")
    code = """
import os, sys
from pathlib import Path
from agenticdd.core import archive_stream, campaign_archive
operation, root, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
visible = dest / "receipt.json" if operation == "pack" else root / "agenticdd.sqlite3"
sync = archive_stream.sync_directory
def stop(folder):
    if visible.exists():
        os._exit(47)
    sync(folder)
archive_stream.sync_directory = stop
getattr(campaign_archive, operation)(root, dest)
"""
    assert subprocess.run([sys.executable, "-c", code, operation, root, dest]).returncode == 47
    assert path.read_bytes() == data
    assert campaign_archive.verify(root, dest)["bytes"] == len(data)
    with pytest.raises(FileExistsError):
        getattr(campaign_archive, operation)(root, dest)


@pytest.mark.parametrize("summary", [None, {}, {"owed": None}, {"owed": 0}, {"owed": []}])
def test_final_timing_requires_explicit_settlement(tmp_path, summary):
    from agenticdd.core import campaign_archive
    root = tmp_path / "campaign"
    finished(root, exact_timing={}, exact_final="settled", exact=summary)
    with pytest.raises(ValueError, match="final"):
        campaign_archive.pack(root, tmp_path / "out")


def test_pack_detects_reserved_name_through_another_spelling_of_root(tmp_path):
    from agenticdd.core import campaign_archive
    root = tmp_path / "campaign"
    finished(root)
    alias = tmp_path / "CAMPAIGN"
    if not alias.exists():
        # A symlinked ancestor exercises the same restriction on case-sensitive disks.
        alias.symlink_to(root, target_is_directory=True)
    assert alias.samefile(root)
    dest = alias / "agenticdd.sqlite3-wal"
    with pytest.raises(ValueError):
        campaign_archive.pack(root, dest)
    assert not dest.exists()
