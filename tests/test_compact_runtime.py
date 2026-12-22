"""Protocol 6 creation, public tools and recovery with a compact ledger."""
import json
import sqlite3

import pytest

from agenticdd.contract import encoded
from agenticdd.core import deadline, ledger, profile, runtime
from agenticdd.marvin import designs, figures, tools
from test_core_host import brief
from test_compact_ledger import MODE, entry, put


def contract(**values):
    return dict(dict(brief(7), discovery_protocol=6, ledger_storage=MODE, target=99999), **values)


def create(root):
    runtime.create(root, contract(), development=True, mode="rehearsal")


def test_storage_is_optional_and_bound_to_signed_payload():
    c = contract()
    plain = {k:v for k,v in c.items() if k != "ledger_storage"}
    assert profile.validate_contract(c) == c
    assert profile.mathematical_payload(c) == profile.mathematical_payload(plain) | {"ledger_storage": MODE}
    assert profile.mathematical_payload(plain) == {k: plain[k] for k in profile.FIELDS}


@pytest.mark.parametrize("version", [2,3,4,5])
def test_storage_is_protocol_six_only(version):
    with pytest.raises(ValueError, match="ledger_storage requires protocol 6"):
        profile.validate_contract(contract(discovery_protocol=version))


@pytest.mark.parametrize("bad", [None, "", 1, True, "compact", {}, ["compact-v1"]])
def test_no_default_or_coercion_for_supplied_storage(bad):
    with pytest.raises(ValueError, match="ledger_storage"):
        profile.validate_contract(contract(ledger_storage=bad))


def test_report_and_unchanged_legacy_output(tmp_path):
    c = contract()
    del c["ledger_storage"]
    legacy = tmp_path / "old"
    runtime.create(legacy, c, development=True, mode="rehearsal")
    with runtime._connect(legacy) as db:
        state = runtime._read(db)
        assert "ledger_storage" not in state["contract"]
        before = runtime.floor_report(state)
        assert "ledger_storage" not in before
    create(tmp_path)
    with runtime._connect(tmp_path) as db:
        after = runtime.floor_report(runtime._read(db))
        assert after.pop("ledger_storage")["observed"] == MODE
        assert after == before


@pytest.mark.parametrize("edit", ["remove", "modify", "add"])
def test_a_changed_contract_cannot_reopen_for_writing(tmp_path, edit):
    c = contract()
    if edit == "add":
        del c["ledger_storage"]
    runtime.create(tmp_path, c, development=True)
    with sqlite3.connect(tmp_path / runtime.DATABASE) as db:
        state = runtime._read(db)
        if edit == "remove":
            del state["contract"]["ledger_storage"]
        else:
            state["contract"]["ledger_storage"] = MODE if edit == "add" else "other"
        db.execute("UPDATE session SET state=?", (encoded(state),))
    with pytest.raises(ValueError, match="storage"):
        with runtime._connect(tmp_path, write=True) as db:
            runtime._read(db)


def test_failed_moves_and_proposals_through_both_writers(tmp_path):
    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 10)
        raw = [[1 if i == j else -1 for i in range(7)] for j in range(7)]
        checked = runtime._verify_proposal(task, raw, 3, state)
        row = observe(raw, 3, stage="acquire", origin={"split":"train"}, preverified=checked)
        assert row["valid"]
        move = runtime._observer(db, state, task, "move_trial", "m", lambda: 10)
        bad = move([], 42, stage="move_trial", origin=dict(move_failure="failed", proposed_object=raw))
        verified = dict(row=dict(key="other", object={"x": 1}, score=3, valid=True), raw=[1], public={})
        designs._propose(db, state, verified, {"x":1}, "test", "manual")
        assert verified["public"]["staged"]
    with runtime._connect(tmp_path) as db:
        rows = [p for p, in db.execute("SELECT row_json FROM occurrences ORDER BY id")]
        assert rows[:2] == [encoded(row), encoded(bad)]
        assert json.loads(rows[2])["submitted"] == {"x": 1}
        assert db.execute("SELECT COUNT(*) FROM occurrence_packets").fetchone() == (3,)
        assert [i for i, _ in tools.public_rows(db, runtime._read(db))] == [1,3]


def test_interrupted_pilot_counts_and_charges_survive_without_decoding(tmp_path, monkeypatch):
    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        for i in range(3):
            put(db, entry(str(i), stage="pilot", raw_valid=(i != 1), sealed=(i == 2)))
    from agenticdd.core import occurrence_codec
    decoded = []
    unpack = occurrence_codec.unpack

    def track(*args, **kw):
        packet = unpack(*args, **kw)
        decoded.append(json.loads(packet)["key"])
        return packet

    monkeypatch.setattr(occurrence_codec, "unpack", track)
    deadline._settle(tmp_path, dict(revision=0, settings={}, action="pilot", invocation="one"), 3, 2, 4)
    # The final inspection reads the cached public best once. Counting reads no packets.
    assert decoded == ["0"]
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
        result = state["results"]["pilot"]
        assert (result["evaluations"], result["valid_objects"]) == (2,1)
        assert state["stop_reason"] == "hard_wall_deadline"
        assert db.execute("SELECT sum(wall),sum(cpu) FROM charges").fetchone() == (3,2)


def test_figure_projection_preserves_public_aggregates_without_sealed_decoding(tmp_path, monkeypatch):
    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        for i, stage in enumerate(["pilot","live","capture","capture","capture"]):
            put(db, entry(str(i), i, stage=stage, recipe="a/learned", sealed=i < 4,
                          origin=dict(arm="learned", attempt=1 if i == 3 else 0)))
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE sealed")
        def capture(folder, data, **kw):
            folder.mkdir()
            return data
        monkeypatch.setattr(figures, "write", capture)
        result = figures.generate(db, state)["bins"]
        assert result["chance"] == result["first"] == result["last"] == [{"score": -1}]
        assert result["capture"] == [{"score": 2}, {"score": 4}]
        assert [i for i, _ in tools.public_rows(db, state)] == [5]


def test_existing_dispatcher_runs_synthetic_capture_and_live_with_lineage(tmp_path, monkeypatch):
    import test_capture_admission
    from test_discrete_corruption_campaign import _campaign
    monkeypatch.setattr(test_capture_admission, "brief",
                        lambda *a: dict(brief(*a), ledger_storage=MODE, parent_selection="lineage-puct-v1"))
    _campaign(tmp_path, monkeypatch, "gate")
    for revision, (action, settings) in enumerate([
        ("screen", dict(radius=0.25)), ("recipe", {}), ("capture", {}),
        ("group_probe", {}), ("live", dict(iterations=2)), ("live", dict(iterations=1)),
    ]):
        summary = runtime.advance(tmp_path, action, settings, revision)
    assert summary["live_iterations"] == 3
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
        runtime._hydrate(db, state, "live")
        stored = state["results"]["live"]["_parent_state"]["representatives"]
        assert stored and set(state["_representatives"]) == set(stored)
        assert db.execute("SELECT count(*) FROM occurrence_packets WHERE stage='live'").fetchone()[0] > 0


def test_signature_for_plain_contract_cannot_authorize_storage(tmp_path, monkeypatch):
    import subprocess
    key = tmp_path / "key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key], check=True)
    allowed = tmp_path / "allowed"
    allowed.write_text("mathematician " + key.with_suffix(".pub").read_text())
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    c = contract()
    plain = {k:v for k,v in c.items() if k != "ledger_storage"}
    data = profile.mathematical_payload(plain)
    signed = subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", key, "-n", "agenticdd-problem-v6"],
                            input=encoded(data), check=True, capture_output=True)
    signature = signed.stdout.decode()
    profile.verify_signature(data, signature, version=6)
    with pytest.raises(ValueError, match="signature"):
        profile.verify_signature(profile.mathematical_payload(c), signature, version=6)


def test_partial_charges_and_pending_pilot_are_settled_once(tmp_path):
    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        before = db.execute("INSERT INTO charges VALUES('prior','source',7,5,0)").lastrowid
        state["pending"] = dict(action="pilot", settings={}, charge_rowid_before_action=before,
                                invocation_id="p")
        put(db, entry("a", stage="pilot"))
        db.execute("INSERT INTO charges VALUES('pilot','source',2,1,0)")
        runtime._save(db, state)
    for _ in range(2):
        deadline._settle(tmp_path, dict(revision=0, settings={}, action="pilot", invocation="p"), 3, 2, 4)
    with runtime._connect(tmp_path) as db:
        assert db.execute("SELECT wall,cpu FROM charges ORDER BY rowid").fetchall() == [(7,5),(2,1),(1,1)]
        assert db.execute("SELECT COUNT(*) FROM events").fetchone() == (1,)
        assert runtime._read(db)["pending"] is None


def test_public_target_is_atomic_even_if_the_independent_check_disagrees(tmp_path):
    runtime.create(tmp_path, contract(target=1), development=True, mode="qualification")
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        raw = [[1 if i == j else -1 for i in range(7)] for j in range(7)]
        checked = runtime._verify_proposal(task, raw, 0, state)
        result = {k:checked[-1][k] for k in ("key","valid","score")}
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 10,
                                    independent=lambda obj: dict(result, score=-1))
        with pytest.raises(ValueError, match="disagrees"):
            observe(raw, 0, stage="acquire", preverified=checked)
        for name in ("occurrences", "classes", "stage_best", "certificates"):
            assert db.execute("SELECT COUNT(*) FROM " + name).fetchone() == (0,)
        observe = runtime._observer(db, state, task, "acquire", "root", lambda: 10,
                                    independent=lambda obj: result)
        observe(raw, 0, stage="acquire", preverified=checked)
    assert runtime.inspect(tmp_path)["public_certificates"][0]["occurrence"] == 1
    assert tools.read_certificate(tmp_path, 0)["score"] == result["score"]


def test_extra_session_private_key_remains_excluded_from_public_tool(tmp_path):
    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        put(db, entry("overlap"))
        put(db, entry("visible"))
        state["results"]["acquire"] = {"holdout":[{"key":"overlap"}]}
        assert [row["key"] for _, row in tools.public_rows(db, state)] == ["visible"]


@pytest.mark.parametrize("both", [False, True])
def test_layout_mismatch_is_refused_before_any_legacy_repair(tmp_path, both):
    create(tmp_path)
    path = tmp_path / runtime.DATABASE
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE stage_best")
        db.execute("DROP TABLE occurrence_format")
        if both:
            db.execute("DROP TABLE occurrence_packets")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="storage"):
        with runtime._connect(tmp_path, write=True):
            pytest.fail("accepted damaged compact database")
    assert path.read_bytes() == before


def test_contract_edit_cannot_trigger_legacy_repairs(tmp_path):
    c = contract()
    del c["ledger_storage"]
    runtime.create(tmp_path, c, development=True)
    path = tmp_path / runtime.DATABASE
    with sqlite3.connect(path) as db:
        state = runtime._read(db)
        state["contract"]["ledger_storage"] = MODE
        runtime._save(db, state)
        db.execute("DROP TABLE stage_best")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="storage"):
        with runtime._connect(tmp_path, write=True) as db:
            runtime._read(db)
    assert path.read_bytes() == before


def test_public_buffer_uses_checked_short_rows_and_preserves_filters(tmp_path, monkeypatch):
    from agenticdd.core import occurrence_codec
    from test_occurrence_codec import _SearchProbe, acquisition

    create(tmp_path)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["results"]["acquire"] = {"holdout": [{"key": "session"}]}
        expected = []
        for key in ("first", "private", "session", "target", "certified", "last", "first"):
            row = acquisition() | dict(key=key, raw_key=key, sealed=key == "private",
                                       score=99999 if key == "target" else 3,
                                       origin={"split": "reference" if key == "private" else "train"})
            oid = put(db, row)
            if key == "certified":
                certified = oid
            if key == "last" or not expected:
                expected.append((oid, row))
        db.execute("INSERT INTO certificates(objkey,packet) VALUES('certified',x'00')")
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE sealed OR id=?", (certified,))
        expand = occurrence_codec._expand_short
        probes = []

        def observed(data, size):
            probe = _SearchProbe(data)
            probes.append(probe)
            return expand(probe, size)

        monkeypatch.setattr(occurrence_codec, "_expand_short", observed)
        assert list(tools.public_rows(db, state)) == expected
        assert len(probes) == 4
        assert all(not probe.passes for probe in probes)
        db.execute("UPDATE occurrence_packets SET packet=x'00' WHERE id=?", (expected[0][0],))
        with pytest.raises(sqlite3.DatabaseError):
            list(tools.public_rows(db, state))
