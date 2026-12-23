"""Public-tool behavior exercised against signed-row matrices and a real ledger."""

import json
from itertools import product

import pytest

from agenticdd.core import ledger, runtime
from test_core_host import brief


def campaign(tmp_path, *, timeout=None):
    contract = {**brief(2), "discovery_protocol": 6}
    contract["design_type"]["equivalence"] = "labelled"
    contract["target"] = 4
    contract["score"]["name"] = "determinant"
    if timeout is not None:
        contract["budget"]["mathematician_timeout_seconds"] = timeout
    runtime.create(tmp_path, contract, development=True, mode="qualification")
    return tmp_path


def matrices():
    for a, b, c, d in product((-1, 1), repeat=4):
        yield {"matrix": [[a, b], [c, d]]}


def add_rows(root, count, *, sealed=False):
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        rows = []
        for obj in list(matrices())[:count]:
            row = runtime._verification(task, obj, state)
            row.update(
                stage="acquire",
                recipe="NGOpt",
                sealed=sealed,
                origin={"split": "train"},
            )
            ledger.append(db, row)
            rows.append(row)
        return rows


def update(root, **values):
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state.update(values)
        runtime._save(db, state)


def test_evaluate_returns_nearest_public_distances_and_charges_one_verification(
    tmp_path,
):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    rows = add_rows(root, 3)
    tool = handlers(root)
    result = tool["evaluate_design"](
        object=rows[0]["object"], reason="Measure a repeated row."
    )
    assert result["valid"] and result["rewards"] == {"determinant": 0}
    assert result["rank"] == 3 and result["nearest"][0] == {
        "index": 1,
        "distance": 0.0,
        "reward": 0,
    }
    assert len(result["nearest"]) == 3 and result["cost_seconds"] > 0
    with runtime._connect(root) as db:
        assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0] == 3
        assert db.execute("SELECT stage,wall FROM charges").fetchall() == [
            ("evaluate_design", result["cost_seconds"])
        ]


def test_proposals_obey_same_cutoff_class_and_training_share(tmp_path):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    rows = add_rows(root, 9)
    update(
        root,
        phase="acquire",
        results={"acquire": {"elite_threshold": 2, "training": rows, "holdout": []}},
    )
    tool = handlers(root)

    def propose(i):
        return tool["propose_design"](
            object=list(matrices())[i], source="pattern", reason="Compare signs."
        )

    assert not propose(15)["added"]  # singular
    assert not propose(1)["added"]  # already in public optimizer corpus
    assert propose(11)["added"]  # determinant -2, one Marvin in ten
    assert not propose(13)["added"]  # would make two in eleven
    with runtime._connect(root) as db:
        data = runtime._read(db)["results"]["acquire"]
        assert len(data["training"]) == 10 and data["holdout"] == []
        assert data["training"][-1]["origin"] == "marvin"
        # Sub-threshold and cap-rejected proposals were observed by Marvin,
        # so future independent hidden runs must exclude their equivalence classes.
        task = runtime._task(runtime._read(db))
        seen = runtime._read(db)["marvin_submitted_keys"]
        assert {task.verify(list(matrices())[i])["key"] for i in (15, 13)} <= set(seen)
    update(root, phase="fit")
    before = runtime.inspect(root)["revision"]
    wrong_stage = propose(13)
    assert not wrong_stage["added"] and "stage" in wrong_stage["reason"]
    assert runtime.inspect(root)["revision"] == before


def test_public_buffer_excludes_target_and_sealed_designs_from_pages_and_nearest(
    tmp_path,
):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    rows = add_rows(root, 3)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state["contract"]["target"] = 2
        runtime._save(db, state)
        row = runtime._verification(runtime._task(state), list(matrices())[3], state)
        ledger.append(
            db, dict(row, stage="acquire", sealed=True, recipe="NGOpt", origin={})
        )
    tool = handlers(root)
    before = runtime.inspect(root)["revision"]
    page = tool["read_buffer"](sort="reward", offset=0, limit=20)
    assert [r["index"] for r in page["rows"]] == [1]
    assert page["rows"][0]["object"] == rows[0]["object"]
    assert runtime.inspect(root)["revision"] == before
    result = tool["evaluate_design"](
        object=rows[0]["object"], reason="Compare public neighbors."
    )
    assert [r["index"] for r in result["nearest"]] == [1] and result["rank"] == 1
    with pytest.raises(ValueError):
        tool["read_buffer"](limit=21)


def test_prior_design_is_staged_and_target_certificate_has_marvin_origin(tmp_path):
    from agenticdd.marvin.tools import handlers, public_certificate

    root = campaign(tmp_path)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state["contract"]["target"] = 2
        state["phase"] = "prior"
        runtime._save(db, state)
    tool = handlers(root)
    answer = tool["propose_design"](
        object=list(matrices())[1], reason="Known construction.", source="recalled"
    )
    assert answer["staged"] and not answer["added"]
    assert answer["certificate"]["attribution"] == "proposed by Marvin"
    assert tool["read_buffer"]()["rows"] == []
    with runtime._connect(root) as db:
        record = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        assert public_certificate(record)["origin"] == "marvin"
        assert (
            not record["novelty"]["in_prior"]
            and record["novelty"]["recalled_from_literature"]
        )
        assert not (
            {"key", "raw_object", "object", "witness"}
            & public_certificate(record).keys()
        )
        assert len(runtime._read(db)["marvin_candidates"]) == 1


def test_questions_resume_only_on_answer_or_contract_timeout(tmp_path):
    from agenticdd.marvin.tools import expire, handlers, steer

    root = campaign(tmp_path, timeout=30)
    tool = handlers(root)
    q = dict(
        question="Which family?",
        evidence="Two families fit.",
        default_if_no_answer="Use both.",
    )
    first = tool["ask_mathematician"](**q)
    assert first["paused"]
    assert not expire(root, now=first["deadline"] - 0.01)
    assert steer(root, "Keep the first.")["answer"] == "Keep the first."
    second = tool["ask_mathematician"](**q)
    assert expire(root, now=second["deadline"])["answer"] == "Use both."
    assert not expire(root, now=second["deadline"] + 1)
    records = tool["read_history"](stage="ask_mathematician")["rows"]
    assert [
        r["result"].get("default_applied") for r in records if "answer" in r["result"]
    ] == [False, True]


def test_waiver_cannot_be_approved_by_steering_or_applied_to_another_floor(tmp_path):
    from agenticdd.marvin.tools import approve_waiver, handlers, steer

    root = campaign(tmp_path)
    request = handlers(root)["request_waiver"]
    for forbidden in ("stage_order", "capture", "validity_min", "panel_draws"):
        with pytest.raises(ValueError):
            request(floor=forbidden, proposed_value=1, reason="Cost.")
    reply = request(floor="training_min", proposed_value=9500, reason="Verifier cost.")
    with pytest.raises(ValueError):
        steer(root, "Approved.")
    with runtime._connect(root) as db:
        state = runtime._read(db)
    with pytest.raises(ValueError):
        approve_waiver(state, {**reply["payload"], "bound": 9000})
    assert state["pause"]["kind"] == "waiver"


def test_ask_flow_measures_the_selected_checkpoint_without_verifying_or_spending(
    tmp_path, monkeypatch
):
    import torch

    from agenticdd.core import field
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    add_rows(root, 1)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        arch = field.architecture(
            task,
            dict(
                model="sequence_attention",
                width=256,
                depth=2,
                heads=8,
                batch_size=128,
                lr=0.0001,
                updates=10000,
            ),
        )
        model = field.make_field(arch, "cpu")
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
        key = field.store(root, field.pack(arch, model, model, opt))
        state["results"]["fit"] = {"checkpoint": key, "revision": 0}
        runtime._save(db, state)

    def forbid(*args):
        pytest.fail("ask_flow called the verifier")

    monkeypatch.setattr(runtime, "_verification", forbid)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = handlers(root)["ask_flow"](parent=1, radius=0.1)
    finally:
        torch.set_num_threads(threads)
    assert result["draws"] == 32 and result["kind"] == "categorical"
    assert len(result["rows"]) == 4 and result["checkpoint"] == key
    for site, data in enumerate(result["rows"]):
        assert data["site"] == site
        values = data["top_values"]
        assert len(values) == 2 and sum(x["probability"] for x in values) == 1
        assert data["change_probability"] == next(
            r["probability"] for r in values if r["value"] == 1
        )
    with runtime._connect(root) as db:
        assert runtime._read(db)["revision"] == 0
        assert not db.execute("SELECT COUNT(*) FROM charges").fetchone()[0]


@pytest.mark.parametrize(
    ("qualified", "flat", "bound", "registered"),
    [
        ("data_nevergrad.training_min", "training_min", 9500, 10000),
        ("fit.refit_passes", "refit_passes", 750, 1000),
    ],
)
def test_signed_operator_response_applies_only_the_requested_grouped_floor(
    tmp_path, monkeypatch, qualified, flat, bound, registered
):
    import subprocess
    from agenticdd.contract import encoded
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path / "campaign")
    key = tmp_path / "test_operator"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True
    )
    signers = tmp_path / "signers"
    signers.write_text("operator " + key.with_suffix(".pub").read_text())
    monkeypatch.setenv("AGENTICDD_OPERATOR_ALLOWED_SIGNERS", str(signers))
    request = handlers(root)["request_waiver"](
        floor=qualified, proposed_value=bound, reason="Review the verifier cost."
    )
    file = tmp_path / "waiver"
    file.write_bytes(encoded(request["payload"]))
    subprocess.run(
        [
            "ssh-keygen",
            "-Y",
            "sign",
            "-n",
            "agenticdd-operator-waiver-v6",
            "-f",
            str(key),
            str(file),
        ],
        capture_output=True,
        check=True,
    )
    sig = file.with_suffix(".sig").read_text()
    with pytest.raises(ValueError):
        runtime.waive(root, dict(request["payload"], bound=9200), sig, 1)
    runtime.waive(root, request["payload"], sig, 1)
    with runtime._connect(root) as db:
        state = runtime._read(db)
        assert state["pause"] is None
        assert state["profile"][flat] == bound
        assert state["registered_profile"][flat] == registered
        assert state["profile"]["elite_reference_min"] == 2000


@pytest.mark.parametrize("storage", [None, "compact-v1"])
@pytest.mark.parametrize("failure", ["worker_timeout", "supervisor_timeout", "replay_error"])
def test_proposal_replay_failure_settles_once_and_allows_retry(tmp_path, monkeypatch, storage, failure):
    import subprocess
    import tempfile
    from agenticdd.core import artifacts, deadline
    from agenticdd.marvin import designs
    from agenticdd.marvin.tools import read_certificate
    from test_certificate_eligibility import campaign as signed_rows
    from test_exact_campaign import MATRIX

    with signed_rows(tmp_path, storage=storage) as (db, state, _, _):
        state["phase"] = "prior"
        runtime._save(db, state)
    obj = {"matrix": MATRIX}

    def replay(*args):
        if failure == "replay_error":
            raise ValueError("replay refused")
        raise subprocess.TimeoutExpired("independent replay", 1)

    def supervise(packet, until, **kwargs):
        if failure == "supervisor_timeout":
            return True, 0
        # Exercise the actual worker's response encoding, including timeout-only replies.
        with tempfile.TemporaryFile() as notification:
            designs._worker(packet, notification.fileno())
        return False, 0

    error, reason = ((ValueError, "replay refused") if failure == "replay_error"
                     else (TimeoutError, "other bucket verification deadline reached"))
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "independent", replay)
        patch.setattr(deadline, "_supervise", supervise)
        with pytest.raises(error, match=reason):
            designs.propose_design(tmp_path, obj, "Check the pattern.", "pattern")
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
        assert state["pending"] is None and state["revision"] == 1
        assert not state.get("marvin_candidates") and not state.get("marvin_submitted_keys")
        assert not db.execute("SELECT 1 FROM occurrences").fetchone()
        assert not db.execute("SELECT 1 FROM certificates").fetchone()
        (wall,), = db.execute("SELECT wall FROM charges WHERE stage='propose_design'")
        (packet,), = db.execute("SELECT packet FROM events WHERE action='propose_design'")
        event = json.loads(packet)
        assert event["revision"] == 1 and event["result"]["reason"] == reason
        assert event["result"]["cost_seconds"] == wall > 0
    retry = designs.propose_design(tmp_path, obj, "Retry the same pattern.", "pattern")
    assert retry["staged"] and retry["certificate"]["score"] == 320
    assert read_certificate(tmp_path, 0)["independently_checked"]
    assert runtime.inspect(tmp_path)["public_certificate_count"] == 1


def test_charged_deadline_does_not_insert_or_leave_a_pending_proposal(tmp_path):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    update(root, phase="acquire")
    with runtime._connect(root, write=True) as db:
        # Simulate the preceding measured activity exhausting nearly all 72 s
        # of the signed 'other' bucket. Keep the final 0.1 ms for this request.
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)", ("codec", "native", 71.9999, 0, 0)
        )
    with pytest.raises(TimeoutError):
        handlers(root)["propose_design"](
            object=list(matrices())[1], source="pattern", reason="Near deadline."
        )
    with runtime._connect(root) as db:
        state = runtime._read(db)
        assert state["pending"] is None and state["revision"] == 1
        assert not db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
        assert (
            db.execute(
                "SELECT wall FROM charges WHERE stage='propose_design'"
            ).fetchone()[0]
            > 0
        )
    with pytest.raises(ValueError, match="budget"):
        handlers(root)["evaluate_design"](object=list(matrices())[1], reason="Retry.")


def test_continuous_flow_returns_paged_displacement_in_encoded_coordinates(tmp_path):
    import torch

    from agenticdd.core import field
    from agenticdd.marvin.tools import handlers

    c = {
        **brief(),
        "discovery_protocol": 6,
        "design_type": dict(
            name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling"
        ),
        "verifier": {"name": "unit-cube-grid-radius-v1"},
        "constraints": {},
    }
    runtime.create(tmp_path, c, development=True, mode="qualification")
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        arch = field.architecture(
            task,
            dict(
                model="set_attention",
                width=256,
                depth=2,
                heads=8,
                batch_size=128,
                lr=0.0001,
                updates=10000,
            ),
        )
        model = field.make_field(arch, "cpu")
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
        key = field.store(tmp_path, field.pack(arch, model, model, opt))
        state["results"]["fit"] = {"checkpoint": key, "revision": 0}
        runtime._save(db, state)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = handlers(tmp_path)["ask_flow"](
            parent={"centers_ticks": [[0, 0], [1, 1]]}, radius=0.5, limit=2
        )
    finally:
        torch.set_num_threads(threads)
    assert result["total"] == 4 and result["draws"] == 32 and result["next_offset"] == 2
    assert result["kind"] == "continuous"
    assert all(0 < r["spread"] and 0 < r["mean"] < 1 for r in result["rows"])


def test_operator_can_decline_a_waiver_without_changing_the_floor(tmp_path):
    from agenticdd.marvin.tools import handlers, steer

    root = campaign(tmp_path)
    handlers(root)["request_waiver"](
        floor="fit_passes", proposed_value=9000, reason="Cost."
    )
    reply = steer(root, "decline: keep the signed training floor")
    assert not reply["paused"] and not reply["approved"]
    with runtime._connect(root) as db:
        state = runtime._read(db)
        assert (
            not state["pause"]
            and not state["waivers"]
            and state["profile"]["fit_passes"] == 10000
        )


def test_read_certificate_proves_prior_independent_check_without_replaying_or_leaking(
    tmp_path, monkeypatch
):
    from agenticdd.core import artifacts
    from agenticdd.marvin.tools import read_certificate

    root = campaign(tmp_path)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        state["contract"]["target"] = 2
        runtime._save(db, state)
        task = runtime._task(state)
        obj = list(matrices())[1]
        observe = runtime._observer(db, state, task, "live", "recipe-id", lambda: 60)
        observe(
            task.encode(obj),
            0,
            stage="live",
            recipe="frozen",
            origin={"sampler": "categorical"},
        )

    def forbid(*args):
        pytest.fail("read_certificate called the verifier or checker")

    monkeypatch.setattr(runtime, "_verification", forbid)
    monkeypatch.setattr(artifacts, "independent", forbid)
    result = read_certificate(root, 0)
    assert result["score"] == 2 and result["independently_checked"]
    assert result["stage"] == "live" and not result["flowttd_result"]
    assert not (
        {"key", "object", "raw_object", "raw", "witness", "independent"} & result.keys()
    )
    with pytest.raises(ValueError):
        read_certificate(root, -1)


def test_interrupted_settlement_cannot_commit_design_without_its_charge_and_event(
    tmp_path, monkeypatch
):
    from agenticdd.marvin import designs

    root = campaign(tmp_path)
    update(root, phase="prior")

    def crash(*args, **kwargs):
        raise RuntimeError("interrupted during event settlement")

    monkeypatch.setattr(designs, "record", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        designs.propose_design(
            root, list(matrices())[1], "Test independent coordinates.", "pattern"
        )
    with runtime._connect(root) as db:
        assert db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM charges").fetchone()[0] == 0
        assert runtime._read(db)["pending"]["action"] == "propose_design"


def test_reference_uses_the_pinned_bytes_and_certificate_source_is_an_enum(tmp_path):
    from agenticdd.marvin.tools import read_reference, public_certificate

    root = campaign(tmp_path)
    assert "held-out" in read_reference(root, "B5")["text"]
    snapshot = root / "marvin-reference" / "FLOWTTD_REFERENCE.md"
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        read_reference(root, "B5")
    public = public_certificate(
        {
            "stage": "prior",
            "recipe": "import",
            "origin": {"source": "secret prior address"},
        }
    )
    assert "secret prior address" not in json.dumps(public)


def test_named_refit_floor_can_be_requested_without_changing_capture_or_defaults(
    tmp_path,
):
    from agenticdd.marvin.tools import handlers

    root = campaign(tmp_path)
    request = handlers(root)["request_waiver"]
    for floor in (
        "capture.panel_draws",
        "sampling.step_check.draws_min",
        "flow_model.width_default",
        "fit.batch_fraction_max",
        "data_nevergrad.elite_fraction",
        "flow_model.backend",
    ):
        with pytest.raises(ValueError):
            request(floor=floor, proposed_value=1, reason="Review the verifier cost.")
    reply = request(
        floor="fit.refit_passes", proposed_value=750, reason="Review the refit cost."
    )
    assert reply["payload"]["floor"] == "fit.refit_passes"
    with runtime._connect(root) as db:
        state = runtime._read(db)
        assert state["profile"]["refit_passes"] == 1000 and not state["waivers"]


def test_large_public_objects_are_reassembled_by_cursor_while_sealed_ids_remain_unaddressable(
    tmp_path,
):
    from agenticdd.marvin import prompt
    from agenticdd.marvin.tools import read_buffer

    contract = {
        **brief(),
        "discovery_protocol": 6,
        "design_type": dict(
            name="unit-cube-packing", count=128, dimension=3, equivalence="relabeling"
        ),
        "verifier": {"name": "unit-cube-grid-radius-v1"},
        "constraints": {},
    }
    runtime.create(tmp_path, contract, development=True, mode="qualification")
    public = {
        "centers_ticks": [
            [0, 100000000 + 17383 * i, 187452000 + 12347 * i] for i in range(128)
        ]
    }
    private = {"centers_ticks": [[0, 182735923, 111111119] for i in range(128)]}
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        for obj, sealed in ((public, False), (private, True)):
            row = runtime._verification(task, obj, state)
            assert row["valid"]
            ledger.append(
                db, dict(row, stage="acquire", origin={}, recipe="NGOpt", sealed=sealed)
            )
    parts = []
    cursor = None
    while True:
        page = read_buffer(tmp_path, detail_cursor=cursor)
        assert (
            prompt.tokens(json.dumps(page, separators=(",", ":"), ensure_ascii=False))
            <= 2000
        )
        parts.append(page["rows"][0]["json_fragment"])
        cursor = page["next_detail_cursor"]
        if cursor is None:
            break
        assert cursor["character"] == sum(map(len, parts))
    assert len(parts) > 1 and json.loads("".join(parts))["object"] == public
    with pytest.raises(ValueError):
        read_buffer(tmp_path, detail_cursor={"index": 2, "character": 0})


def test_direct_target_proposal_publishes_the_terminal_report_artifacts(tmp_path):
    from agenticdd.marvin import figures
    from agenticdd.marvin.tools import handlers

    contract = {**brief(2), "discovery_protocol": 6, "target": 2}
    runtime.create(tmp_path, contract, development=True, mode="discovery")
    answer = handlers(tmp_path)["propose_design"](
        object=list(matrices())[1], source="pattern", reason="Change one sign."
    )
    assert answer["certificate"]["origin"] == "marvin"
    with runtime._connect(tmp_path) as db:
        state = runtime._read(db)
        assert state["phase"] == "target_reached"
        directory = tmp_path / state["report_figures"]["directory"]
        for name in figures.NAMES:
            assert all(
                (directory / f"{name}.{ext}").is_file() for ext in ("csv", "png", "pdf")
            )


def test_exhaustive_certificates_are_attributed_to_the_host_data_stage():
    from agenticdd.marvin.tools import public_certificate

    summary = public_certificate(
        {"stage": "enumerate", "recipe": "exact", "origin": {}}
    )
    assert (summary["stage"], summary["origin"], summary["flowttd_result"]) == (
        "enumerate",
        "optimizer",
        False,
    )


def test_reference_import_requires_a_qualified_stop_and_intact_archived_policy(
    tmp_path,
):
    from scripts.build_reference import import_completed

    root = campaign(tmp_path)
    update(root, phase="enumerated", stop_reason="exact_enumeration")
    with pytest.raises(ValueError, match="qualification"):
        import_completed(root)
    update(
        root,
        phase="qualified",
        stop_reason="capture_and_live_minimum",
        live_iterations=10000,
    )
    with pytest.raises(ValueError, match="capture"):
        import_completed(root)
    pinned = root / "marvin-reference" / "floors.json"
    pinned.write_bytes(pinned.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        import_completed(root)
