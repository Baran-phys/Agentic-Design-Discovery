"""Independent checks of the protocol-six marvin's public transport and visibility."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from agenticdd.__main__ import main
from test_core_host import brief


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TOOLS = {
    "inspect_discovery",
    "read_yields",
    "preview_discovery",
    "advance_discovery",
    "suggest_discovery_recipe",
    "read_certificate",
    "read_buffer",
    "read_history",
    "read_reference",
    "read_problem",
    "analyze",
    "evaluate_design",
    "propose_design",
    "ask_flow",
    "ask_mathematician",
    "request_waiver",
}


def cli(capsys, *args):
    main([str(a) for a in args])
    return json.loads(capsys.readouterr().out)


def campaign(tmp_path, capsys, *, order=7, target=48, contract_overrides=None):
    root = tmp_path / "campaign"
    contract = {**brief(order), "discovery_protocol": 6, "target": target}
    if contract_overrides:
        contract.update(contract_overrides)
    config = tmp_path / "brief.json"
    config.write_text(json.dumps(contract))
    cli(
        capsys,
        "create",
        root,
        "--contract",
        config,
        "--qualification",
        "--model",
        "external-qa",
        "--development",
    )
    return root


def exchange(root, capsys, calls):
    request = cli(capsys, "request", root)
    packet = root.parent / "reply.json"
    packet.write_text(
        json.dumps(
            dict(
                request_id=request["request_id"],
                response=dict(
                    content="",
                    tool_calls=[
                        dict(
                            name=name, id=f"test-{request['step']}-{i}", arguments=args
                        )
                        for i, (name, args) in enumerate(calls)
                    ],
                ),
            )
        )
    )
    cli(capsys, "respond", root, packet)
    reply = cli(capsys, "request", root)
    return {
        msg["tool_name"]: msg["content"]
        for msg in reply["messages"]
        if msg.get("role") == "tool"
        and msg["tool_call_id"].startswith(f"test-{request['step']}-")
    }


def test_first_request_exposes_reference_registry_and_actual_stage_section(
    tmp_path, capsys
):
    root = campaign(tmp_path, capsys)
    packet = cli(capsys, "request", root)
    names = {tool["name"] for tool in packet["tools"]}
    assert names == REQUIRED_TOOLS
    assert "# Part A" in packet["system"] and "# Part B" not in packet["system"]
    a1 = packet["system"].split("## A1.", 1)[1].split("## A2.", 1)[0]
    for name in names:
        assert re.search(r"\b" + name + r"\b", a1)
    initial = cli(capsys, "discovery", "inspect", root)
    opening = "\n".join(
        msg["content"] for msg in packet["messages"] if msg["role"] == "user"
    )
    stage_heading = {"pilot": "## B2. pilot", "prior": "## B10."}[initial["phase"]]
    assert stage_heading in opening
    assert "## B17. Report figures" not in packet["system"]
    # The actual submitted unknown call must tell Marvin how to recover.
    result = exchange(root, capsys, [("unknown_fixture_tool", {})])[
        "unknown_fixture_tool"
    ]
    assert "unknown" in result.lower()
    assert all(name in result for name in names)
    assert cli(capsys, "discovery", "inspect", root)["revision"] == initial["revision"]


def test_free_reads_and_untrained_flow_never_verify_or_charge(
    tmp_path, capsys, monkeypatch
):
    from agenticdd.core import runtime

    root = campaign(tmp_path, capsys)
    initial = cli(capsys, "discovery", "inspect", root)
    verifications = []

    def no_verification(*args, **kwargs):
        verifications.append(True)
        raise AssertionError("free read attempted to invoke verifier")

    monkeypatch.setattr(runtime, "_verification", no_verification)
    results = exchange(
        root,
        capsys,
        [
            ("read_reference", dict(section="B5")),
            ("read_buffer", dict(sort="reward", origin=None, offset=0, limit=20)),
            ("read_history", dict(stage="report", offset=0, limit=10)),
            ("read_yields", {}),
            (
                "ask_flow",
                dict(parent={"matrix": [[1] * 7 for _ in range(7)]}, radius=0.1),
            ),
        ],
    )
    assert "held-out" in results["read_reference"].lower()
    for tool in ("read_reference", "read_buffer", "read_history", "read_yields"):
        assert "error" not in json.loads(results[tool]), (tool, results[tool])
    assert "unknown tool" not in results["ask_flow"].lower()
    assert not verifications
    final = cli(capsys, "discovery", "inspect", root)
    assert (final["revision"], final["draws"]) == (
        initial["revision"],
        initial["draws"],
    )
    assert (
        final["measured_seconds"]["actions_wall"]
        == initial["measured_seconds"]["actions_wall"]
    )


def test_no_live_before_capture_even_via_direct_operator_cli(tmp_path, capsys):
    root = campaign(tmp_path, capsys)
    initial = cli(capsys, "discovery", "inspect", root)
    for iterations in (1, 501):
        with pytest.raises(ValueError):
            cli(
                capsys,
                "discovery",
                "step",
                root,
                "live",
                "--revision",
                initial["revision"],
                "--settings",
                json.dumps({"iterations": iterations}),
            )
    final = cli(capsys, "discovery", "inspect", root)
    assert final["revision"] == initial["revision"] and not final["draws"]


def test_generated_reference_rebuild_is_byte_identical():
    builder = ROOT / "scripts" / "build_reference.py"
    assert builder.is_file(), "missing fixture-driven reference generator"
    refs = [
        *ROOT.glob("src/**/FLOWTTD_REFERENCE.md"),
        *ROOT.glob("docs/**/FLOWTTD_REFERENCE.md"),
    ]
    assert refs, "missing registered marvin reference"
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in refs}
    result = subprocess.run(
        [sys.executable, str(builder), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (result.stderr + result.stdout)[-5000:]
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in refs} == before


def test_evaluation_verifies_the_supplied_object_without_admitting_or_repairing_it(
    tmp_path, capsys
):
    root = campaign(tmp_path, capsys)
    empty = cli(capsys, "discovery", "inspect", root)
    valid = {"matrix": [[1] * 7 for _ in range(7)]}
    result = json.loads(
        exchange(
            root,
            capsys,
            [("evaluate_design", dict(object=valid, reason="test rank deficiency"))],
        )["evaluate_design"]
    )
    assert {
        "valid",
        "rewards",
        "class_key",
        "rank",
        "nearest",
        "cost_seconds",
    } <= result.keys()
    assert result["valid"] is True
    assert list(result["rewards"].values()) == [0]
    assert result["nearest"] == []
    assert result["cost_seconds"] > 0
    invalid = {"matrix": [[0] * 7 for _ in range(7)]}
    result = json.loads(
        exchange(
            root,
            capsys,
            [
                (
                    "evaluate_design",
                    dict(object=invalid, reason="test hard sign constraint"),
                )
            ],
        )["evaluate_design"]
    )
    assert result["valid"] is False
    assert result["nearest"] == []
    final = cli(capsys, "discovery", "inspect", root)
    assert final["public_certificate_count"] == empty["public_certificate_count"] == 0
    assert (
        final["measured_seconds"]["actions_wall"]
        > empty["measured_seconds"]["actions_wall"]
    )
    with runtime_db(root, write=True) as db:
        assert db.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0
        stage, recipe = db.execute(
            "SELECT stage,recipe FROM charges WHERE wall>0 LIMIT 1"
        ).fetchone()
        # Exhaust the 2% 'other' allowance using the real action's charge stream.
        # The 3,600-second campaign still has abundant wall time in all other buckets.
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)", (stage, recipe, 72.0, 0.0, 0.0)
        )
    rejected = exchange(
        root,
        capsys,
        [
            (
                "evaluate_design",
                dict(object=valid, reason="Try again after the other budget runs out"),
            )
        ],
    )["evaluate_design"]
    assert any(
        word in rejected.lower()
        for word in ("budget", "afford", "exhaust", "allowance")
    )
    with runtime_db(root) as db:
        assert db.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0


def runtime_db(root, write=False):
    from agenticdd.core import runtime

    return runtime._connect(root, write=write)


def test_read_buffer_hides_witness_and_sealed_class_after_duplicate(
    tmp_path, capsys, monkeypatch
):
    from agenticdd.core import artifacts, runtime

    root = campaign(tmp_path, capsys, order=3, target=4)
    public = {"matrix": [[1, 1, 1]] * 3}
    sealed = {"matrix": [[1, 1, -1]] * 3}
    witness = {"matrix": [[1, 1, 1], [1, -1, 1], [-1, 1, 1]]}
    # Use the actual registered adapter and observer. Completing expensive stages is unrelated
    # to whether the tool discloses a private class when an eligible occurrence repeats it.
    with runtime_db(root, write=True) as db:
        state = runtime._read(db)
        task = artifacts.resolve(state["contract"])
        observe = runtime._observer(db, state, task, "acquire", "Nevergrad", lambda: 60)
        rows = [
            observe(
                task.encode(obj), i, stage="pilot", origin={"run": i}, sealed=is_sealed
            )
            for i, (obj, is_sealed) in enumerate(
                [(public, False), (sealed, True), (sealed, False), (witness, False)]
            )
        ]
        assert [r["score"] for r in rows] == [0, 0, 0, 4]
        assert rows[2]["sealed"]
        assert db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 1
    initial = cli(capsys, "discovery", "inspect", root)
    reply = exchange(
        root, capsys, [("read_buffer", dict(sort="reward", offset=0, limit=20))]
    )["read_buffer"]
    assert rows[0]["key"] in reply
    assert rows[1]["key"] not in reply
    assert rows[3]["key"] not in reply
    compact_reply = json.dumps(json.loads(reply), separators=(",", ":"))
    for private_object in (sealed, witness):
        assert json.dumps(private_object, separators=(",", ":")) not in compact_reply
    # The independent check was bought at certification. Reading its receipt must be free.
    checked_again = []

    def forbid_verification(*args, **kwargs):
        checked_again.append(True)
        raise AssertionError("Reading the certificate re-executed the verifier")

    monkeypatch.setattr(runtime, "_verification", forbid_verification)
    monkeypatch.setattr(artifacts, "independent", forbid_verification)
    cert = exchange(root, capsys, [("read_certificate", {"index": 0})])[
        "read_certificate"
    ]
    assert not checked_again
    assert json.loads(cert)["verified"]
    assert rows[3]["key"] not in cert
    assert cli(capsys, "discovery", "inspect", root)["revision"] == initial["revision"]


def test_mathematician_question_pauses_spending_until_operator_steers(tmp_path, capsys):
    root = campaign(tmp_path, capsys)
    initial = cli(capsys, "discovery", "inspect", root)
    next_action = initial["actions"][0]
    req = cli(capsys, "request", root)
    args = dict(
        question="Should the budget be kept?",
        evidence="No verification has been purchased.",
        default_if_no_answer="Retain the signed budget",
    )
    reply = tmp_path / "question.json"
    reply.write_text(
        json.dumps(
            dict(
                request_id=req["request_id"],
                response=dict(
                    content="",
                    tool_calls=[
                        dict(id="hold", name="ask_mathematician", arguments=args),
                    ],
                ),
            )
        )
    )
    cli(capsys, "respond", root, reply)
    snapshot = cli(capsys, "discovery", "inspect", root)
    assert not snapshot["draws"]
    with pytest.raises((ValueError, RuntimeError)):
        cli(
            capsys,
            "discovery",
            "step",
            root,
            next_action,
            "--revision",
            snapshot["revision"],
        )
    cli(capsys, "steer", root, "Keep the signed budget as proposed.")
    request = cli(capsys, "request", root)
    assert "Keep the signed budget as proposed." in json.dumps(request["messages"])
    assert next_action in cli(capsys, "discovery", "inspect", root)["actions"]


def test_ledger_seals_exact_prompt_resource_bytes_and_tokenizer(tmp_path, capsys):
    from agenticdd.marvin.prompt import tokens
    from agenticdd.core import runtime

    root = campaign(tmp_path, capsys)
    directory = ROOT / "src/agenticdd/marvin"
    with runtime_db(root) as db:
        data = runtime._read(db)
    state_json = json.dumps(data)
    for name in ("MARVIN.md", "FLOWTTD_REFERENCE.md", "floors.json"):
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() in state_json
    reference = (directory / "FLOWTTD_REFERENCE.md").read_text()
    part = reference[
        reference.index("# Part A (") : reference.index("# Part B (")
    ].strip()
    prompt = (directory / "MARVIN.md").read_text().rstrip() + "\n\n" + part
    count = tokens(prompt)
    assert 0 < count <= 4000
    assert prompt in cli(capsys, "request", root)["system"]
    assert "cl100k_base" in state_json


def test_large_error_still_fits_one_tool_message_and_enables_recovery(tmp_path, capsys):
    from agenticdd.marvin.prompt import tokens

    root = campaign(tmp_path, capsys)
    # Rare characters are expensive for the actual protocol tokenizer. Escaping the input into
    # an error string can breach the cap even if every successful response is bounded.
    bad = "unknown_" + "\U0002000b" * 2400
    assert tokens(bad) > 2000
    content = exchange(root, capsys, [(bad, {})])[bad]
    assert tokens(content) <= 2000
    assert all(name in content for name in REQUIRED_TOOLS)


def test_stage_turn_limit_counts_research_turns_across_reopened_clients(
    tmp_path, capsys
):
    root = campaign(tmp_path, capsys)
    initial = cli(capsys, "discovery", "inspect", root)
    # Forty successful, free calls leave the mathematical stage exactly as it was. Opening
    # each request through the CLI exercises the persisted counter across client invocations.
    replies = 0
    for i in range(41):
        try:
            request = cli(capsys, "request", root)
        except (ValueError, RuntimeError) as exc:
            if i != 40:
                raise
            assert (
                "limit" in str(exc).lower()
                or "turn" in str(exc).lower()
                or "stage" in str(exc).lower()
            )
            break
        if not request.get("tools"):
            assert i == 40
            break
        packet = root.parent / "turn.json"
        packet.write_text(
            json.dumps(
                dict(
                    request_id=request["request_id"],
                    response=dict(
                        content="",
                        tool_calls=[
                            dict(id=f"look-{i}", name="read_yields", arguments={}),
                        ],
                    ),
                )
            )
        )
        cli(capsys, "respond", root, packet)
        replies += 1
    assert replies == 40, (
        "Marvin received another research turn in the same stage"
    )
    current = cli(capsys, "discovery", "inspect", root)
    assert current["draws"] == initial["draws"] == 0


def test_boosting_figure_accepts_marvin_origin_and_keeps_all_elite_counts(tmp_path):
    import csv
    from agenticdd.marvin import figures

    # Marvin's staged training rows carry a string origin in the real elite splitter.
    elite = [
        dict(score=i % 2, root=i // 10, origin={"root": i // 10}) for i in range(90)
    ]
    elite += [dict(score=1, root="marvin", origin="marvin") for _ in range(10)]
    last = [{"score": 1}] * 10
    figures.write(
        tmp_path, {"training_elite": elite, "last": last}, target=4, best=None
    )
    with (tmp_path / "boosting.csv").open() as table:
        bins = [row for row in csv.DictReader(table) if row["series"] == "last"]
    assert sum(int(row["reference_count"]) for row in bins) == len(elite)
    assert sum(int(row["sample_count"]) for row in bins) == len(last)


@pytest.mark.parametrize("scale", [1, 3])
def test_capture_csv_preserves_the_settled_decision_bins_and_run_bootstrap(
    tmp_path, capsys, scale
):
    import csv
    from fractions import Fraction
    from agenticdd.core import runtime
    from agenticdd.marvin import figures, numeric_capture

    root = campaign(tmp_path, capsys)
    rewards = [str(Fraction(i, scale)) for i in range(4)]
    with runtime_db(root, write=True) as db:
        state = runtime._read(db)
        p = state["profile"]
        # Correlation within run makes the settled bootstrap error sensitive to its seed and resampling law.
        reference = [
            {"root": i // 100, "score": rewards[(i // 100) % 4]}
            for i in range(p["elite_reference_min"])
        ]
        samples = [
            {"score": rewards[i % 4], "valid": True, "key": str(i), "group": i}
            for i in range(p["panel_draws"])
        ]
        for row in samples[:12]:
            row["score"] = rewards[3]
        actual = numeric_capture.decide(reference, samples, set(), p, seed=619)
        assert actual["complete"] and len(actual["bin_pulls"]) == 4
        assert all(row["reference_sigma"] > 0 for row in actual["bin_pulls"])
        assert any(abs(row["pull"]) > 0 for row in actual["bin_pulls"])
        state["capture_attempts"] = 1
        state["results"]["acquire"] = {"elite_reference": reference}
        state["results"]["capture"] = actual
        runtime._save(db, state)
        db.executemany(
            "INSERT INTO occurrences(stage,recipe,sealed,admitted,score,row_json) VALUES('capture','capture/learned',0,1,?,?)",
            [
                (
                    float(Fraction(r["score"])),
                    json.dumps({**r, "origin": {"arm": "learned", "attempt": 1}}),
                )
                for r in samples
            ],
        )
    location = figures.ensure(root)["directory"]
    with (root / location / "capture.csv").open() as source:
        plotted = list(csv.DictReader(source))
    assert len(plotted) == len(actual["bin_pulls"])
    for row, settled in zip(plotted, actual["bin_pulls"]):
        assert {k: row[k] for k in settled} == {k: str(v) for k, v in settled.items()}
    response = exchange(
        root, capsys, [("read_history", dict(stage="report", offset=0, limit=4))]
    )
    packet = json.loads(response["read_history"])
    assert "error" not in packet, packet
    for row, settled in zip(packet["rows"], actual["bin_pulls"], strict=True):
        assert {k: row[k] for k in settled} == settled


def test_a_group_probe_at_a_different_radius_cannot_authorize_live_at_that_radius(
    tmp_path, capsys
):
    from agenticdd.core import runtime

    root = campaign(tmp_path, capsys)
    committed = dict(radius=0.1, steps=64, sampler="categorical", constraints={})
    with runtime_db(root, write=True) as db:
        state = runtime._read(db)
        state.update(
            phase="live",
            launch_recipe=committed,
            frozen_recipe=committed,
            post_opened=True,
        )
        state["results"].update(
            fit=dict(checkpoint="a" * 64, revision=1),
            screen=dict(
                selected_checkpoint="a" * 64,
                probe_radius=0.1,
                sampler={k: v for k, v in committed.items() if k != "radius"},
            ),
            capture=dict(passed=True, launch_digest="captured-at-radius-0.1"),
            group_probe=dict(
                passed=True, settings=dict(radius=0.65, groups=16, children=8)
            ),
        )
        runtime._save(db, state)
    info = cli(capsys, "discovery", "inspect", root)
    for overrides in ({}, {"radius": 0.65}):
        try:
            decision = cli(
                capsys,
                "discovery",
                "preview",
                root,
                "live",
                "--revision",
                info["revision"],
                "--settings",
                json.dumps(overrides),
            )
        except ValueError as exc:
            assert any(
                word in str(exc).lower()
                for word in ("probe", "recipe", "radius", "capture")
            ), str(exc)
        else:
            assert decision["settings"]["radius"] == committed["radius"], (
                "probe changed the effective launch radius"
            )
    current = cli(capsys, "discovery", "inspect", root)
    assert (
        current["revision"] == info["revision"]
        and current["launch_recipe"] == committed
    )


@pytest.mark.parametrize("kind", ["categorical", "midpoint", "pcfm"])
def test_real_posttraining_kernel_runs_paid_blocks_with_only_committed_children(
    tmp_path, capsys, kind
):
    """Unit-test the post-capture entry state. This fixture makes no claim to a production fit or capture."""
    from agenticdd.core.cli import handlers
    from scripts.fixtures.protocol6_live_demo import prepare_admitted

    modifications = {}
    if kind in ("midpoint", "pcfm"):
        modifications = dict(
            design_type=dict(
                name="unit-cube-packing", count=2, dimension=2, equivalence="relabeling"
            ),
            constraints={"min_radius_ticks": 0},
            verifier={"name": "unit-cube-grid-radius-v1"},
            score=dict(direction="maximize", bounds=[-1, 500000000], invalid=-1),
            target=500000000,
        )
    root = campaign(tmp_path, capsys, order=2, contract_overrides=modifications)
    key, recipe = prepare_admitted(root, sampler=kind)
    marvin = handlers(root)

    def advance(action, settings, revision):
        reply = marvin["advance_discovery"](
            action=action, settings=settings, expected_revision=revision
        )
        current = cli(capsys, "discovery", "inspect", root)
        assert current["revision"] == reply["revision"]
        return current

    probe = advance("group_probe", {}, 0)
    assert probe["phase"] == "live", probe["results"]["group_probe"]
    before = probe["revision"]
    with pytest.raises(ValueError, match=r"500"):
        advance("live", {"iterations": 501}, before)
    block = advance("live", {"iterations": 1}, before)
    assert block["live_iterations"] == 1 and block["results"]["live"]["updates"] == 1
    assert block["frozen_recipe"] == block["launch_recipe"] == recipe
    expected = 16 * 8
    with runtime_db(root) as db:
        records = [
            json.loads(p)
            for (p,) in db.execute(
                "SELECT row_json FROM occurrences WHERE stage='live'"
            )
        ]
        iterations = [
            json.loads(p)
            for (p,) in db.execute("SELECT packet FROM iterations WHERE stage='live'")
        ]
    assert len(records) == expected and len(iterations) == 1
    assert all(
        r["origin"]["radius"] == 0.1 and r["origin"]["steps"] == 64 for r in records
    )
    if kind == "pcfm":
        assert all(r["origin"]["pre_repair_constraint_residual"] for r in records)
    assert iterations[0]["applied"] and iterations[0]["groups"] == 16
    assert (
        iterations[0]["informative_groups"] > 0
        and iterations[0]["relative_weight_change"] > 0
    )
    assert block["results"]["live"]["checkpoint"] != key
    assert (root / block["report_figures"]["directory"] / "boosting.pdf").is_file()
    if kind == "categorical":
        marvin["ask_mathematician"](
            question="Continue?", evidence="One live block completed.", default_if_no_answer="Continue."
        )
        paused = marvin["inspect_discovery"]()
        assert paused["pause"] and "report_warning" not in paused
        cli(capsys, "steer", root, "Continue.")
        resumed = cli(capsys, "discovery", "inspect", root)
        assert resumed["revision"] == block["revision"] + 2
        assert resumed["report_figures"] is None and "report_warning" not in resumed
        assert not marvin["read_history"](stage="report")["rows"]
        again = advance("live", {"iterations": 1}, resumed["revision"])
        assert again["report_figures"]["revision"] == again["revision"]
        assert again["live_iterations"] == 2
        assert (
            again["results"]["live"]["checkpoint"]
            != block["results"]["live"]["checkpoint"]
        )
        assert (
            again["report_figures"]["directory"] != block["report_figures"]["directory"]
        )
        assert (root / again["report_figures"]["directory"] / "boosting.csv").is_file()
        with runtime_db(root) as db:
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM occurrences WHERE stage='live'"
                ).fetchone()[0]
                == 256
            )
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM iterations WHERE stage='live'"
                ).fetchone()[0]
                == 2
            )


def test_real_fit_on_ten_thousand_rows_cannot_admit_an_interrupted_model(tmp_path):
    """Exercise the fit worker through a budget boundary while preserving its full horizon."""
    from itertools import permutations
    from agenticdd.core import artifacts, flow
    from agenticdd.core.profile import floor_profile

    contract = {**brief(5), "discovery_protocol": 6}
    contract["design_type"]["equivalence"] = "labelled"
    task = artifacts.resolve(contract)
    # The matrix with -1 on the diagonal and 1 elsewhere has eigenvalues 3,-2,-2,-2,-2.
    # Row permutations and row/column sign flips preserve |det|=48. Verify every labelled
    # object used in the fit, with disjoint keys and root labels for the three source splits.
    rows = []
    for perm in permutations(range(5)):
        for mask in range(512):
            mat = [
                [
                    (-1 if j == perm[i] else 1)
                    * (-1 if mask & (1 << i) else 1)
                    * (-1 if mask & (1 << (5 + j)) else 1)
                    for j in range(5)
                ]
                for i in range(5)
            ]
            row = task.verify({"matrix": mat})
            assert row["valid"] and row["score"] == 48
            rows.append(row)
        if len(rows) >= 13000:
            break
    rows = rows[:13000]
    assert len({r["key"] for r in rows}) == 13000
    for i, r in enumerate(rows):
        r["root"] = ("train" if i < 10000 else "val" if i < 11000 else "ref") + str(
            i % 20
        )
    data = dict(
        training=rows[:10000],
        holdout=rows[10000:11000],
        elite_reference=rows[11000:],
        elite_threshold=48,
    )
    state = dict(
        root=str(tmp_path),
        contract=contract,
        profile=floor_profile(6),
        results={"acquire": data},
        seed=608,
        revision=1,
        device="cpu",
    )
    cfg = flow.defaults("fit", state, task)
    assert cfg["updates"] * cfg["batch_size"] >= 10000 * 10000
    # Enforce an interruption after two actual gradient updates. The worker must report its
    # exact expenditure and withhold admission, even though its data/model/plan meet the floors.
    checks = iter((1, 1, 1, 0))
    result = flow.execute("fit", state, task, cfg, None, lambda: next(checks, 0))
    assert not result["complete"] and result["checkpoint"] is None
    assert (
        result["updates"] == 2 and result["examples_processed"] == 2 * cfg["batch_size"]
    )
    assert result["training_rows"] == 10000 and result["validation_roots"] == 20
    assert (
        result["architecture"]["backend"] == "transformer"
        and result["selection_candidates"] == []
    )


def test_all_eligible_checkpoints_finish_radius_sweep_before_any_small_probe(
    tmp_path, monkeypatch
):
    from agenticdd.core import artifacts, flow
    from agenticdd.core.profile import floor_profile
    from agenticdd.marvin import numeric_sampling

    contract = {**brief(5), "discovery_protocol": 6}
    task = artifacts.resolve(contract)
    state = dict(
        root=tmp_path,
        device="cpu",
        invalid_reward=-1,
        contract=contract,
        profile=floor_profile(6),
        results={
            "fit": dict(
                complete=True,
                checkpoint="w1",
                selection_candidates=[{"checkpoint": "w1"}, {"checkpoint": "w2"}],
            )
        },
    )
    cfg = flow.defaults("screen", state, task)
    order = []

    def cell(
        policy,
        task,
        blob,
        sampler,
        parents,
        radius,
        children,
        known,
        seed,
        observe,
        remaining,
        key,
    ):
        order.append(("sweep", key, radius))
        return {
            "checkpoint": key,
            "radius": radius,
            "arms": {
                arm: {"novel_best_child_at_least_parent": 0.5}
                for arm in ("learned", "zero_field", "random_edit")
            },
        }

    def probe(*args):
        order.append(("probe", args[-2], None))
        return dict(activity_fraction=1, paired_mean_gain=1)

    monkeypatch.setattr(
        numeric_sampling,
        "fitted_rows",
        lambda state: [{"key": str(i)} for i in range(cfg["parents"])],
    )
    monkeypatch.setattr(numeric_sampling.field, "load", lambda root, key: key)
    monkeypatch.setattr(numeric_sampling, "_cell", cell)
    monkeypatch.setattr(numeric_sampling, "_probe", probe)
    monkeypatch.setattr(numeric_sampling, "_resolution", lambda *args: {"passed": True})
    numeric_sampling.evaluate("screen", state, task, cfg, None, lambda: 60, 71)
    grid = cfg["radius_grid"]
    before_first_probe = order[
        : next(i for i, row in enumerate(order) if row[0] == "probe")
    ]
    for key in ("w1", "w2"):
        assert [
            r for phase, checkpoint, r in before_first_probe if checkpoint == key
        ] == grid
