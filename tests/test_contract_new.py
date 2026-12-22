"""`agenticdd contract new`: a validated contract and its plain-word summary, before any campaign exists."""
import json

import pytest

pytest.importorskip("agenticdd_heilbronn")  # pip install ./examples/heilbronn

from agenticdd import contract_new
from agenticdd.core import runtime
from agenticdd import public_contract


def test_heilbronn_contract_matches_the_shipped_example_and_reads_in_plain_words(tmp_path):
    out = tmp_path / "contract.json"
    summary = contract_new.new("heilbronn-square", {"count": 13}, wall=1800, cpus=2, out=out)
    contract = json.loads(out.read_text())
    from pathlib import Path
    shipped = json.loads((Path(__file__).resolve().parents[1] / "examples/heilbronn/contract.json").read_text())
    assert contract == shipped  # with the family's default target for 13 points
    for phrase in ("13 points", "unit square", "smallest triangle", "0.0270199", "1800 seconds", "2 CPUs", "maximise"):
        assert phrase in summary, phrase
    brief = contract_new.brief("heilbronn-square", contract, notes="We care about symmetric layouts.")
    assert "13 points" in brief and "We care about symmetric layouts." in brief and "5,403,983,333,822" in brief


def test_another_size_needs_a_target_from_the_mathematician(tmp_path):
    with pytest.raises(ValueError, match="target"):
        contract_new.new("heilbronn-square", {"count": 9}, wall=3600, cpus=4, out=tmp_path / "c.json")
    summary = contract_new.new("heilbronn-square", {"count": 9}, target=10**13, wall=3600, cpus=4, out=tmp_path / "c.json")
    contract = json.loads((tmp_path / "c.json").read_text())
    assert contract["design_type"]["count"] == 9 and contract["target"] == 10**13 and "0.05" in summary
    brief = contract_new.brief("heilbronn-square", contract)
    assert "9 points" in brief and "13 points" not in brief


def test_the_contract_is_one_the_host_accepts(tmp_path):
    out = tmp_path / "contract.json"
    contract_new.new("unit-cube-packing", {"count": 8}, target=250000000, wall=1200, cpus=2, out=out)
    root = tmp_path / "c"
    runtime.create(root, public_contract.translate(json.loads(out.read_text())), development=True, mode="rehearsal",
                   driver="deterministic", seed=1, device="cpu")
    assert runtime.inspect(root)["phase"] == "prior"


def test_wrong_input_is_refused_with_a_plain_message(tmp_path):
    for family, params, kwargs, message in [
        ("no-such-family", {}, {}, "known families"),
        ("heilbronn-square", {"count": 2}, {"target": 5}, "count"),
        ("heilbronn-square", {"count": 13}, {"wall": 5}, "wall"),
        ("heilbronn-square", {"count": 13}, {"cpus": 0}, "cpus"),
    ]:
        args = dict(wall=1800, cpus=2, out=tmp_path / "x.json"); args.update(kwargs)
        with pytest.raises(ValueError, match=message):
            contract_new.new(family, params, **args)
    assert not (tmp_path / "x.json").exists()


def test_command_line(tmp_path, capsys):
    from agenticdd.__main__ import main

    out = tmp_path / "c.json"
    assert main(["contract", "new", "--family", "heilbronn-square", "--count", "13", "--wall", "7200", "--cpus", "4",
                 "--out", str(out), "--brief-out", str(tmp_path / "brief.md"), "--notes", "From the chat."]) in (0, None)
    printed = capsys.readouterr().out
    assert "13 points" in printed and json.loads(out.read_text())["budget"]["wall_seconds"] == 7200
    assert "From the chat." in (tmp_path / "brief.md").read_text()
    assert main(["contract", "families"]) in (0, None) and "heilbronn-square" in capsys.readouterr().out


def test_the_clock_check_compares_the_contract_with_what_the_hosts_pilot_estimates(tmp_path):
    out = tmp_path / "contract.json"
    contract_new.new("heilbronn-square", {"count": 13}, wall=14400, cpus=2, out=out)
    long = contract_new.clock(out)
    assert long["needed_seconds"] > 60 and long["verdict"] == "enough", long
    assert long["recommended_seconds"] % 300 == 0 and long["recommended_seconds"] >= max(1800, long["needed_seconds"])
    assert "CLOCK CHECK" in long["text"] and "2 CPUs" in long["text"] and "long enough" in long["text"]
    for share in ("45% of the clock", "6%", "5%"):  # the tutorial floors' shares, read from the campaign
        assert share in long["text"]
    assert "more CPUs or a GPU do not shorten it" in long["text"]
    assert json.loads(out.read_text())["budget"]["wall_seconds"] == 14400  # the contract is not changed

    contract_new.new("heilbronn-square", {"count": 13}, wall=120, cpus=2, out=out)
    short = contract_new.clock(out)
    assert short["verdict"] == "too_short" and abs(short["needed_seconds"] - long["needed_seconds"]) < 0.5 * long["needed_seconds"]
    assert "TOO SHORT" in short["text"] and f"--wall {short['recommended_seconds']}" in short["text"]


def test_the_clock_check_prices_the_data_stage_as_serial_work():
    """The data stage verifies and records one design at a time; more CPUs do not shorten it.

    The pilot's quote divides the data stage by the number of CPUs. Measured: 499 s where the quote said 234 s
    with 2 CPUs. The clock check undoes the division and holds the stage against its default share of the clock.
    """
    quote = {"suggested_wall_seconds": 600, "screen_seconds": 10.0, "source_seconds": 47.0}
    shares = {"sampling_share_max": 0.06, "capture_share": 0.05, "data_share_default": 0.45}
    eight = contract_new.clock_need(quote, cpus=8, shares=shares)
    assert eight["data_seconds"] == pytest.approx(376.0)
    assert eight["needed_seconds"] == 1045  # 1.25 * 376 / 0.45, rounded up: the data stage binds
    two = contract_new.clock_need({**quote, "source_seconds": 188.0}, cpus=2, shares=shares)
    assert two["needed_seconds"] == eight["needed_seconds"]  # the same serial work, whatever the CPUs
    small = contract_new.clock_need({**quote, "source_seconds": 4.0}, cpus=2, shares=shares)
    assert small["needed_seconds"] == 604  # then the pilot's own total binds, with the data stage counted as serial


def test_compact_cli_is_explicit_in_contract_and_brief(tmp_path, capsys):
    out, brief = tmp_path / "c.json", tmp_path / "brief.md"
    args = ["new", "--family", "heilbronn-square", "--count", "13", "--wall", "1800",
            "--cpus", "2", "--out", str(out), "--brief-out", str(brief), "--no-clock-check"]
    contract_new.main(args)
    plain = json.loads(out.read_bytes())
    assert "ledger_storage" not in plain and "compact-v1" not in brief.read_text()
    assert "compact-v1" not in capsys.readouterr().out
    contract_new.main(args + ["--ledger-storage", "compact-v1"])
    assert json.loads(out.read_bytes()) == dict(plain, ledger_storage="compact-v1")
    assert "compact-v1" in brief.read_text()
    assert "compact-v1" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["compact", "", False])
def test_bad_storage_never_writes_contract(tmp_path, value):
    out = tmp_path / "c.json"
    with pytest.raises(ValueError, match="ledger_storage"):
        contract_new.new("heilbronn-square", {"count": 13}, wall=1800, cpus=2, out=out,
                         ledger_storage=value)
    assert not out.exists()
