"""Exercise the optional stage-one simulator and its source boundary through the public CLI."""

import hashlib
import json
from collections import defaultdict
import sys

import pytest

from agenticdd.contract import digest
from agenticdd.problems import example_contract, get_task
from agenticdd.__main__ import main


def write_contract(tmp_path, name="cube21", **changes):
    contract = example_contract(name)
    contract.update(changes)
    path = tmp_path / "input-contract.json"
    path.write_text(json.dumps(contract))
    return path, contract


def simulate(root, contract_path, *, train=2, reference=1, evaluations=4, maximum=24,
             seed=302, optimizer="RandomSearch"):
    main(["discovery", "simulate", str(root), "--contract", str(contract_path),
          "--backend", "nevergrad", "--optimizer", optimizer, "--train", str(train),
          "--reference", str(reference), "--evaluations-per-root", str(evaluations),
          "--max-evaluations", str(maximum), "--seed", str(seed)])


def test_missing_extra_is_actionable_and_default_source_still_works(tmp_path, capsys, monkeypatch):
    contract_path, _ = write_contract(tmp_path)
    monkeypatch.setitem(sys.modules, "nevergrad", None)
    with pytest.raises(SystemExit) as exc:
        simulate(tmp_path / "missing", contract_path)
    assert exc.value.code == 1
    message = capsys.readouterr().err.lower()
    assert "nevergrad" in message and "install" in message
    assert not (tmp_path / "missing" / "data.json").exists()
    main(["discovery", "example", "sign-determinant", str(tmp_path / "native"),
          "--train", "2", "--reference", "1"])
    data = json.loads((tmp_path / "native" / "data.json").read_text())
    assert [len(data[split]) for split in ("train", "reference")] == [2, 1]


def test_budget_refused_before_any_source_evaluation(tmp_path, capsys):
    path, _ = write_contract(tmp_path, budget=1000, source_cost=37)
    with pytest.raises(SystemExit) as exc:
        simulate(tmp_path / "too-expensive", path)
    assert exc.value.code == 1
    assert "budget" in capsys.readouterr().err.lower()
    assert not (tmp_path / "too-expensive" / "evaluations.jsonl").exists()
    assert not (tmp_path / "too-expensive" / "data.json").exists()


@pytest.mark.parametrize("optimizer", ["NGOpt", "RandomSearch"])
def test_real_simulator_pairs_disjoint_reproducible_roots_and_charges_every_evaluation(tmp_path, capsys, optimizer):
    pytest.importorskip("nevergrad")
    path, original = write_contract(tmp_path, source_cost=37)
    task = get_task(original["task"])
    folders = [tmp_path / "first", tmp_path / "repeated"]
    for folder in folders:
        simulate(folder, path, optimizer=optimizer)
        capsys.readouterr()
    def read(name):
        return json.loads((folders[0] / name).read_text())

    data, generated, receipt = read("data.json"), read("contract.json"), read("source.json")
    assert data == json.loads((folders[1] / "data.json").read_text())
    assert json.loads(path.read_text()) == original
    assert generated["repair"] == original["repair"] and generated["quality_bar"] == original["quality_bar"]
    selected = data["train"] + data["reference"]
    assert (len(data["train"]), len(data["reference"])) == (2, 1)
    assert len({row["root"] for row in selected}) == 3
    checked = [task.verify(row["object"]) for row in selected]
    assert all(row["valid"] for row in checked)
    assert len({row["key"] for row in checked}) == 3
    assert 12 <= receipt["evaluations"] <= 24
    ledger = (folders[0] / "evaluations.jsonl").read_bytes()
    observations = [json.loads(line) for line in ledger.splitlines()]
    assert len(observations) == receipt["evaluations"]
    assert hashlib.sha256(ledger).hexdigest() == receipt["ledger_sha256"]
    assert generated["source_receipt_hash"] == digest(receipt)
    assert generated["source_data_hash"] == receipt["data_hash"] == digest(data)
    scores = defaultdict(list)
    for observation in observations:
        assert observation["loss"] == -observation["score"]
        scores[observation["root"]].append(observation["score"])
    for chosen, verdict in zip(selected, checked):
        assert len(scores[chosen["root"]]) == 4
        assert max(scores[chosen["root"]]) == verdict["score"]
    assert receipt["source_cost"] == receipt["evaluations"] * generated["costs"]["repair_verify"]
    assert generated["source_cost"] == 37 + receipt["source_cost"]
    main(["discovery", "create", str(tmp_path / "campaign"), str(folders[0] / "contract.json"),
          str(folders[0] / "data.json")])
    state = json.loads(capsys.readouterr().out)
    assert state["phase"] == "baseline" and state["revision"] == 0 and state["iterations"] == 0
    assert state["spent"] == generated["source_cost"] + 3 * generated["costs"]["verify"]
    data["train"][0]["root"] += "-substituted"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main(["discovery", "create", str(tmp_path / "changed"), str(folders[0] / "contract.json"), str(tampered)])
    assert exc.value.code == 1
    assert not (tmp_path / "changed" / "discovery.sqlite3").exists()


@pytest.mark.parametrize('case', ['unattainable-constraint', 'one-class-domain'])
def test_failed_source_counts_discarded_draws_without_publishing_a_dataset(tmp_path, capsys, case):
    pytest.importorskip('nevergrad')
    if case == 'unattainable-constraint':
        path, contract = write_contract(tmp_path, constraints={'min_radius_ticks': 500_000_000})
    else:
        equivalence = 'signed-rows-columns-transpose'
        spec = {'name': 'sign-determinant', 'order': 2, 'equivalence': equivalence}
        path, contract = write_contract(tmp_path, 'sign-determinant', task=spec, equivalence=equivalence,
                                        repair={'steps': 1}, quality_bar=2, capture_score=2)
    root = tmp_path / 'exhausted'
    with pytest.raises(SystemExit) as exc:
        simulate(root, path, train=1, reference=1, evaluations=3, maximum=9)
    assert exc.value.code == 1
    receipt = json.loads((root / 'source.json').read_text())
    assert receipt['evaluations'] == 9
    assert receipt['source_cost'] == 9 * contract['costs']['repair_verify']
    assert len((root / 'evaluations.jsonl').read_text().splitlines()) == 9
    assert not (root / 'data.json').exists()
    assert not (root / 'contract.json').exists()


def test_failed_final_write_cannot_publish_half_a_source(tmp_path, monkeypatch):
    pytest.importorskip('nevergrad')
    from agenticdd import simulators

    path, _ = write_contract(tmp_path)
    root = tmp_path / 'final-write-failure'
    save = simulators._save

    def fail_contract_write(path, value):
        if path.name == 'contract.json':
            raise OSError('injected final contract write failure')
        save(path, value)

    monkeypatch.setattr(simulators, '_save', fail_contract_write)
    with pytest.raises(SystemExit) as exc:
        simulate(root, path, train=1, reference=1, evaluations=2, maximum=4)
    assert exc.value.code == 1
    receipt = json.loads((root / 'source.json').read_text())
    assert receipt['status'] == 'failed' and receipt['evaluations'] == 4
    assert not (root / 'contract.json').exists()
    assert not (root / 'data.json').exists()


@pytest.mark.parametrize('corruption', ['missing-receipt', 'changed-receipt', 'truncated-ledger', 'undercharged'])
def test_create_rejects_incomplete_or_inconsistent_source_provenance(tmp_path, capsys, corruption):
    pytest.importorskip('nevergrad')
    path, _ = write_contract(tmp_path)
    root = tmp_path / 'inputs'
    simulate(root, path, train=1, reference=1, evaluations=2, maximum=4)
    capsys.readouterr()
    if corruption == 'missing-receipt':
        (root / 'source.json').unlink()
    elif corruption == 'changed-receipt':
        source = json.loads((root / 'source.json').read_text())
        source['optimizer'] = 'mismatched-receipt'
        (root / 'source.json').write_text(json.dumps(source))
    elif corruption == 'truncated-ledger':
        (root / 'evaluations.jsonl').write_text('')
    else:
        contract = json.loads((root / 'contract.json').read_text())
        contract['source_cost'] -= 1
        (root / 'contract.json').write_text(json.dumps(contract))
    with pytest.raises(SystemExit) as exc:
        main(['discovery', 'create', str(tmp_path / 'unverified'),
              str(root / 'contract.json'), str(root / 'data.json')])
    assert exc.value.code == 1
    assert not (tmp_path / 'unverified' / 'discovery.sqlite3').exists()


def test_nevergrad_stage_one_can_run_without_neural_engine(tmp_path):
    pytest.importorskip('nevergrad')
    import os
    from pathlib import Path
    import subprocess

    path, _ = write_contract(tmp_path)
    root = tmp_path / 'stage-one-only'
    # Simulate an absent installation without manufacturing an entry in sys.modules.
    # SciPy's optional array backend discovery treats an existing entry as a loaded module.
    script = """import importlib.abc
import sys
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, NoTorch())
from agenticdd.__main__ import main
main(sys.argv[1:])
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
    command = [sys.executable, '-c', script, 'discovery', 'simulate', str(root),
               '--contract', str(path), '--train', '1', '--reference', '1', '--seed', '112',
               '--evaluations-per-root', '2', '--optimizer', 'RandomSearch']
    reply = subprocess.run(command, env=env, text=True, capture_output=True)
    assert reply.returncode == 0, reply.stderr
    assert json.loads((root / 'source.json').read_text())['evaluations'] == 4


@pytest.mark.parametrize("prior_cost", [None, 0, 37])
def test_generated_source_binds_original_contract_on_create_and_revise(tmp_path, capsys, prior_cost):
    pytest.importorskip("nevergrad")
    changes = {} if prior_cost is None else {"source_cost": prior_cost}
    path, original = write_contract(tmp_path, **changes)
    root = tmp_path / "source"
    simulate(root, path, train=1, reference=1, evaluations=2, maximum=4)
    contract_path, data_path = root / "contract.json", root / "data.json"
    exported = json.loads(contract_path.read_text())
    receipt = json.loads((root / "source.json").read_text())
    assert receipt["input_contract_hash"] == digest(original)
    assert exported["source_cost"] == (prior_cost or 0) + receipt["source_cost"]
    campaign = tmp_path / "original-campaign"
    main(["discovery", "create", str(campaign), str(contract_path), str(data_path)])
    revised_path = tmp_path / "revision-contract.json"
    revised = dict(exported, version="2", quality_bar=exported["quality_bar"] + 1)
    revised_path.write_text(json.dumps(revised))
    main(["discovery", "revise", str(tmp_path / "revision"), str(campaign), str(revised_path), str(data_path)])
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        main(["discovery", "create", str(tmp_path / "untracked-revision"), str(revised_path), str(data_path)])
    assert exc.value.code == 1
    assert not (tmp_path / "untracked-revision" / "discovery.sqlite3").exists()

    edits = {
        "repair": dict(exported["repair"], steps=exported["repair"]["steps"] + 1),
        "constraints": {"min_radius_ticks": 1},
        "costs": dict(exported["costs"], repair_verify=exported["costs"]["repair_verify"] - 1),
    }
    for field, value in edits.items():
        for operation, template in (("create", exported), ("revise", revised)):
            edited = tmp_path / f"{operation}-{field}.json"
            edited.write_text(json.dumps(dict(template, **{field: value})))
            destination = tmp_path / f"{operation}-{field}"
            args = ["discovery", operation, str(destination)]
            if operation == "revise":
                args.append(str(campaign))
            with pytest.raises(SystemExit) as exc:
                main([*args, str(edited), str(data_path)])
            assert exc.value.code == 1
            assert not (destination / "discovery.sqlite3").exists()
