"""One bounded FlowTTD evaluator and one adviser across independently installed problem wheels."""
import json
import subprocess
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import pytest

C = pytest.importorskip("ConfigSpace")
pytest.importorskip("smac")

from agenticdd import admission, cycle, development
from agenticdd.contract import digest, encoded
from agenticdd.__main__ import main
from test_discovery_admission import ROOT, signing_key, wheels


def _space(conditional):
    space = C.ConfigurationSpace()
    space.add(C.Float("radius", (.1,.9), default=.5))
    if conditional:
        space.add([C.Categorical("sampler", ["midpoint","pcfm"]), C.Constant("constraint_index", 0)])
        space.add(C.EqualsCondition(space["constraint_index"], space["sampler"], "pcfm"))
    return space


@pytest.mark.parametrize("name,conditional", [("sign-determinant", False), ("h-vector", True)])
def test_two_installed_packages_through_bounded_public_cli(tmp_path, monkeypatch, wheels, name, conditional):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    space = _space(conditional)
    c = json.loads((ROOT / "examples/discovery/packages" / name / "contract.json").read_text())
    c.update(baseline_trials=128, cheap_trials=1, capture_trials=64, source_tolerance=0., budget=10**6)
    if name == "sign-determinant":
        c.update(task={"name":name, "order":2, "equivalence":"labelled"}, equivalence="labelled",
                 known_bounds={"upper_score":2}, objective="Absolute determinant of two by two sign matrices",
                 hard_constraints="Four labelled signs", repair={"steps":0}, capture_score=2, quality_bar=2, seed=1)
        train, reference = {"matrix":[[1,1],[1,-1]]}, {"matrix":[[1,1],[-1,1]]}
        utility = "qualifying_class_fraction"
    else:
        c.update(capture_score=5, seed=0, constraint_options=[{}])
        train, reference = {"heights":[6]*6}, {"heights":[6,6,6,6,5,4]}
        utility = "mean_score"
    c.update(terminal_utility={"kind":"new_classes","arm":"nft","marginal_gain_threshold":.01},
             research={"space":space.to_serialized_dict(), "utility":utility, "horizon":3,
                       "minimum_valid_fraction":1., "default_recipe":dict(space.get_default_configuration()),
                       "max_live_iterations":1})
    cfile = tmp_path / "contract.json"
    cfile.write_bytes(encoded(c))
    datafile = tmp_path / "data.json"
    datafile.write_bytes(encoded({"train":[{"root":"t","object":train}], "reference":[{"root":"r","object":reference}]}))
    wheel = next(w for w in wheels if name.replace("-", "_") in w.name)
    key, allowed = signing_key(tmp_path)
    monkeypatch.setenv("AGENTICDD_ALLOWED_SIGNERS", str(allowed))
    packet = tmp_path / "fixture-construction"
    packet.write_bytes(encoded(admission.approval_payload(wheel, c)))
    subprocess.run(["ssh-keygen","-Y","sign","-q","-f",str(key),"-n",admission.NAMESPACE,str(packet)], check=True)

    def cli(*args):
        buf = StringIO()
        with redirect_stdout(buf):
            main(["discovery", *map(str, args)])
        return json.loads(buf.getvalue())

    receipt = cli("admit", "--wheel", wheel, "--contract", cfile, "--signature", str(packet)+".sig",
                  "--registry", tmp_path/"registry")
    run = tmp_path/"campaign"
    state = cli("create",run,cfile,datafile,"--admission",receipt["receipt"])
    def step(stage, settings, mode="live"):
        nonlocal state
        state = cli("step", run, stage, "--settings",json.dumps(settings), "--revision",state["revision"],
                    "--mode",mode,"--forecast",json.dumps({"expected_gain":0,"rationale":"Integration qualification."}))

    fit = {"updates":128,"batch_size":32,"width":32,"depth":2,"lr":.003}
    capture = {"sampler":"midpoint","steps":8}
    step("baseline",{})
    step("fit",fit)
    step("capture",capture)
    while state["phase"] == "capture_failed":
        retry = cli("suggest-refit", run, "--revision", state["revision"])
        assert "settings" in retry, retry
        step("refit", retry["settings"])
        step("capture", retry["capture_settings"])
    assert state["phase"] == "search"
    before = cycle.evidence(run)
    assert before["development_snapshot"]["parents"][0]["object"] == train
    records = []
    for r in (.3,.7):
        recipe = {"radius":r}
        if conditional:
            recipe.update(sampler="pcfm",constraint_index=0)
        step("search",recipe,"snapshot")
        after = cycle.evidence(run)
        event = after["history"][-1]
        assert event["context"]["utility"] == utility
        assert event["context"]["snapshot_hash"] == digest(before["development_snapshot"])
        assert after["arms"] == before["arms"]
        assert after["certificates"] == before["certificates"]
        assert len(event["result"]["receipts"]) == 3 and event["result"]["gate_pass"] is True
        rows = event["result"]["receipts"]
        records.append([r["seed"] for r in rows])
        if utility == "mean_score":
            assert event["result"]["utility"] == sum(x["verified_score"] for x in rows)/3
        else:
            assert event["result"]["utility"] == len({x["key"] for x in rows
                if x["verified_score"] >= c["quality_bar"] and x["key"] != before["data"]["train"][0]["key"]})/3
    assert records[0] == records[1]
    result = development.advice(run, recipe)
    assert result["observations"] == 2 and result["context"]["contract_hash"] == digest(c)
    # Conditional on an already approved checkpoint, neither forecast nor
    # acquisition may consult reference objects, confirmation outcomes or a live archive.
    after.update(data={"reference":[{"private":"canary"}]}, arms={"bad":"private-live-canary"},
                 capture=[{"withheld":"canary"}], certificates=[{"private":"canary"}])
    assert development.advise_state(after, recipe) == result
    assert "canary" not in json.dumps(result)
    for field in ("snapshot_hash","contract_hash","contract_version","horizon","utility"):
        swapped=deepcopy(after)
        swapped["development_context"][field]="unrelated"
        assert development.advise_state(swapped,recipe)["observations"] == 0


@pytest.mark.parametrize("bad", [
    {"radius":(-.1,1.)}, {"radius":(.1,.8),"steps":(1,4097)}, {"radius":(.1,.8),"steps":(1.,4.)},
    {"radius":(.1,.8),"sampler":["euler","pcfm"]}, {"radius":(.1,.8),"sampler":["midpoint","pcfm"],"constraint_index":0},
])
def test_unexecutable_recipe_space_rejected_before_registration(bad):
    with pytest.raises(ValueError):
        development.FrozenParentStrategy().validate({"constraints":{}}, C.ConfigurationSpace(bad))
