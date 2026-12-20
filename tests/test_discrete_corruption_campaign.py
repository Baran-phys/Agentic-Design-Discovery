"""Protocol 6 binds corruption to a measured recipe, including its controls."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from agenticdd import discrete_policy
from agenticdd.core import field, flow, runtime
from agenticdd.core.profile import floor_profile
from agenticdd.marvin import designs, figures, lifecycle, prompt, tools
from agenticdd.sampling.sampling import launcher
from test_capture_admission import read, ready, verdict
from test_core_flow import BinarySites, Vector, distinct_rows
from test_discrete_golden import single_thread
from test_marvin_numeric import state6


@pytest.mark.parametrize("profile,protocol", [(4, 4), (5, 5), (5, 6), (6, 5)])
def test_both_versions_must_be_six(tmp_path, profile, protocol):
    state, task = state6(tmp_path), BinarySites()
    state["profile"] = floor_profile(profile)
    state["contract"]["discovery_protocol"] = protocol
    settings = dict(flow.defaults("screen", state, task), corruption="exact-count")
    with pytest.raises(ValueError, match="corruption.*protocol 6"):
        flow.validate("screen", state, task, settings)


@pytest.mark.parametrize("law", [None, "", "fixed", True, ["exact-count"]])
def test_bad_laws_rejected_at_screen_and_worker(tmp_path, law):
    state, task = state6(tmp_path), BinarySites()
    cfg = dict(flow.defaults("screen", state, task), corruption=law)
    with pytest.raises(ValueError, match="corruption.*bernoulli.*exact-count"):
        flow.validate("screen", state, task, cfg)
    with pytest.raises(ValueError, match="corruption.*bernoulli.*exact-count"):
        launcher(state, cfg, {}, "fixture")


def test_only_categorical_screen_and_recipe_accept_corruption(tmp_path):
    state = state6(tmp_path)
    for task, action in [(Vector(), "screen"), (BinarySites(), "fit"), (BinarySites(), "group_probe"),
                         (BinarySites(), "trial"), (BinarySites(), "live"), (BinarySites(), "capture")]:
        cfg = dict(flow.defaults(action, state, task), corruption="bernoulli")
        with pytest.raises(ValueError, match="corruption"):
            flow.validate(action, state, task, cfg)


@pytest.mark.parametrize("law", [None, "bernoulli", "exact-count"])
def test_sweep_and_ordinary_capture_use_the_measured_law(tmp_path, monkeypatch, law):
    task, state = BinarySites(), state6(tmp_path)
    state["contract"].update(verifier={"name": "bits"}, constraints={})
    state["profile"].update(panel_draws=32, reference_runs_min=2, elite_reference_min=4, activity_fraction=0,
                            radius_sweep_parents=2, radius_sweep_children=2, screen_draws=4, resolution_draws=4)
    train = distinct_rows(0, 40)
    state["results"]["acquire"].update(training=train, holdout=[], elite_reference=[
        dict(r, root=f"run-{i % 4}") for i, r in enumerate(distinct_rows(100, 8))
    ])
    state["results"]["fit"] = dict(complete=True, checkpoint="fixture", corpus=flow._store_corpus(state, train),
                                   selection_candidates=[dict(checkpoint="fixture")])
    calls, origins = [], []

    def sample(self, task, blob, parent, radius, seeds, *args, **kwargs):
        calls.append(kwargs)
        return [task.prior(s) for s in seeds]

    def observe(raw, seed, *, stage, recipe, origin, sealed=False):
        origins.append(origin)
        return dict(score=sum(raw[0]), key=str(raw[0]), object=raw[0], valid=True, sealed=False, origin=origin)

    monkeypatch.setattr(field, "load", lambda root, key: key)
    monkeypatch.setattr(field.Policy, "sample_many", sample)
    cfg = dict(flow.defaults("screen", state, task), radius_grid=[0.01, 0.1], radius=0.1)
    assert "corruption" not in cfg
    if law:
        cfg["corruption"] = law
    flow.validate("screen", state, task, cfg)
    screen = flow.execute("screen", state, task, cfg, observe, lambda: 1000)
    state["results"]["screen"] = screen
    state["launch_recipe"] = lifecycle.measured_recipe(state)
    assert state["launch_recipe"].get("corruption") == law
    assert flow.defaults("screen", state, task).get("corruption") == law
    assert {o["arm"] for o in origins} >= {"learned", "random_edit", "zero_field"}
    report = figures._radius_sweep_report(None, state)
    if law:
        assert law in report and "effective radius" in report.lower()
    else:
        assert "corruption" not in report.lower()
    before = len(origins)
    result = flow.execute("capture", state, task, flow.defaults("capture", state, task),
                          observe, lambda: 1000)
    assert len(origins) > before and result["complete"]
    assert all(call.get("corruption") == law for call in calls)
    for record in [*origins, *screen["radius_sweep"]["cells"], screen, result]:
        if not law:
            assert {"corruption", "corruption_count", "effective_radius"}.isdisjoint(record)
        else:
            assert record["corruption"] == law
            r = record["radius"]
            if law == "exact-count":
                count = 1 if r == 0.01 else 2
                assert record["corruption_count"] == count and record["effective_radius"] == count / 15
            else:
                assert "corruption_count" not in record and record["effective_radius"] == r


def _campaign(root, monkeypatch, mode):
    # Use the synthetic order-seven sign fixture and a real transformer.
    with monkeypatch.context() as patch:
        ready(root, patch, mode, reference=0, margin=0.5)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        # Provide enough distinct synthetic examples for the scheduled buffer refit.
        data = state["results"]["acquire"]
        rows = {}
        for seed in range(100):
            _, _, obj, row = runtime._verify_proposal(task, task.prior(seed), seed, state)
            if row["valid"]:
                rows[row["key"]] = dict(row, object=obj, root=seed)
        training = list(rows.values())[:48]
        data.update(training=training, holdout=list(rows.values())[48:64])
        assert len(data["holdout"]) == 16
        settings = dict(flow._model_defaults(state, task), updates=1)
        arch = field.architecture(task, settings)
        model = field.make_field(arch, "cpu", seed=3)
        optimizer = field.Policy._optimizer(model, settings["lr"], "supervised")
        key = field.store(root, field.pack(arch, model, model, optimizer))
        state["results"]["fit"].update(checkpoint=key, settings=settings, corpus=flow._store_corpus(state, training),
                                       selection_candidates=[dict(checkpoint=key)])
        state["profile"].update(radius_grid=[0.1, 0.25])
        state["results"].pop("screen")
        state.update(phase="screen", launch_recipe=None)
        runtime._save(db, state)
        db.commit()
    return task, state["results"]["acquire"]["training"][0]["object"]


@pytest.mark.parametrize("mode", ["evidence", "gate"])
def test_dispatcher_freezes_the_measured_law_for_every_consumer(tmp_path, monkeypatch, mode):
    task, parent = _campaign(tmp_path, monkeypatch, mode)
    revision = 0

    def advance(action, **settings):
        nonlocal revision
        result = runtime.advance(tmp_path, action, settings, revision)
        revision = result["revision"]
        return result

    calls, updates = [], []
    sample, update = field.Policy.sample_many, discrete_policy.update_loss

    def record_draw(self, *args, **kwargs):
        calls.append(kwargs.get("corruption"))
        return sample(self, *args, **kwargs)

    def record_update(task, model, old, base, rows, *args):
        updates.extend(rows)
        return update(task, model, old, base, rows, *args)

    monkeypatch.setattr(field.Policy, "sample_many", record_draw)
    monkeypatch.setattr(discrete_policy, "update_loss", record_update)
    assert advance("screen", corruption="exact-count", radius=0.25)["phase"] == "recipe"
    recipe = advance("recipe")["launch_recipe"]
    assert recipe["corruption"] == "exact-count"
    summary = advance("capture")
    if mode == "evidence":
        advance("capture_verdict", **verdict(summary))
    state = read(tmp_path)
    assert state["frozen_recipe"] == state["results"]["capture"]["evidence"]["recipe"] == recipe
    assert designs.ask_flow(tmp_path, parent, 0.01)["corruption_count"] == 1
    advance("move_trial", program={"edits": []}, hypothesis="Identity preserves the proposal.", pairs=2)
    assert advance("group_probe")["phase"] == "live"
    state = read(tmp_path)
    probe = state["results"]["group_probe"]
    assert probe["settings"]["corruption"] == "exact-count"
    probe["settings"]["corruption"] = "bernoulli"
    with pytest.raises(ValueError, match="probe"):
        runtime._settings(state, task, "live", {"iterations": 1})
    assert advance("trial")["results"]["trial"]["complete"]
    assert advance("live", iterations=3)["live_iterations"] == 3
    state = read(tmp_path)
    assert state["results"]["live"]["buffer_refit_count"] == 1
    assert state["results"]["live"]["metrics"][-1]["applied"]
    assert state["frozen_recipe"] == recipe and lifecycle.admitted(state)
    assert updates and all(r["corruption"] == "exact-count" and r["radius"] == 0.25 for r in updates)
    assert calls and set(calls) == {"exact-count"}
    with runtime._connect(tmp_path) as db:
        rows = [json.loads(row) for row, in db.execute(
            "SELECT row_json FROM occurrences WHERE stage IN ('screen','capture','move_trial','group_probe','trial','live')"
        )]
    assert {r["stage"] for r in rows} == {"screen", "capture", "move_trial", "group_probe", "trial", "live"}
    n = len(task.categorical_sizes)
    for row in rows:
        origin = row["origin"]
        assert origin["corruption"] == "exact-count"
        count = max(1, int(origin["radius"] * n + 0.5))
        assert origin["corruption_count"] == count
        assert origin["effective_radius"] == count / n
        public = tools.public_certificate(row)
        assert public["corruption_count"] == count and public["corruption"] == "exact-count"
    page = tools.read_buffer(tmp_path, limit=1)
    assert page["rows"][0]["corruption"] == "exact-count"
    for stage in ("screen", "group_probe", "capture", "trial", "live"):
        item = tools.read_history(tmp_path, stage)["rows"][0]
        record = item if stage in ("live", "trial") else item["result"]
        assert record["corruption"] == "exact-count"
        assert record["effective_radius"] == int(0.25 * n + 0.5) / n
    report = runtime.floor_report(read(tmp_path))
    assert report["sampling.corruption"]["observed"] == "exact-count"
    assert report["sampling.effective_radius"]["observed"] == int(0.25 * n + 0.5) / n
    assert advance("recipe", corruption="bernoulli")["phase"] == "screen"
    state = read(tmp_path)
    assert not lifecycle.admitted(state) and not state["frozen_recipe"]
    assert "capture" not in state["results"] and "group_probe" not in state["results"]
    assert flow.defaults("screen", state, task)["corruption"] == "bernoulli"


def test_design_worker_still_starts_without_loading_torch():
    code = "import sys; from agenticdd.marvin import designs; print('torch' in sys.modules)"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "False"


def test_corruption_is_consistent_in_sampling_and_sampler_reference():
    import hashlib

    b11 = prompt.section("B11")
    assert all(term in b11 for term in ("bernoulli", "independently", "exact-count", "without replacement", "k/n"))
    assert "The parent start corrupts each site with probability equal to the radius" not in b11
    expected = {
        None: (4000, "64a8e1fd16825dabe25f642d7cafb660c5b260a76eb6cc800dd956a39b67013f"),
        "gate": (3903, "ce90118d0a0a2c786d37121d0d3d47016e40ed7c3bca886b43671a29d803da0c"),
        "evidence": (3905, "42e15097f48a7ce8c08edf4e7484674e9e60d6c8f39d79864563d08d0ac5d465"),
    }
    for mode, pin in expected.items():
        opening, receipt = prompt.load(capture=mode)
        assert (receipt["always_loaded_tokens"], hashlib.sha256(opening.encode()).hexdigest()) == pin

    for stage in ("screen", "recipe"):
        sheet = prompt.section(prompt.STAGES[stage])
        assert all(word in sheet for word in ("`corruption`", "exact-count", "bernoulli", "without replacement"))
    for mode in (None, "gate", "evidence"):
        assert "exact-count" not in prompt.load(capture=mode)[0]
    root = Path(__file__).resolve().parents[1]
    assert (root / "README.md").read_text().count("exact-count") >= 1
    assert (root / "docs/marvin-drafts/FLOWTTD_REFERENCE.md").read_bytes() == (
        prompt.ROOT / "FLOWTTD_REFERENCE.md").read_bytes()


@pytest.mark.parametrize("law", ["bernoulli", "exact-count"])
def test_equivalent_launch_cannot_clear_escalation(tmp_path, monkeypatch, law):
    ready(tmp_path, monkeypatch)
    s = read(tmp_path)
    s["contract"].pop("capture")
    s["mode"] = "qualification"
    screen = s["results"]["screen"]
    def measured(radius, choice=None, count=None):
        screen["probe_radius"] = radius
        if choice:
            screen["sampler"]["corruption"] = choice
        if count:
            screen.update(corruption_count=count, effective_radius=count / 16)
        s["launch_recipe"] = lifecycle.measured_recipe(s)

    if law == "bernoulli":
        measured(.01)
    else:
        measured(.01, law, 1)
    original = lifecycle.capture_scope(s)
    s["floors"]["capture"]["escalation_after_failed_panels"] = 1
    runtime._transition(s, "capture", {}, dict(complete=True, passed=False, decision="worse"), "capture")
    assert s["phase"] == "escalate"
    measured(.01 if law == "bernoulli" else .02, law, None if law == "bernoulli" else 1)
    assert lifecycle.capture_scope(s) != original
    with pytest.raises(ValueError, match="material change"):
        lifecycle.require_capture(s)
    measured(.1, law, None if law == "bernoulli" else 2)
    lifecycle.require_capture(s)


def test_two_launches_keep_yield_costs_and_history_separate(tmp_path, monkeypatch):
    _campaign(tmp_path, monkeypatch, "gate")
    def advance(action, **settings):
        return runtime.advance(tmp_path, action, settings, read(tmp_path)["revision"])
    for law in ("exact-count", "bernoulli"):
        advance("screen", corruption=law, radius=.25)
        advance("recipe")
        assert advance("capture")["phase"] == "group_probe"
        advance("group_probe")
        advance("live", iterations=1)
        if law == "exact-count":
            assert advance("recipe", corruption="bernoulli")["phase"] == "screen"
    streams = [r for r in runtime.read_yields(tmp_path)["streams"] if r["stage"] == "live" and r["draws"]]
    assert len(streams) == 2
    state = read(tmp_path)
    assert state["capture_attempts"] == 2
    assert {r["draws"] for r in streams} == {state["profile"]["groups"] * state["profile"]["children"]}
    with runtime._connect(tmp_path) as db:
        seconds = db.execute("SELECT SUM(wall) FROM charges WHERE stage='live'").fetchone()[0]
    assert sum(r["seconds"] for r in streams) == pytest.approx(seconds)
    history = tools.read_history(tmp_path, "recipe")["rows"]
    assert {r["result"]["corruption"] for r in history} == {"bernoulli", "exact-count"}



def test_old_combined_costs_are_explicit_and_never_split():
    import sqlite3
    from agenticdd.core import ledger

    with sqlite3.connect(":memory:") as db:
        ledger.initialize(db)
        db.execute("INSERT INTO charges VALUES('live','historical/learned',7,5,0)")
        for i, origin in enumerate([{}, dict(corruption="exact-count", corruption_count=1)]):
            ledger.append(db, dict(stage="live", recipe="historical/learned", key=str(i), object=i,
                                   origin=origin, sealed=False, valid=True, score=i), batch_start=True)
        stream, = ledger.yields(db, (0, 3), 2)
        assert stream["corruption"] == "mixed" and stream["seconds"] == 7 and stream["draws"] == 2


def test_effective_recipe_preserves_settings_and_combines_only_equal_masks():
    from agenticdd.flow import discrete

    cfg = dict(radius=.01, steps=64)
    assert discrete.effective_recipe(dict(cfg, corruption="bernoulli"), 16) == cfg
    def key(r, steps=64):
        return discrete.effective_recipe(dict(radius=r, corruption="exact-count", steps=steps), 16)
    assert key(.01) == key(.02)
    assert key(.1) != key(.01) != key(.01, 128)



def test_screen_costs_distinguish_counts_within_a_grid(tmp_path, monkeypatch):
    _campaign(tmp_path, monkeypatch, "gate")
    runtime.advance(tmp_path, "screen", {"corruption": "exact-count", "radius": .25}, 0)
    streams = [r for r in runtime.read_yields(tmp_path)["streams"] if r["stage"] == "screen"]
    with runtime._connect(tmp_path) as db:
        seconds, = db.execute("SELECT SUM(wall) FROM charges WHERE stage='screen'").fetchone()
        counts = {json.loads(packet)["origin"]["corruption_count"] for packet, in db.execute(
            "SELECT row_json FROM occurrences WHERE stage='screen' AND sealed=0")}
    assert len(counts) == 2
    assert {s["corruption_count"] for s in streams if s["draws"]} == counts
    assert sum(s["seconds"] for s in streams) == pytest.approx(seconds)


def test_move_law_aliases_share_costs_but_keep_their_receipts(tmp_path, monkeypatch):
    keys, labels = [], []
    for law in (None, "bernoulli"):
        root = tmp_path / str(law)
        _campaign(root, monkeypatch, "gate")
        def step(action, **cfg):
            return runtime.advance(root, action, cfg, read(root)["revision"])
        step("screen", radius=.25, **({"corruption": law} if law else {}))
        step("recipe")
        step("capture")
        step("move_trial", program={"edits": []}, hypothesis="Identity preserves the proposal.", pairs=2)
        with runtime._connect(root) as db:
            rows = [json.loads(p) for p, in db.execute("SELECT row_json FROM occurrences WHERE stage='move_trial' AND sealed=0")]
            labels.append(rows[0]["origin"]["program_digest"])
            streams = [s for s in runtime.read_yields(root)["streams"] if s["stage"] == "move_trial" and s["draws"]]
            keys.append({s["recipe"] for s in streams})
            assert keys[-1] == {row["recipe"] for row in rows}
            assert all(s["seconds"] > 0 for s in streams)
    assert labels[0] != labels[1]
    assert keys[0] == keys[1]
