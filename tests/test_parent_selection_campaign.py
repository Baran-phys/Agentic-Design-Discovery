"""Under the lineage rule a live call spreads its groups over lineages and keeps its counts."""

import json

import pytest

from agenticdd.core import runtime
from agenticdd.marvin import session
from agenticdd.sampling import parent_selection as ps
import test_capture_admission
from test_capture_admission import read
from test_core_host import brief
from test_discrete_corruption_campaign import _campaign


def start(root, monkeypatch, rule):
    if rule:
        monkeypatch.setattr(test_capture_admission, "brief",
                            lambda *a: dict(brief(*a), parent_selection=rule))
    _campaign(root, monkeypatch, "gate")
    revision = 0

    def advance(action, **settings):
        nonlocal revision
        result = runtime.advance(root, action, settings, revision)
        revision = result["revision"]
        return result

    assert advance("screen", radius=0.25)["phase"] == "recipe"
    advance("recipe")
    advance("capture")
    assert advance("group_probe")["phase"] == "live"
    return advance


def live_groups(root):
    with runtime._connect(root) as db:
        rows = [json.loads(r) for r, in db.execute("SELECT row_json FROM occurrences WHERE stage='live'")]
    groups = {}
    for row in rows:
        origin = row["origin"]
        groups[origin["iteration"], origin["group"]] = origin["parent_key"]
    return groups


def test_rule_spreads_groups_and_persists_counts(tmp_path, monkeypatch):
    advance = start(tmp_path, monkeypatch, ps.RULE)
    state = read(tmp_path)
    assert state["contract"]["parent_selection"] == ps.RULE
    assert state["results"]["capture"]["launch_digest"]
    assert "_parent_state" not in state["results"]["group_probe"]
    first = advance("live", iterations=2)
    assert "_parent_state" not in json.dumps(session.public_summary(first))
    saved = read(tmp_path)["results"]["live"]["_parent_state"]
    groups = read(tmp_path)["profile"]["groups"]
    assert saved["rule"] == ps.RULE and saved["expansions"] == 2 * groups
    assert advance("trial")["results"]["trial"]["complete"]
    assert "_parent_state" not in read(tmp_path)["results"]["trial"]
    advance("live", iterations=2)
    state = read(tmp_path)
    saved = state["results"]["live"]["_parent_state"]
    assert saved["expansions"] == 4 * groups
    chosen = live_groups(tmp_path)
    assert len(chosen) == 4 * groups
    for iteration in range(4):
        parents = [chosen[iteration, g] for g in range(groups)]
        assert len(set(parents)) == groups
    nodes = saved["nodes"]
    members = [k for k, (_, _, _, seed) in nodes.items() if not seed]
    assert len(members) <= ps.ARCHIVE_CAP
    assert sum(visits for visits, *_ in nodes.values()) >= 4 * groups
    history = runtime.inspect(tmp_path)
    assert "_parent_state" not in json.dumps(history)


def test_without_the_key_no_state_is_stored(tmp_path, monkeypatch):
    advance = start(tmp_path, monkeypatch, None)
    advance("live", iterations=2)
    state = read(tmp_path)
    assert "parent_selection" not in state["contract"]
    assert "_parent_state" not in state["results"]["live"]


def test_report_names_the_rule_only_when_set(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        start(tmp_path / "off", patch, None)
    assert "flowttd.parent_selection" not in runtime.floor_report(read(tmp_path / "off"))
    start(tmp_path / "on", monkeypatch, ps.RULE)
    report = runtime.floor_report(read(tmp_path / "on"))
    assert report["flowttd.parent_selection"]["observed"] == ps.RULE


def test_reference_explains_the_rule_and_the_opening_text_does_not():
    from pathlib import Path
    from agenticdd.marvin import prompt

    sheet = (prompt.ROOT / "FLOWTTD_REFERENCE.md").read_text()
    assert "**Parent selection.**" in sheet and "lineage-puct-v1" in sheet
    assert "lineage-puct-v1" not in prompt.load()[0]
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs/marvin-drafts/FLOWTTD_REFERENCE.md").read_bytes() == (
        prompt.ROOT / "FLOWTTD_REFERENCE.md").read_bytes()


def test_outside_designs_enter_even_after_a_first_call_that_stopped_early(tmp_path, monkeypatch):
    advance = start(tmp_path, monkeypatch, ps.RULE)
    advance("live", iterations=1)
    saved = read(tmp_path)["results"]["live"]["_parent_state"]
    outside = {k for k, (_, _, parent, seed) in saved["nodes"].items() if parent is None and not seed}
    assert saved["admitted"] is True and outside
    # Put the stored state back to what a call that stopped inside its first iteration leaves.
    parents = {parent for _, _, parent, _ in saved["nodes"].values()}
    removed = outside - parents
    assert removed
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        stored = state["results"]["live"]["_parent_state"]
        stored["admitted"] = False
        for key in removed:
            del stored["nodes"][key]
        runtime._save(db, state)
        db.commit()
    advance("live", iterations=1)
    saved = read(tmp_path)["results"]["live"]["_parent_state"]
    assert saved["admitted"] is True and removed <= set(saved["nodes"])


def test_lineage_call_keeps_private_occurrences_for_every_nonseed(tmp_path, monkeypatch):
    advance = start(tmp_path, monkeypatch, ps.RULE)
    result = advance("live", iterations=2)
    state = read(tmp_path)
    saved = state["results"]["live"]["_parent_state"]
    assert saved["representatives"] and set(saved["representatives"]) == {
        key for key, node in saved["nodes"].items() if not node[-1]
    }
    assert "_occurrence" not in json.dumps(session.public_summary(result))
    with runtime._connect(tmp_path) as db:
        runtime._hydrate(db, state, "live")
        assert set(state["_representatives"]) == set(saved["representatives"])
        assert all("_occurrence" not in json.loads(p) for p, in db.execute("SELECT row_json FROM occurrences WHERE sealed=0"))
    advance("live", iterations=1)
    assert "_representatives" not in read(tmp_path)


def test_same_class_permutations_recover_only_the_selected_public_occurrence(tmp_path):
    from agenticdd.sampling import sampling
    from agenticdd.core import ledger
    contract = dict(brief(7), discovery_protocol=6, parent_selection=ps.RULE)
    runtime.create(tmp_path, contract, development=True)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        def put(key, order, **kw):
            row = dict(key=key, object=order, score=7, valid=True, sealed=False, stage="live", recipe="r")
            row.update(kw)
            return ledger.append(db, row, batch_start=True)
        a = [0, 1, 2, 3]
        b = [1, 0, 2, 3]
        put("subset", a)
        chosen = put("subset", b)
        saved = dict(rule=ps.RULE, nodes={"subset": [2, 7, None, False]}, expansions=2, admitted=True,
                     representatives={"subset": chosen})
        state["results"]["live"] = {"_parent_state": saved}
        runtime._hydrate(db, state, "live")
        restored = {}
        ps.restore(restored, {}, saved, {r["key"]: r for r in state["eligible_rows"]},
                   representatives=state["_representatives"])
        class OrderSensitivePolicy:
            def sample_many(self, task, blob, parent, radius, seeds, *args, **kwargs):
                return [parent[seed % 4:] + parent[:seed % 4] for seed in seeds]

        def proposals(archive, seed):
            selector = ps.LineageSelector(archive, {"expansions": 2})
            result = sampling.draw_group(
                OrderSensitivePolicy(), None, None, dict(sampler="categorical", steps=64, constraints={}),
                dict(radius=.25, children=4), archive, selector, seed, 2, 0,
                lambda raw, repair, **kw: kw["origin"]["seed"], lambda: 10, stage="live", revision=3, attempt=1,
            )
            return result[0], result[-1]

        original = {"subset": dict(object=b, score=7, visits=2, best_child=7, parent=None, seed=False)}
        for seed in range(5):
            assert proposals(restored, seed) == proposals(original, seed)
        for bad in (999999, put("other", a), put("subset", a, score=8), put("subset", a, valid=False),
                    put("subset", a, sealed=True)):
            saved["representatives"]["subset"] = bad
            runtime._hydrate(db, state, "live")
            assert "subset" not in state["_representatives"]
        saved["representatives"]["subset"] = chosen
        state["refuted_keys"] = ["subset"]
        runtime._hydrate(db, state, "live")
        assert "subset" not in state["_representatives"]
