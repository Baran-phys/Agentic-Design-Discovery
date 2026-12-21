"""A campaign whose problem declares a fast reward checks its bests exactly and drops refuted ones."""

import contextlib
import json

import pytest

from agenticdd.core import artifacts, exact, runtime
from agenticdd.marvin import session
from test_capture_admission import read
from test_discrete_corruption_campaign import _campaign


def start(root, monkeypatch, fast=True, refute=lambda key, score: False):
    _campaign(root, monkeypatch, "gate")
    task_class = type(runtime._task(read(root)))
    if fast:
        monkeypatch.setattr(task_class, "fast_reward", True, raising=False)
    calls = []

    def independent(contract, record, task, obj, **kwargs):
        row = task.verify(obj)
        calls.append(row["key"])
        if refute(row["key"], row["score"]):
            return {"valid": True, "key": row["key"], "score": row["score"] - 1}
        return {"valid": True, "key": row["key"], "score": row["score"] + 1}

    monkeypatch.setattr(artifacts, "independent", independent)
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
    return advance, calls


def parents(root):
    with runtime._connect(root) as db:
        return [json.loads(r)["origin"]["parent_key"] for r, in
                db.execute("SELECT row_json FROM occurrences WHERE stage='live' ORDER BY id")]


def test_bests_are_confirmed_and_shown(tmp_path, monkeypatch):
    advance, calls = start(tmp_path, monkeypatch)
    result = advance("live", iterations=2)
    state = read(tmp_path)
    got = state["exact"]
    assert got["confirmed"] >= 1 and got["refuted"] == 0 and not got["owed"]
    assert got["best"]["exact"] == got["best"]["fast"] + 1
    assert len(calls) == len(set(calls)) == got["checked"]
    assert runtime.inspect(tmp_path)["exact"] == got
    public = session.public_summary(result)["exact"]
    assert public == dict(got, best={"fast": got["best"]["fast"], "exact": got["best"]["exact"]})
    with runtime._connect(tmp_path) as db:
        best = max(json.loads(r)["score"] for r, in db.execute("SELECT row_json FROM occurrences WHERE sealed=0"))
    assert got["best"]["fast"] == best


def test_a_refuted_best_is_not_reported_and_not_a_parent_again(tmp_path, monkeypatch):
    top = {}
    advance, calls = start(tmp_path, monkeypatch, refute=lambda key, score: score == top.setdefault("score", score))
    advance("live", iterations=2)
    state = read(tmp_path)
    got = state["exact"]
    assert got["refuted"] >= 1 and got["largest_shortfall"] == 1
    refuted = set(state["refuted_keys"])
    assert refuted and refuted == set(exact.refuted_keys_of(tmp_path))
    assert got["best"] is None or got["best"]["key"] not in refuted
    before = len(parents(tmp_path))
    advance("live", iterations=2)
    assert not refuted & set(parents(tmp_path)[before:])


def test_without_the_declaration_nothing_is_checked(tmp_path, monkeypatch):
    advance, calls = start(tmp_path, monkeypatch, fast=False)
    result = advance("live", iterations=2)
    state = read(tmp_path)
    assert calls == [] and "exact" not in state and "refuted_keys" not in state
    assert "exact" not in runtime.inspect(tmp_path) and "exact" not in session.public_summary(result)
    with runtime._connect(tmp_path) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='exact_checks'").fetchone()


@contextlib.contextmanager
def observer(root, monkeypatch, check, mode="qualification"):
    """A campaign and its observer, with the sign-determinant task declared fast."""
    from test_core_host import brief

    contract = dict(brief(7), discovery_protocol=6, target=1)
    runtime.create(root, contract, development=True, mode=mode)
    with runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        task = runtime._task(state)
        monkeypatch.setattr(type(task), "fast_reward", True, raising=False)
        monkeypatch.setattr(artifacts, "independent", lambda c, r, t, obj, **kwargs: check(t.verify(obj)))
        yield db, runtime._observer(db, state, task, "acquire", "fixture", lambda: 1.0), task


MATRIX = [[1 if i == j else -1 for i in range(7)] for j in range(7)]


def test_a_confirmed_target_candidate_is_certified_with_its_exact_value(tmp_path, monkeypatch):
    with observer(tmp_path, monkeypatch, lambda row: dict(valid=True, key=row["key"], score=row["score"] + 3)) as (db, observe, task):
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        packet = json.loads(db.execute("SELECT packet FROM certificates").fetchone()[0])
        assert packet["score"] == row["score"] and packet["independent"]["score"] == row["score"] + 3


def test_a_refuted_target_candidate_gets_no_certificate_and_the_action_goes_on(tmp_path, monkeypatch):
    with observer(tmp_path, monkeypatch, lambda row: dict(valid=True, key=row["key"], score=row["score"] - 1)) as (db, observe, task):
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        assert row["valid"] and db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0
        assert db.execute("SELECT verdict, reason FROM exact_checks WHERE objkey=?",
                          (row["key"],)).fetchone() == ("refuted", "lower")


def test_reference_explains_the_fast_reward():
    from pathlib import Path
    from agenticdd.marvin import prompt

    sheet = (prompt.ROOT / "FLOWTTD_REFERENCE.md").read_text()
    assert "**Fast reward.**" in sheet and "fast reward" not in prompt.load()[0]
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs/marvin-drafts/FLOWTTD_REFERENCE.md").read_bytes() == (prompt.ROOT / "FLOWTTD_REFERENCE.md").read_bytes()


def test_a_checker_that_raises_at_the_target_refutes_and_the_action_goes_on(tmp_path, monkeypatch):
    def broken(row):
        raise RuntimeError("the exact check crashed")

    with observer(tmp_path, monkeypatch, broken) as (db, observe, task):
        row = observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        assert row["valid"] and db.execute("SELECT COUNT(*) FROM certificates").fetchone()[0] == 0
        verdict, reason = db.execute("SELECT verdict, reason FROM exact_checks WHERE objkey=?", (row["key"],)).fetchone()
        assert verdict == "refuted" and reason.startswith("error: RuntimeError")


def test_a_refuted_target_candidate_is_checked_once_and_does_not_end_a_discovery_campaign(tmp_path, monkeypatch):
    calls = []

    def lower(row):
        calls.append(row["key"])
        return dict(valid=True, key=row["key"], score=row["score"] - 1)

    with observer(tmp_path, monkeypatch, lower, mode="discovery") as (db, observe, task):
        observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")
        observe(task.encode({"matrix": MATRIX}), 1, stage="acquire")
    assert len(calls) == 1


def test_a_confirmed_target_candidate_ends_a_discovery_campaign_as_before(tmp_path, monkeypatch):
    same = lambda row: dict(valid=True, key=row["key"], score=row["score"])
    with observer(tmp_path, monkeypatch, same, mode="discovery") as (db, observe, task):
        with pytest.raises(runtime.PublicTarget):
            observe(task.encode({"matrix": MATRIX}), 0, stage="acquire")


def test_continuing_flowttd_uses_the_same_ordinary_pass_as_other_actions(tmp_path, monkeypatch):
    advance, calls = start(tmp_path, monkeypatch)
    assert 1 <= read(tmp_path)["exact"]["confirmed"] < exact.REPORTED  # one per action, at most
    advance("live", iterations=2)
    got = read(tmp_path)["exact"]
    assert 1 <= got["confirmed"] < exact.REPORTED and not got["owed"]


def test_refuted_children_still_count_in_the_flowttd_update(tmp_path, monkeypatch):
    from agenticdd.sampling import sampling as parent_sampling

    advance, calls = start(tmp_path, monkeypatch)
    advance("live", iterations=1)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        state["refuted_keys"] = ["refuted-design"]
        runtime._save(db, state)
        db.commit()
    monkeypatch.setattr(runtime.exact, "refuted_keys", lambda db: ["refuted-design"])
    draw_group = parent_sampling.draw_group

    def with_a_refuted_child(*args, **kwargs):
        result = draw_group(*args, **kwargs)
        first = next(row for _, row in result[-1] if row["valid"] and not row.get("sealed"))
        first["key"] = "refuted-design"  # this group contains a design that the exact check refuted
        return result

    monkeypatch.setattr(parent_sampling, "draw_group", with_a_refuted_child)
    before = len(parents(tmp_path))
    advance("live", iterations=3)
    with runtime._connect(tmp_path) as db:
        metrics = runtime.ledger.iteration_page(db, "live", 1, 10)
    assert len(metrics) == 3 and all(m["withheld_groups"] == 0 for m in metrics), metrics
    assert "refuted-design" not in parents(tmp_path)[before:]


def test_the_summary_for_the_mathematician_shows_the_exact_verdict(tmp_path, monkeypatch, capsys):
    from agenticdd import agent_bridge

    advance, calls = start(tmp_path, monkeypatch)
    advance("live", iterations=1)
    got = read(tmp_path)["exact"]
    agent_bridge.summary(tmp_path)
    out = capsys.readouterr().out
    assert "fast reward" in out and f"exact value {got['best']['exact']}" in out and "refuted" in out


@pytest.mark.parametrize("selector", [None, "lineage-puct-v1"])
@pytest.mark.parametrize("archived", [False, True])
def test_a_target_refuted_during_live_is_ineligible_in_the_same_call(tmp_path, monkeypatch, selector, archived):
    from agenticdd import own_problem
    from agenticdd.contract import digest
    from agenticdd.core import field, ledger, posttraining
    from agenticdd.core.profile import floor_profile
    from agenticdd.sampling import sampling

    task = own_problem.build_task(dict(NAME="toy", KIND="sequence", ALPHABET=[0, 1], LENGTH=4,
                                       REWARD_MAX=4, reward=sum, FAST_REWARD=True))({"name": "toy"})
    seed = task.verify(task.decode([[0] * 4]))
    sampler = dict(sampler="categorical", constraints={}, steps=64, local_move="none")
    recipe = dict(sampler, radius=0.25)
    cfg = dict(radius=0.25, iterations=2, children=2, groups=1)
    contract = dict(discovery_protocol=6, design_type={"name": "toy"}, constraints={}, verifier={}, target=4)
    training = [seed]
    child = [1] * 4
    if archived:
        # A first group from the score-4 parent refutes a different, already archived parent.
        training = [task.verify(task.decode([bits])) for bits in ([1]*4, [1, 1, 1, 0], [1, 0, 0, 0])]
        child = [1, 0, 0, 0]
        cfg.update(groups=3, iterations=1)
        contract["target"] = 1
        draw_group = sampling.draw_group

        def draw(*args, **kwargs):
            result = draw_group(*args, **kwargs)
            chosen = args[6]
            for i, key in enumerate(chosen.keys):
                assert chosen.q[i] == chosen._value(key)
            return result
        monkeypatch.setattr(sampling, "draw_group", draw)
    if selector:
        contract["parent_selection"] = selector
    state = dict(mode="discovery", prior=[], device="cpu", root=str(tmp_path), codec="native", revision=1,
                 live_iterations=0, invalid_reward=-1, reward_bounds=[-1, 4], contract=contract,
                 profile=dict(floor_profile(6), children=2, groups=cfg["groups"], refit_interval=25),
                 launch_recipe=recipe, frozen_recipe=recipe,
                 results=dict(screen=dict(sampler=sampler, source_fit_checkpoint="fixture", selected_checkpoint="fixture"),
                              fit=dict(checkpoint="fixture", corpus=None), capture=dict(passed=True),
                              acquire=dict(training=training, holdout=[])))
    state["results"]["capture"]["launch_digest"] = digest(sampling.launcher(state, sampler, cfg, "fixture"))
    monkeypatch.setattr(field, "load", lambda *a: b"")
    monkeypatch.setattr(field, "store", lambda *a: "fixture")
    monkeypatch.setattr(sampling, "fitted_rows", lambda s: training)
    monkeypatch.setattr(field.Policy, "sample_many",
                        lambda self, task, blob, parent, radius, seeds, *a, **kw: [[child] for _ in seeds])
    with runtime._connect(tmp_path, write=True, create=True) as db:
        ledger.initialize(db)
        db.execute("CREATE TABLE certificates(id INTEGER PRIMARY KEY, objkey TEXT, packet TEXT)")
        db.execute("CREATE TABLE session(id INTEGER PRIMARY KEY, state BLOB)")
        state["campaign"] = "synthetic"
        runtime._save(db, state)
        observe = runtime._observer(db, state, task, "live", "test", lambda: 100,
                                    lambda obj: dict(valid=True, key=task.verify(obj)["key"], score=sum(child)-1))
        posttraining.run("live", state, task, cfg, observe, lambda: 100, 123)
        assert exact.refuted_keys(db) == [task.verify(task.decode([child]))["key"]]
    if archived:
        assert parents(tmp_path)[:4] == [training[0]["key"]] * 2 + [training[1]["key"]] * 2
    else:
        assert parents(tmp_path) == [seed["key"]] * 4


def test_marvin_receives_confirmations_even_for_long_design_keys():
    from agenticdd.marvin import prompt
    for secret in ("[0,1,1,0]", "[1,0," * 5000):
        value = dict(fast_numerical=True, exact=dict(best=dict(key=secret, fast=9, exact=10), confirmed=1, refuted=2,
                                checked=3, owed=True, largest_shortfall=1),
                     best_by_stage={"live": {"score": 11}}, public_certificates=[], results={})
        summary = session.public_summary(value)
        assert summary["exact"]["best"] == {"fast": 9, "exact": 10}
        assert secret not in json.dumps(summary)
        compact = prompt.bounded(dict(summary, extra="test " * 4000))
        assert compact["exact"] == summary["exact"]
        assert compact["fast_numerical"] is True



def test_pending_children_of_refuted_nodes_keep_the_nearest_surviving_ancestor():
    from agenticdd.core import posttraining

    rows = [dict(key="gone"), dict(key="ok")]
    result = posttraining._eligible_groups([("a", rows), ("b", rows)], {"a": "b", "b": "seed"}, {"a", "b", "gone"})
    assert list(result) == [("seed", [rows[1]]), ("seed", [rows[1]])]



def test_committed_refutation_outlives_interrupted_state(tmp_path, monkeypatch):
    advance, _ = start(tmp_path, monkeypatch)
    with runtime._connect(tmp_path, write=True) as db:
        state = runtime._read(db)
        row = state["results"]["acquire"]["training"][0]
        exact.record(db, row, {"valid": False}, "refuted", "invalid", 0.1, 0)
    from agenticdd.core import posttraining
    original = posttraining.run
    def resume(action, s, *args, **kwargs):
        assert row["key"] in s["refuted_keys"]
        return original(action, s, *args, **kwargs)
    monkeypatch.setattr(posttraining, "run", resume)
    advance("live", iterations=1)
    assert row["key"] not in parents(tmp_path)

def test_interrupted_action_rebuilds_owed_without_checks(tmp_path, monkeypatch):
    from agenticdd.core import deadline
    from test_exact_deadlines import create
    from agenticdd.marvin import figures
    original = figures.ensure
    state = create(tmp_path, monkeypatch)
    monkeypatch.setattr(figures, "ensure", original)
    with runtime._connect(tmp_path, write=True) as db:
        state["prior"] = [{"matrix": MATRIX}, {}]
        state["contract"]["target"] = 999
        state["exact"] = exact.summary(db)
        runtime._save(db, state)
    monkeypatch.setattr(artifacts, "independent", lambda *a, **kw: pytest.fail("unexpected check"))
    with pytest.raises(KeyError, match="matrix"):
        runtime.advance(tmp_path, "prior", {}, 0)
    saved = read(tmp_path)
    assert saved["phase"] == "interrupted" and saved["exact"]["owed"]
    with runtime._connect(tmp_path, write=True) as db:
        saved["exact"]["owed"] = False  # Simulate the cached summary of an older version.
        runtime._save(db, saved)
        charges = list(db.execute("SELECT * FROM charges"))
    assert runtime.inspect(tmp_path)["exact"]["owed"]
    deadline.finalize(tmp_path)
    messages = []
    session.turn_open(tmp_path / "session", {}, [], lambda *a, **k: messages.append(k["content"]), "active")
    assert '"owed": true' in messages[-1]
    with runtime._connect(tmp_path) as db:
        assert list(db.execute("SELECT * FROM charges")) == charges
        assert "exact_final" not in runtime._read(db)
    resumed = runtime.recover(tmp_path, saved["revision"])
    assert resumed["phase"] == "prior" and resumed["exact"]["owed"]
