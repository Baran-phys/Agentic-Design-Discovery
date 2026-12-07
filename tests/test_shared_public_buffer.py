import sqlite3

from agenticdd import shared_buffer


def row(k, score=20, root="independent"):
    return dict(valid=True, key=k, object={"x":k}, witness={"v":score}, score=score, root=root)


def test_occurrences_preserve_attribution_and_only_public_training_is_reused():
    db=sqlite3.connect(":memory:")
    s={"contract":{"discovery_protocol":3,"constraints":{},"terminal_utility":{"arm":"nft"}},
       "training_validation":{"heldout_roots":["vroot"],"heldout_keys":["v"]},
       "data":{"train":[row("t"),row("v",root="vroot")],"reference":[row("sealed")]},
       "arms":{"nft":{"archive":{},"promoted":{}}, "frozen":{"archive":{},"promoted":{}}}}
    task=type("Task",(),{"admissible":lambda self,obj,constraints: True})()
    shared_buffer.initialize(s,db,task,None)
    shared_buffer.add(s,db,task,"capture","zero_field",4,[row("winner",36),row("winner",36),row("v"),row("sealed"),row("v2",root="vroot")])
    candidates=shared_buffer.training_candidates(s,"nft")
    assert [r["key"] for r in candidates] == ["winner"]
    assert s["arms"]["nft"]["archive"]["winner"]["origin"]["arm"]=="zero_field"
    assert not shared_buffer.training_candidates(s,"frozen")
    assert not s["arms"]["frozen"]["archive"]
    occurrences=shared_buffer.page(db,0,50)["rows"]
    assert sum(r.get("key")=="winner" for r in occurrences)==2
    assert {r["offset"] for r in occurrences if r.get("key")=="winner"}=={0,1}
    assert all(r["stage"]!="reference" for r in occurrences)
    assert all("object" not in r and "key" not in r for r in occurrences if r.get("withheld"))


def test_search_buffer_coordinates_replay_from_the_public_arm_action_page():
    import json
    from types import SimpleNamespace
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE actions(id INTEGER PRIMARY KEY, arm TEXT, body BLOB)")
    state = {"contract":{"discovery_protocol":3,"constraints":{}}, "data":{"train":[],"reference":[]},
             "training_validation":{"heldout_roots":[],"heldout_keys":[]}, "arms":{}}
    task = SimpleNamespace(admissible=lambda obj, constraints: True)
    shared_buffer.initialize(state, db, task, None)
    sample=dict(valid=True, repaired=1, key="x", verified_score=3, witness={}, iteration=0, group=0, occurrence=0)
    for arm in ("nft", "frozen", "nft", "frozen"):
        db.execute("INSERT INTO actions(arm,body) VALUES (?,?)", (arm, json.dumps(sample)))
    shared_buffer.publish(state,db,task,{"action":"search","revision":4},None,0,2)
    rows=shared_buffer.page(db,0,10)["rows"]
    assert [(r["arm"],r["offset"]) for r in rows] == [("nft",1),("frozen",1)]
    assert [r["action_id"] for r in rows] == [3,4]
