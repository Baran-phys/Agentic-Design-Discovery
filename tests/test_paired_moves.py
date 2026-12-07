"""Contract-level tests for a separately budgeted proposal trial on a frozen parent law."""

from copy import deepcopy
from fractions import Fraction

import pytest

from agenticdd import paired_moves
from agenticdd.contract import digest


class Numbers:
    def validate(self, repair, constraints):
        assert constraints == {} and set(repair) <= {"offset"}

    def decode(self, raw):
        # Deliberately lossy. Identity must never take this round trip through an object.
        return {"numbers": [int(raw)]}

    def encode(self, obj):
        return obj["numbers"][0]

    def repair(self, raw, settings, seed):
        return {"numbers": [int(10 * raw) + settings.get("offset", 0)]}

    def admissible(self, obj, constraints):
        return obj["numbers"][0] >= 0

    def verify(self, obj):
        n = obj["numbers"][0]
        return dict(
            valid=True,
            object=obj,
            key=str(n),
            score=str(Fraction(n, 3)) if n % 3 else n // 3,
            witness={"integer": n},
        )

    @property
    def local_moves(self):
        return {"shift": lambda parent, raw, seed: raw + 1}


class Draws:
    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero):
        assert checkpoint == b"fixed" and not zero
        return 2.5


class Store:
    def get(self, checkpoint):
        assert checkpoint == "checkpoint-hash"
        return b"fixed"


def args(kind="best_score", start=1):
    contract = dict(
        version="v",
        task={"name": "numbers"},
        seed=101,
        constraints={},
        repair={},
        invalid_reward=-1,
        costs=dict(sample_step=2, repair_verify=3, verify=2),
        quality_bar=8,
        terminal_utility=dict(kind=kind, target=20 if kind != "first_witness" else 1),
    )
    snapshot = dict(
        checkpoint="checkpoint-hash",
        sampler=dict(sampler="midpoint", steps=1),
        parents=[{"object": {"numbers": [1]}, "key": "1"}, {"object": {"numbers": [2]}, "key": "2"}],
        utility_before=start,
        known_class_hashes=[],
    )
    return dict(
        contract=contract,
        snapshot=snapshot,
        recipe=dict(radius=0.5, group_size=2),
        task=Numbers(),
        policy=Draws(),
        store=Store(),
        allowance=25,
        program={"edits": []},
        stream="11" * 16,
    )


def quote(kwargs):
    return paired_moves.quote(**{k: v for k, v in kwargs.items() if k not in ("store", "policy", "stream")})


def test_identity_reproduces_untouched_fractional_draws_and_fresh_paired_streams():
    a = args()
    original = deepcopy(a["snapshot"])
    price = quote(a)
    out = paired_moves.run_pair(**a)
    assert price["total_reservation"] == 50 and price["per_arm_allowance"] == 25
    assert out["complete"] and out["paired_gain_difference"] == 0 and out["charged"] == 44
    for name in ("control", "proposal"):
        arm = out[name]
        assert (arm["utility"], arm["gain"], arm["charged"], arm["remaining"]) == ("25/3", "22/3", 22, 3)
        assert [r["raw"] for r in arm["receipts"]] == [2.5] * 4
        assert [r["repaired"] for r in arm["receipts"]] == [{"numbers": [25]}] * 4
        assert len(arm["certificates"]) == 1
    assert out["control"]["receipts"] == out["proposal"]["receipts"]
    assert a["snapshot"] == original
    assert paired_moves.run_pair(**a) == out
    fresh = paired_moves.run_pair(**dict(a, stream="22" * 16))
    assert {r["seed"] for r in out["control"]["receipts"]}.isdisjoint(
        r["seed"] for r in fresh["control"]["receipts"]
    )
    assert [r["parent_key"] for r in out["control"]["receipts"]][::2] == [
        r["parent_key"] for r in out["control"]["receipts"]
    ][1::2]


@pytest.mark.parametrize(
    "kind,start,known,want",
    [
        ("new_classes", 2, [], 3),
        ("new_classes", 2, [digest("25")], 2),
        ("first_witness", 0, [], 1),
        ("first_witness", 1, [], 1),
    ],
)
def test_exact_snapshot_utility_includes_start_known_hashes_and_deduplication(kind, start, known, want):
    a = args(kind, start)
    a["snapshot"]["known_class_hashes"] = known
    out = paired_moves.run_pair(**a)
    for arm in (out["control"], out["proposal"]):
        assert arm["utility"] == want and arm["gain"] == want - start
        assert len(arm["certificates"]) == want - start


def test_signed_current_move_and_repair_are_part_of_both_arms():
    a = args()
    a["contract"]["local_actions"] = {"chosen": {"move": "shift", "repair": {"offset": 4}, "cost": 6}}
    a["recipe"]["local_action"] = "chosen"
    out = paired_moves.run_pair(**a)
    for arm in (out["control"], out["proposal"]):
        r = arm["receipts"][0]
        assert r["move_output"] == 3.5 and r["repaired"] == {"numbers": [39]} and arm["utility"] == 13
        assert r["charged"] == 10
    a["recipe"]["local_action"] = "absent"
    with pytest.raises(ValueError):
        quote(a)


def test_scoped_public_target_stops_at_matched_boundary_and_disables_inference():
    a = args()
    a["contract"]["terminal_utility"].update(target=8, stop_scope="any_public_hit")
    out = paired_moves.run_pair(**a)
    assert not out["complete"]
    for arm in (out["control"], out["proposal"]):
        assert arm["target_reached"] and len(arm["receipts"]) == 1
        assert arm["certificates"][0]["object"] == {"numbers": [25]}


def test_registered_checker_disagreement_never_creates_a_certificate(monkeypatch):
    from agenticdd import admission

    a = args()
    a["task"].admission = {"installation": "site"}
    monkeypatch.setattr(
        admission, "independent_replay", lambda spec, site, objects: [{"valid": False} for obj in objects]
    )
    out = paired_moves.run_pair(**a)
    assert not out["complete"]
    for arm in (out["control"], out["proposal"]):
        assert arm["utility"] == 1 and not arm["certificates"]
        assert arm["failures"] and arm["receipts"][0]["failure"]["stage"] == "certificate"
        assert arm["receipts"][0]["charged"] == 7


def test_more_expensive_candidate_has_same_opportunity_and_fewer_draws():
    a = args()
    a["allowance"] = 48
    a["program"] = {
        "edits": [{"path": ["numbers", 0], "value": ["add", ["get", "candidate", "numbers", 0], 3]}]
    }
    price = quote(a)
    assert price["work_bound"] == 8 and price["draw_reservation"] == {"control": 7, "proposal": 15}
    out = paired_moves.run_pair(**a)
    current, proposed = out["control"], out["proposal"]
    assert current["utility"] == "25/3" and proposed["utility"] == "50/3"
    assert out["paired_gain_difference"] == "25/3"
    assert (len(current["receipts"]), current["charged"], current["remaining"]) == (8, 42, 6)
    assert (len(proposed["receipts"]), proposed["work"], proposed["charged"], proposed["remaining"]) == (
        3,
        24,
        41,
        7,
    )
    for c, p in zip(current["receipts"], proposed["receipts"]):
        assert [c[k] for k in ("parent", "seed", "raw", "repair_seed")] == [
            p[k] for k in ("parent", "seed", "raw", "repair_seed")
        ]
        assert p["repair_input"] == 5 and p["repaired"] == {"numbers": [50]}
    with pytest.raises(ValueError, match="one complete draw"):
        quote(dict(a, allowance=14))


def test_paid_invalid_proposals_carry_real_work_and_no_verifier_charge():
    a = args()
    a["program"] = {"edits": [{"path": ["absent"], "value": 1}]}
    out = paired_moves.run_pair(**a)
    candidate = out["proposal"]
    assert candidate["utility"] == 1 and not candidate["certificates"]
    assert out["complete"] and out["paired_gain_difference"] == "-22/3"
    assert candidate["work"] == 12 and candidate["failures"] == 4
    for row in candidate["receipts"]:
        assert row["failure"]["stage"] == "proposal" and row["work"] == 3 and row["charged"] == 5


def test_identical_nonempty_edit_preserves_raw_draw():
    a = args()
    a["program"] = {"edits": [{"path": ["numbers", 0], "value": 2}]}
    out = paired_moves.run_pair(**a)
    assert out["paired_gain_difference"] == 0 and out["proposal"]["work"] > 0
    assert all(r["repair_input"] == 2.5 for r in out["proposal"]["receipts"])


def test_absent_record_uses_exact_failure_floor_for_gain():
    a = args(start=None)
    out = paired_moves.run_pair(**a)
    assert out["proposal"]["gain"] == "28/3"


def test_unknown_recipe_field_cannot_be_ignored():
    a = args()
    a["recipe"]["typo_radius"] = 0.1
    with pytest.raises(ValueError):
        quote(a)


def test_driver_detects_a_sampler_that_ignores_the_paired_seed():
    class Unmatched(Draws):
        calls = 0

        def sample(self, *args, **kwargs):
            self.calls += 1
            return 2.5 + self.calls

    out = paired_moves.run_pair(**dict(args(), policy=Unmatched()))
    assert not out["complete"]
    assert out["pair_failure"] == {"stage": "matched_inputs", "index": 0}
    assert out["control"]["receipts"][0]["raw"] != out["proposal"]["receipts"][0]["raw"]


def test_repair_infrastructure_error_is_not_an_observed_loss():
    class Crash(Numbers):
        def repair(self, raw, settings, seed):
            raise RuntimeError("disconnected worker")

    out = paired_moves.run_pair(**dict(args(), task=Crash()))
    assert not out["complete"]
    for arm in (out["control"], out["proposal"]):
        assert len(arm["receipts"]) == 1
        assert arm["receipts"][0]["failure"]["kind"] == "execution_error"


def test_rejected_encoding_shape_cannot_be_silently_repaired():
    class BadEncoder(Numbers):
        shape = (1, 1)

        def encode(self, obj):
            return [[obj["numbers"][0], 0]]

        def decode(self, raw):
            return {"numbers": [int(raw[0][0])]}

        def repair(self, raw, settings, seed):
            return {"numbers": [int(raw[0][0])]}

    class ArrayDraw(Draws):
        def sample(self, *args, **kwargs):
            return [[2.5]]

    a = args()
    a.update(task=BadEncoder(), policy=ArrayDraw(), program={"edits": [{"path": ["numbers", 0], "value": 4}]})
    out = paired_moves.run_pair(**a)
    assert out["complete"]
    assert out["proposal"]["failures"] == len(out["proposal"]["receipts"])
    assert all(r["failure"]["stage"] == "encode" for r in out["proposal"]["receipts"])
    assert all(r["repair_input"] == [[4, 0]] for r in out["proposal"]["receipts"])


def test_sampling_crash_bills_only_attempted_sampling():
    class Crash(Draws):
        def sample(self, *args, **kwargs):
            raise RuntimeError("inference failed")

    out = paired_moves.run_pair(**dict(args(), policy=Crash()))
    assert not out["complete"]
    for arm in (out["control"], out["proposal"]):
        assert arm["charged"] == 2
        assert arm["receipts"][0]["charges"] == {
            "sampling": 2,
            "move_repair": 0,
            "program": 0,
            "certificate": 0,
        }


def test_package_move_that_precedes_failed_vm_is_still_paid():
    a = args()
    a["contract"]["local_actions"] = {"chosen": {"move": "shift", "repair": {"offset": 4}, "cost": 6}}
    a["recipe"]["local_action"] = "chosen"
    a["program"] = {"edits": [{"path": ["absent"], "value": 1}]}
    row = paired_moves.run_pair(**a)["proposal"]["receipts"][0]
    assert row["charges"] == {"sampling": 2, "move_repair": 6, "program": 3, "certificate": 0}
    assert row["charged"] == 11 and "repaired" not in row
