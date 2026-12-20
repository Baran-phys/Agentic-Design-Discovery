"""The lineage rule: published PUCT selection with ancestor counts, blocking, top-2 insertion and a cap."""

import math

import pytest

from agenticdd.core.posttraining import _archive
from agenticdd.sampling import parent_selection as ps
from agenticdd.sampling.sampling import LaunchSelector


def rows(scores, prefix="s"):
    return [dict(key=f"{prefix}{i}", object=[prefix, i], score=v, valid=True) for i, v in enumerate(scores)]


def family():
    """Seeds a (10) and b (1); c (9) is a child of a, d (8) of c, e (7) of b."""
    archive = ps.seed_archive([dict(key="a", object=0, score=10, valid=True),
                               dict(key="b", object=1, score=1, valid=True)])
    for key, score, parent in (("c", 9, "a"), ("d", 8, "c"), ("e", 7, "b")):
        archive[key] = dict(object=key, score=score, visits=0, best_child=None, parent=parent, seed=False)
    return archive


def test_validate_accepts_only_the_rule():
    ps.validate(ps.RULE)
    for bad in (None, "", "puct", True, [ps.RULE]):
        with pytest.raises(ValueError, match="parent_selection"):
            ps.validate(bad)


def test_seed_archive_keeps_valid_rows_as_seeds():
    archive = ps.seed_archive([*rows([3, 4]), dict(key="x", object=0, score=9, valid=False)])
    assert set(archive) == {"s0", "s1"}
    assert archive["s1"] == dict(object=["s", 1], score=4, visits=0, best_child=None, parent=None, seed=True)


def test_priorities_are_the_registered_formula_with_expansions_as_total():
    archive = ps.seed_archive(rows([0, 20, 10]))
    archive["s1"]["visits"] = 8
    archive["s2"]["best_child"] = 15
    got = ps.LineageSelector(archive, {"expansions": 8}).priorities()
    assert got["s1"] == pytest.approx(1 + (3 / 6) * 3 / 9)
    assert got["s2"] == pytest.approx(0.75 + (2 / 6) * 3)
    assert got["s0"] == pytest.approx(0 + (1 / 6) * 3)


@pytest.mark.parametrize("seed", range(5))
def test_first_choice_on_fresh_seeds_equals_the_registered_selector(seed):
    import random

    scores = random.Random(seed).sample(range(1000), 40)
    assert (ps.LineageSelector(ps.seed_archive(rows(scores)), {"expansions": 0}).choose()
            == LaunchSelector(_archive(rows(scores))).choose())


def test_a_chosen_state_blocks_its_descendants_for_the_iteration():
    archive, memory = family(), {"expansions": 0}
    selector = ps.LineageSelector(archive, memory)
    assert selector.choose() == "a"
    archive["a"]["visits"] += 1
    second = selector.choose()
    assert second in {"b", "e"}
    archive[second]["visits"] += 1
    # Both lineages are now blocked: the blocks are cleared and the best state is chosen again.
    assert selector.choose() in set(archive)
    assert memory["expansions"] == 3


def test_a_chosen_state_blocks_its_ancestors_and_counts_a_visit_for_each():
    archive, memory = family(), {"expansions": 0}
    archive["a"]["best_child"] = archive["c"]["best_child"] = 2
    selector = ps.LineageSelector(archive, memory)
    assert selector.choose() == "d"
    archive["d"]["visits"] += 1
    assert [archive[k]["visits"] for k in "abcde"] == [1, 0, 1, 1, 0]
    assert selector.choose() in {"b", "e"}


def test_a_new_selector_starts_without_blocks():
    archive, memory = family(), {"expansions": 0}
    assert ps.LineageSelector(archive, memory).choose() == "a"
    assert ps.LineageSelector(archive, memory).choose() == "a"


def test_insert_keeps_the_two_best_new_children_of_each_group():
    archive = ps.seed_archive(rows([10, 1]))
    children = [dict(key="s0", object=0, score=10), dict(key="k3", object=3, score=3),
                dict(key="k9", object=9, score=9), dict(key="k8", object=8, score=8),
                dict(key="k9", object=9, score=9)]
    ps.insert(archive, [("s0", children), ("s1", [dict(key="k8", object=8, score=8)])])
    assert set(archive) == {"s0", "s1", "k9", "k8"}
    assert archive["k9"] == dict(object=9, score=9, visits=0, best_child=None, parent="s0", seed=False)
    assert archive["k8"]["parent"] == "s0" and archive["s0"]["seed"]


def test_cap_keeps_seeds_and_reattaches_the_children_of_a_removed_state():
    archive = ps.seed_archive([dict(key="a", object=0, score=10, valid=True),
                               dict(key="b", object=1, score=1, valid=True)])
    ps.insert(archive, [("a", [dict(key="c", object=2, score=5)])], cap=3)
    ps.insert(archive, [("c", [dict(key="g", object=3, score=20)])], cap=3)
    ps.insert(archive, [("b", [dict(key="h", object=4, score=15), dict(key="i", object=5, score=12)])], cap=3)
    assert set(archive) == {"a", "b", "g", "h", "i"}
    assert archive["g"]["parent"] == "a" and archive["h"]["parent"] == "b"


def test_admit_adds_parentless_states_under_the_cap():
    archive = ps.seed_archive(rows([10, 1]))
    ps.admit(archive, [dict(key="x", object=0, score=4), dict(key="y", object=0, score=3),
                       dict(key="s0", object=0, score=10)], cap=2)
    assert set(archive) == {"s0", "s1", "x"}
    assert archive["x"] == dict(object=0, score=4, visits=0, best_child=None, parent=None, seed=False)


def test_stored_state_restores_the_same_choices():
    def play(archive, memory, steps):
        chosen = []
        for _ in range(steps):
            selector = ps.LineageSelector(archive, memory)
            groups = []
            for _ in range(2):
                key = selector.choose()
                archive[key]["visits"] += 1
                child = dict(key=f"{key}>{memory['expansions']}", object=0,
                             score=archive[key]["score"] + 1)
                archive[key]["best_child"] = child["score"]
                groups.append((key, [child]))
                chosen.append(key)
            ps.insert(archive, groups, cap=6)
        return chosen

    seeds = rows([5, 9, 7, 1])
    archive, memory = ps.seed_archive(seeds), {"expansions": 0, "admitted": False}
    play(archive, memory, 3)
    saved = ps.dump(archive, memory)
    assert saved["rule"] == ps.RULE and saved["expansions"] == 6
    by_key = {k: dict(key=k, object=v["object"], score=v["score"], valid=True) for k, v in archive.items()}
    again, memory2 = ps.seed_archive(seeds), {"expansions": 0, "admitted": True}
    ps.restore(again, memory2, saved, by_key)
    assert again == archive and memory2 == memory
    assert play(again, memory2, 3) == play(archive, memory, 3)


def test_restore_drops_a_member_that_is_no_longer_available():
    archive, memory = family(), {"expansions": 4}
    saved = ps.dump(archive, memory)
    by_key = {k: dict(key=k, object=v["object"], score=v["score"], valid=True)
              for k, v in archive.items() if k != "c"}
    again, memory2 = ps.seed_archive([by_key["a"], by_key["b"]]), {"expansions": 0}
    ps.restore(again, memory2, saved, by_key)
    assert "c" not in again and again["d"]["parent"] == "a" and memory2["expansions"] == 4


def test_clearing_the_blocks_changes_the_choice():
    archive = ps.seed_archive([dict(key="a", object=0, score=10, valid=True),
                               dict(key="b", object=1, score=1, valid=True)])
    archive["a"].update(visits=5, best_child=1)
    archive["c"] = dict(object=2, score=9, visits=0, best_child=None, parent="a", seed=False)
    selector = ps.LineageSelector(archive, {"expansions": 0})
    assert selector.choose() == "c"
    archive["c"]["visits"] += 1
    assert selector.choose() == "b"
    archive["b"]["visits"] += 1
    # Every state is blocked. Without clearing, the first state in order ("a") would be taken.
    assert selector.choose() == "c"


def test_total_is_the_number_of_expansions_not_the_sum_of_visits():
    archive = ps.seed_archive(rows([0, 20, 10]))
    archive["s1"]["visits"] = 8
    got = ps.LineageSelector(archive, {"expansions": 3}).priorities()
    assert got["s1"] == pytest.approx(1 + (3 / 6) * 2 / 9)
    assert got["s2"] == pytest.approx(0.5 + (2 / 6) * 2)


def test_priorities_follow_an_ancestor_visit_within_the_iteration():
    archive, memory = family(), {"expansions": 0}
    archive["a"]["best_child"] = archive["c"]["best_child"] = 2
    selector = ps.LineageSelector(archive, memory)
    assert selector.choose() == "d"
    archive["d"]["visits"] += 1
    archive["d"]["best_child"] = 3
    got, bonus = selector.priorities(), math.sqrt(2) / 2
    assert got["a"] == pytest.approx(1 / 9 + (5 / 15) * bonus)
    assert got["c"] == pytest.approx(1 / 9 + (4 / 15) * bonus)
    assert got["d"] == pytest.approx(2 / 9 + (3 / 15) * bonus)


def test_stored_state_remembers_whether_outside_designs_entered():
    for flag in (False, True):
        saved = ps.dump(ps.seed_archive(rows([5, 9])), {"expansions": 3, "admitted": flag})
        memory = {"expansions": 0, "admitted": not flag}
        assert ps.restore(ps.seed_archive(rows([5, 9])), memory, saved, {})
        assert memory == {"expansions": 3, "admitted": flag}


def test_restore_preserves_selected_permutation_priorities_and_legacy_behavior():
    seed = rows([1, 2])
    original = dict(key="a", score=10, valid=True, object=[0, 1, 2, 3], _occurrence=2)
    chosen = dict(original, object=[1, 0, 2, 3], _occurrence=3)
    archive = ps.seed_archive(seed)
    ps.insert(archive, [("s0", [chosen])])
    ps.insert(archive, [("a", [dict(chosen, key="b", _occurrence=4)])])
    memory = dict(expansions=3, admitted=True)
    archive["a"].update(visits=2, best_child=10)
    saved = ps.dump(archive, memory)
    assert saved["representatives"] == {"a": 3, "b": 4}
    fallback = {"a": original, "b": dict(chosen, key="b", _occurrence=4)}
    restored, counts = ps.seed_archive(seed), {}
    assert ps.restore(restored, counts, saved, fallback, representatives=dict(fallback, a=chosen))
    assert restored == archive and memory == counts
    one, two = ps.LineageSelector(archive, memory), ps.LineageSelector(restored, counts)
    for _ in range(10):
        assert one.priorities() == two.priorities()
        assert one.choose() == two.choose()
    missing = ps.seed_archive(seed)
    ps.restore(missing, {}, saved, fallback, representatives={"b": fallback["b"]})
    assert "a" not in missing and missing["b"]["parent"] == "s0"
    legacy = ps.seed_archive(seed)
    saved.pop("representatives")
    ps.restore(legacy, {}, saved, fallback)
    assert legacy["a"]["object"] == original["object"]
