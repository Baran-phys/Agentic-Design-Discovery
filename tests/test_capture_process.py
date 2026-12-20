"""Exact, conditional capture evidence on synthetic reference runs only."""

import random
from fractions import Fraction
from statistics import variance

import pytest

from agenticdd.marvin import capture_process as cp


def test_products_for_win_tie_loss_and_unequal_lengths():
    margin = Fraction(1, 5)
    process = cp.Process(margin, Fraction(1, 40), 5)
    bets = [Fraction(g, 100) for g in (5, 10, 20, 35, 50)]
    up, down = [Fraction(1)] * 5, [Fraction(1)] * 5
    for i, x in enumerate([1, 0, -1, 0, 1], 1):
        for j, g in enumerate(bets):
            up[j] *= 1 + g * (x + margin) / (1 - margin)
            down[j] *= 1 - g * x
        process.extend([x])
        assert process.wealth == (sum(up) / 5, sum(down) / 5)
        assert process.decision == (None if i < 5 else "inconclusive")
    assert process.counts == {"wins": 2, "ties": 2, "losses": 1}


@pytest.mark.parametrize("sign,decision", [(1, "pass"), (-1, "worse")])
def test_first_crossing_ignores_batch_edges_and_stops_consuming(sign, decision):
    def fresh():
        return cp.Process(Fraction(1, 5), cp.share(1), 128)

    single, batched, entire = fresh(), fresh(), fresh()
    while not single.decision:
        assert max(single.wealth) < 40
        single.extend([sign])
    assert single.decision == decision
    assert max(single.wealth) >= 40
    stream = iter([sign] * 128)
    entire.extend(stream)
    assert len(list(stream)) == 128 - single.draws
    for _ in range(32):
        batched.extend([sign] * 4)
    for p in (entire, batched):
        assert p.receipt() == single.receipt()


def test_level_spending_telescopes_for_every_prefix():
    total = Fraction()
    for attempt in range(1, 1001):
        part = cp.share(attempt)
        assert part == Fraction(1, 20 * attempt * (attempt + 1))
        total += part
        assert total == Fraction(attempt, 20 * (attempt + 1)) < Fraction(1, 20)


def test_reference_splits_keep_runs_whole_and_treat_ties_exactly():
    groups = {"a": [1, 1], "b": [1, 2, 3], "c": [1], "d": [2], "e": [3, 1]}
    rows = [dict(root=k, score=v) for k, vs in groups.items() for v in vs]
    rng = random.Random(0)
    splits = []
    for _ in range(200):
        runs = sorted(groups)
        rng.shuffle(runs)
        a = [v for k in runs[:2] for v in groups[k]]
        b = [v for k in runs[2:] for v in groups[k]]
        splits.append(Fraction(sum((x > y) - (x < y) for x in a for y in b), len(a) * len(b)))
    assert cp.split_variance(rows[::-1]) == variance(splits)
    assert cp.net_win([Fraction(1, 3), 2], [Fraction(1, 3), 1]) == Fraction(1, 4)
    assert cp.net_win([2**60 + 1], [2**60]) == 1
    assert cp.split_variance([dict(row, score=1) for row in rows]) == 0


def test_margin_at_exact_noise_boundary():
    cp.check_margin(Fraction(1, 5), Fraction(1, 100))
    with pytest.raises(ValueError, match="twice"):
        cp.check_margin(Fraction(1, 5) - Fraction(1, 10**30), Fraction(1, 100))


def test_false_pass_rate_at_the_margin():
    # A win with probability 2/5 and a loss otherwise gives mean -1/5.
    rng = random.Random(999)
    passed = 0
    runs = 2000
    for _ in range(runs):
        process = cp.Process(Fraction(1, 5), Fraction(1, 20), 4096)
        process.extend(1 if rng.randrange(5) < 2 else -1 for _ in range(4096))
        passed += process.decision == "pass"
    assert 0 < passed <= runs // 20
