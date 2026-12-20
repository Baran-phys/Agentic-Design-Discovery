"""Sequential capture conditional on the fixed elite reference population."""

from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
import random
from statistics import variance

from agenticdd.contract import score_value
from agenticdd.move_study import _exact_e_value


def share(attempt):
    """The first n purchases spend n/(20(n+1)), including repeated recipes."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("capture requires a positive purchase number")
    return Fraction(1, 20 * attempt * (attempt + 1))


def allocation(attempt):
    return dict(attempt=attempt, alpha=str(share(attempt)))


def _signed_total(value, ordered):
    return bisect_left(ordered, value) - (len(ordered) - bisect_right(ordered, value))


def net_win(sample, reference):
    ordered = sorted(reference)
    return Fraction(sum(_signed_total(x, ordered) for x in sample), len(sample) * len(ordered))


def split_variance(rows):
    """Sample variance over 200 splits by optimizer run, including ties as zero."""
    sizes = Counter(r["root"] for r in rows)
    runs = sorted(sizes)
    if len(runs) < 2:
        raise ValueError("capture requires at least two reference runs")
    values = [score_value(r["score"]) for r in rows]
    ordered = sorted(values)
    totals = Counter()
    for r, value in zip(rows, values):
        totals[r["root"]] += _signed_total(value, ordered)
    rng = random.Random(0)
    splits = []
    for _ in range(200):
        shuffled = runs.copy()
        rng.shuffle(shuffled)
        left = shuffled[:len(runs) // 2]
        n = sum(sizes[k] for k in left)
        # Within-left comparisons cancel in pairs, even for unequal run sizes.
        splits.append(Fraction(sum(totals[k] for k in left), n * (len(rows) - n)))
    return variance(splits)


def check_margin(margin, noise_variance):
    if margin * margin < 4 * noise_variance:
        raise ValueError("capture_margin must be at least twice the reference split noise")


def calibration(state):
    rows = state["results"]["acquire"].get("elite_reference", [])
    p = state["profile"]
    if (len(rows) < p["elite_reference_min"]
            or len({r["root"] for r in rows}) < p["reference_runs_min"]):
        raise ValueError("capture requires the registered reference size and run count")
    margin = Fraction(str(state["contract"]["capture_margin"]))
    noise_variance = split_variance(rows)
    check_margin(margin, noise_variance)
    return margin, noise_variance


class Process:
    """Five exact products per direction, sharing one denominator per direction."""

    def __init__(self, margin, alpha, budget):
        if not (0 <= margin < 1 and 0 < alpha < 1 and budget > 0):
            raise ValueError("invalid margin, alpha or panel budget")
        self.alpha, self.budget = alpha, budget
        self.draws = 0
        self.decision = None
        self.counts = dict(wins=0, ties=0, losses=0)
        self._up, self._down = [1] * 5, [1] * 5
        self._up_den = self._down_den = 1
        # For margin p/q and bet b/20 the pass factor has numerator
        # 20(q-p) + b(qX+p). No division or rounding occurs at a stopping look.
        p, q = margin.numerator, margin.denominator
        self._base = 20 * (q - p)
        bets = (1, 2, 4, 7, 10)
        self._factors = {
            x: (tuple(self._base + b * (q * x + p) for b in bets),
                tuple(20 - b * x for b in bets))
            for x in (-1, 0, 1)
        }

    @property
    def wealth(self):
        return (Fraction(sum(self._up), 5 * self._up_den),
                Fraction(sum(self._down), 5 * self._down_den))

    def extend(self, stream):
        stream = iter(stream)
        while self.decision is None:
            try:
                x = next(stream)
            except StopIteration:
                return
            up, down = self._factors[x]
            self.draws += 1
            self.counts[("losses", "ties", "wins")[x + 1]] += 1
            for i in range(5):
                self._up[i] *= up[i]
                self._down[i] *= down[i]
            self._up_den *= self._base
            self._down_den *= 20
            if sum(self._up) * self.alpha.numerator >= 5 * self._up_den * self.alpha.denominator:
                self.decision = "pass"
            elif sum(self._down) * self.alpha.numerator >= 5 * self._down_den * self.alpha.denominator:
                self.decision = "worse"
            elif self.draws == self.budget:
                self.decision = "inconclusive"

    def receipt(self):
        up, down = self.wealth
        return dict(alpha=str(self.alpha), budget=self.budget, draws=self.draws,
                    counts=self.counts.copy(), decision=self.decision,
                    pass_wealth=_exact_e_value(up), worse_wealth=_exact_e_value(down))
