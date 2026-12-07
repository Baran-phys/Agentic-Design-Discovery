"""Selection, group credit and repaired-distribution diagnostics."""

import math
from fractions import Fraction

import numpy as np

from agenticdd.contract import score_value


def qualifying_class_reward(valid, score, key, parent_key, known_keys, quality_bar):
    """Binary utility relative to source and archive keys fixed before collecting the batch."""
    return int(
        valid and key is not None and key != parent_key and key not in known_keys
        and score_value(score) >= score_value(quality_bar)
    )


def labels(rewards):
    """Adaptive empirical entropic tilt, affinely centered for the bounded NFT label."""
    if len(rewards) < 2:
        raise ValueError("Group credit needs at least two actions")
    rewards = list(map(score_value, rewards))
    lo, hi = min(rewards), max(rewards)
    if lo == hi:
        return [0.5] * len(rewards)
    # Subtract exact integers before converting: large offsets cannot erase real differences.
    shifted = np.array([(x - hi) / (hi - lo) for x in rewards], dtype=np.float64)
    count = len(rewards)

    def weights(beta):
        w = np.exp(beta * shifted)
        return w / w.sum()

    def divergence(q):
        positive = q[q > 0]
        return float(positive @ np.log(count * positive))

    lower, upper = 0.0, 1.0
    target = math.log(2)
    # With many tied maxima the information target is unattainable. Use the limiting tilt.
    if math.log(count / np.count_nonzero(shifted == 0)) <= target:
        q = (shifted == 0) / np.count_nonzero(shifted == 0)
    else:
        while divergence(weights(upper)) < target:
            upper *= 2
        for _ in range(60):
            mid = (lower + upper) / 2
            if divergence(weights(mid)) < target:
                lower = mid
            else:
                upper = mid
        q = weights(upper)
    centered = q - q.mean()
    return (0.5 + 0.5 * centered / np.abs(centered).max()).tolist()


def select_parent(archive):
    ranked = sorted(archive, key=lambda k: (-score_value(archive[k]["score"]), k))
    visits = sum(value["visits"] for value in archive.values())
    high, low = (score_value(archive[k]["score"]) for k in (ranked[0], ranked[-1]))
    scale = (high - low) or 1
    normalizer = len(ranked) * (len(ranked) + 1) / 2

    def priority(item):
        rank, key = item
        entry = archive[key]
        prior = (len(ranked) - rank) / normalizer
        q = entry["best_child"] if entry["best_child"] is not None else entry["score"]
        return (score_value(q) - low) / scale + prior * math.sqrt(1 + visits) / (1 + entry["visits"])

    return max(enumerate(ranked), key=priority)[1]


def distribution(source, draws, task, invalid_reward, *, reward_only=False):
    """Shared bins over all observations; biased Gaussian MMD on at most 256 evenly spaced rows."""
    from scipy.spatial.distance import cdist, pdist

    a = [score_value(r["score"]) for r in source]
    b = [score_value(r["score"] if r["valid"] else invalid_reward) for r in draws]
    origin = min(min(a), min(b))
    span = max(max(a), max(b)) - origin
    power = span.numerator.bit_length() - span.denominator.bit_length() if span else 0
    unit = Fraction(2) ** (min(0, power) if power < 0 else max(0, power - 44))

    def offsets(values):
        return [float((v - origin) / unit) for v in values]

    ar, br = offsets(a), offsets(b)
    edges = np.histogram_bin_edges(ar + br, bins=10)
    source_counts = np.histogram(ar, edges)[0]
    counts = np.histogram(br, edges)[0]

    def features(row):
        reward = float((score_value(row["score"]) - origin) / unit)
        if reward_only:
            return [reward]
        return [reward, *getattr(task, "features", lambda obj: [])(row["object"])]

    indices = lambda n: np.linspace(0, n - 1, min(n, 256), dtype=int)
    ref = np.array([features(source[i]) for i in indices(len(source))], dtype=float)
    cand = np.array(
        [
            features(draws[i])
            if draws[i]["valid"]
            else [float((score_value(invalid_reward) - origin) / unit)] + [0.0] * (ref.shape[1] - 1)
            for i in indices(len(draws))
        ],
        dtype=float,
    )
    scale = ref.std(axis=0)
    scale[scale == 0] = 1
    ref = ref / scale
    cand = cand / scale
    ds = pdist(ref, "sqeuclidean")
    positive = ds[ds > 0]
    bandwidth = float(np.median(positive)) if len(positive) else 1.0

    def kernel(x, y):
        return np.exp(-cdist(x, y, "sqeuclidean") / (2 * bandwidth)).mean()

    return {
        **({"metric_space": "verified_reward"} if reward_only else {}),
        "score_origin": int(origin) if origin.denominator == 1 else str(origin),
        "score_unit": int(unit) if unit.denominator == 1 else str(unit),
        "bin_edges": edges.tolist(),
        "source_counts": source_counts.tolist(),
        "counts": counts.tolist(),
        "histogram_tv": float(np.abs(counts / len(b) - source_counts / len(a)).sum() / 2),
        "mmd_squared": float(max(0, kernel(ref, ref) + kernel(cand, cand) - 2 * kernel(ref, cand))),
        "mmd_rows": [len(ref), len(cand)],
        "bandwidth_squared": bandwidth,
    }
