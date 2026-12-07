"""Calibration of capture_decide.decide.

Default sizes: reference of 1,000 runs x 2 elites; panel of 512 parents x 1 child.

Rewards follow a two-level model: a cluster effect (optimizer run, or parent)
plus within-cluster noise, restricted to the elite upper quarter by construction
of the same law for reference and panel.
"""
import sys, time, collections
import numpy as np
from capture_decide import decide

def reference(rng, runs=1000, per_run=2, between=1.0, within=0.3, ticks=1e7, levels=None):
    rows = []
    for r in range(runs):
        centre = rng.standard_normal() * between
        for v in centre + rng.standard_normal(per_run) * within:
            rows.append(dict(score=_tick(v, ticks, levels), root=f"run{r}"))
    return rows

def panel(rng, groups=512, children=1, between=1.0, within=0.3, shift=0.0, scale=1.0, ticks=1e7, levels=None):
    rows = []
    for g in range(groups):
        centre = rng.standard_normal() * between * scale + shift
        for v in centre + rng.standard_normal(children) * within * scale:
            rows.append(dict(score=_tick(v, ticks, levels), group=g, valid=True))
    return rows

def _tick(v, ticks, levels):
    if levels:
        return int(np.clip(round(v * levels / 4), -levels, levels))
    return int(round(1e8 + ticks * v))

SCENARIOS = [
    ("perfect model",                              dict(), dict()),
    ("perfect, 21 reward levels",                  dict(levels=10), dict(levels=10)),
    ("perfect, reference from 200 runs x 10",      dict(runs=200, per_run=10), dict()),
    ("perfect, panel of 64 parents x 8 children",  dict(), dict(groups=64, children=8)),
    ("shift down 0.2 sd",                          dict(), dict(shift=-0.2)),
    ("shift down 0.3 sd",                          dict(), dict(shift=-0.3)),
    ("shift down 0.5 sd",                          dict(), dict(shift=-0.5)),
    ("shift up 0.3 sd",                            dict(), dict(shift=0.3)),
    ("shift up 1 sd",                              dict(), dict(shift=1.0)),
    ("collapsed: half the spread",                 dict(), dict(scale=0.5)),
    ("wider: 1.5 times the spread",                dict(), dict(scale=1.5)),
]
if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    t0 = time.time()
    print(f"{'scenario':46s} pass  shift  fail   (of {trials})")
    for name, rk, pk in SCENARIOS:
        rng = np.random.default_rng(7)
        out = collections.Counter()
        for t in range(trials):
            d = decide(reference(rng, **rk), panel(rng, **pk), seed=t)
            out[d["decision"]] += 1
        print(f"{name:46s} {out['pass']:4d}  {out['pass_shift_reported']:5d}  {out['fail']:4d}", flush=True)
    print(f"seconds per decision: {(time.time()-t0)/(trials*len(SCENARIOS)):.2f}")
