# Capture decision: prototype and calibration

Date: 2026-12-06. Files: `capture_decide.py` (the decision), `calibrate.py` (the check below).

## What it decides

The flow's samples are compared with the held-out elite reference on the reward, as a fast simulation is validated in particle physics.

- **Binned comparison.** Up to 12 shared reward bins. The statistic is the sum over bins of (sample fraction − reference fraction)² / reference fraction.
- **MMD** on the reward, with a Gaussian kernel whose width is the median distance between reference rewards.
- **Upper-tail deficit.** The largest amount by which the sample's upper-tail fraction falls below the reference's, over all reward thresholds. This is the "or better" check.

No asymptotic formula is used. All three thresholds come from one resampling of the reference: its runs are split in two halves, one half plays the reference, and a pseudo-panel with the panel's own structure is drawn from the other half. This is repeated 400 times.

| Decision | Condition |
|---|---|
| `pass` | binned and MMD p-values both at least 0.025 |
| `pass_shift_reported` | not within, but the upper-tail deficit is within its null range (p at least 0.05) and the upper-tail excess is larger than the deficit |
| `fail` | otherwise |
| `inconclusive` | the reference has fewer than 20 runs |

The pull table (per-bin pulls with run-resampled reference uncertainty and parent-clustered sample uncertainty) is returned for the figure. It is not used for the decision.

The validity, copy and distinct-class guards are unchanged and are applied by the caller.

## Sizes

Reference: 1,000 optimizer runs, 2 elites each. Panel: 512 parents, 1 child each.
Both matter. The information in the reference is its number of runs, and the information in the panel is its number of parents. Siblings and run-mates are near-copies.

## Calibration (150 simulated panels per row)

Rewards follow a two-level model: a run or parent effect with standard deviation 1, plus within-cluster noise of 0.3. Shifts are in units of the run-to-run standard deviation.

| Scenario | pass | pass, shift reported | fail |
|---|---|---|---|
| Perfect model | 150 | 0 | 0 |
| Perfect, 21 reward levels | 150 | 0 | 0 |
| Perfect, reference of 200 runs × 10 | 150 | 0 | 0 |
| Perfect, panel of 64 parents × 8 children | 148 | 1 | 1 |
| Shift down 0.2 | 81 | 0 | 69 |
| Shift down 0.3 | 12 | 0 | 138 |
| Shift down 0.5 | 0 | 0 | 150 |
| Shift up 0.3 | 11 | 139 | 0 |
| Shift up 1 | 0 | 150 | 0 |
| Half the spread (collapse) | 0 | 0 | 150 |
| 1.5 times the spread | 0 | 15 | 135 |

The test is conservative: a perfect model failed in 1 of 600 panels.

## Why the sizes matter (60 panels per cell; pass / shift / fail)

| Reference, panel | Perfect | Down 0.3 | Half spread |
|---|---|---|---|
| 200 runs × 10, 64 parents × 8 | 59 / 1 / 0 | 51 / 0 / 9 | 2 / 23 / 35 |
| 200 runs × 10, 512 parents × 1 | 60 / 0 / 0 | 52 / 0 / 8 | 0 / 7 / 53 |
| 500 runs × 4, 512 parents × 1 | 60 / 0 / 0 | 20 / 0 / 40 | 0 / 0 / 60 |
| 1,000 runs × 2, 512 parents × 1 | 60 / 0 / 0 | 7 / 0 / 53 | 0 / 0 / 60 |

With the current structure (first row) a collapsed model is reported as "pass, shift reported" in 23 of 60 panels.

## On real data

- With the mid-scale cube21 reference (2,082 objects from 2 runs) the decision is `inconclusive: reference has 2 runs; 20 are required`.
- With per-run best designs from the 27 runs available (21 as reference, panels drawn from the other 6): 38 pass, 1 pass with shift, 1 fail, of 40.

## Limits

- A wider reward distribution with the same centre fails, although it contains more high-reward samples. That follows from "match or beat" read as dominance at every threshold.
- Siblings are assumed no more alike than run-mates. With one child per parent this assumption is not needed.
- Checked on simulated rewards and on 27 real runs only. No full-size real reference exists yet.
- One decision takes about 0.1 s.
