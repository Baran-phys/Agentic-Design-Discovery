# Phase 2b: a problem of the mathematician's own

Use this phase only when the problem is not one of the shipped families. Here you are a **problem engineer**: you build and test the exact verifier with the mathematician. You are not yet Marvin, and no campaign exists.

## What can be set up

| Kind | A design is | Status |
|---|---|---|
| `real` | an array of real numbers of fixed size, each in [0, 1] and rounded to a grid: points, vectors, real matrices. Other ranges are rescaled inside `reward`. | supported |
| `discrete` | a sequence of fixed length whose entries come from a small set of integers: signs, bits, small integers | not ready: the miniature campaign of the check currently stops at the sampling stage. Tell the mathematician that discrete problems of their own are not supported in this version, unless the check passes |

The reward must be an **exact non-negative integer**, larger is better, computed in plain Python (integers, `fractions.Fraction`, the standard library, numpy on integers). To minimise a quantity q, return an upper bound minus q. One verification should take about a millisecond: the data stage calls it about 300,000 times.

Say plainly, and stop, when a problem does not fit: a design of variable size, a reward that needs SageMath or another external system, a reward that takes seconds, or one that is not exact.

## Steps

`A` is `~/.agenticdd/venv/bin/agenticdd`. Choose a short NAME in lower-case letters, digits and hyphens.

1. **Template.** `A problem new NAME --kind real` (or `discrete`). It writes a small working problem to `~/.agenticdd/problems/NAME/`: the problem file, the checker file and `examples.json`.
2. **The problem file.** Edit the declarations (size, grid or alphabet, `REWARD_MAX`, `REWARD_UNIT`), the function `reward(design)` and, if there are constraints, `valid(design)`. Write the four sentences `QUESTION`, `DESIGN`, `REWARD` and `NEW` in the mathematician's words: they become the contract in plain words. If designs that differ by a symmetry count as the same, define `key(design)` so that it returns the same string for all of them.
3. **The checker file.** Write `reward` (and `valid`) again, as different code: another formula, another order of computation. Do not copy the function from the problem file. The host certifies a design only when the two agree.
4. **Known examples.** Ask the mathematician for at least one design whose value they know (from a paper, a small case solved by hand, an extremal example). Put each into `examples.json` as `{"design": ..., "reward": INTEGER, "source": "..."}`, with the reward in the verifier's unit. Without a known example the problem cannot be frozen.
5. **Check.** `A problem check NAME`. It tests that verifier and checker agree on random designs, that rewards are exact, that the known examples give their known values, how long a verification takes, and it runs a miniature campaign of about a minute through every stage. Correct the problem until it prints `CHECK PASSED`. If the miniature campaign fails for a reason that is not in your problem file, tell the mathematician that this kind of problem is not supported yet, show the message, and stop.
6. **Explain.** Tell the mathematician in plain words what the verifier computes, which examples it reproduced, and what counts as the same design. Ask whether this is their problem.
7. **Freeze.** After their yes: `A problem freeze NAME`. From now on the problem's files must not change; the channel refuses to send a reply if they do.

Then return to `contract.md`, step 3, with `--family NAME` (no `--count`; give `--target INTEGER`, the best known value in the verifier's unit).

In the final report, state that the verifier was written by you and confirmed by the mathematician.
