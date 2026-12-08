# Phase 2b: a problem of the mathematician's own

Use this phase only when the problem is not one of the shipped families. Here you are a **problem engineer**: you build and test the exact verifier with the mathematician. You are not yet Marvin, and no campaign exists.

## What can be set up

| Kind | A design is | The function `reward` receives |
|---|---|---|
| `real` | an array of real numbers of fixed size, each in [0, 1] and rounded to a grid: points, vectors, real matrices. Other ranges are rescaled inside `reward`. | a list of points, each a tuple of integers (ticks) |
| `sequence` | a sequence of fixed length whose entries come from a small set of integers: signs, bits, words, codes, a 0/1 or sign matrix written row by row | the list of entries |
| `graph` | a graph on n labelled vertices (n at most 45), or a colouring of all pairs of vertices with a few colours | the symmetric matrix as a list of lists |
| `permutation` | a permutation of 0, ..., n - 1 (n at most 256). Also a subset of k out of n elements: the first k entries of the permutation | the list p, with p[i] the image of i |

Choose the kind by the object, not by convenience. A subset is a `permutation` (first k entries), not a 0/1 `sequence` with a size constraint: almost no random 0/1 sequence has exactly k ones, and the search starts from random designs. For the same reason, a constraint that few random designs satisfy goes into the reward as a penalty, not into `valid`: the check fails when fewer than a tenth of random designs are valid.

Two properties of the discrete kinds to tell the mathematician when they matter:

- A graph is searched as a **labelled** graph. Two drawings of the same graph with other vertex names count as different designs unless you define `key(design)` so that it returns the same string for both (for example a canonical form for small n).
- A permutation is generated through its Lehmer code (digit i counts the later entries that are smaller than entry i). Every code is a permutation, so no generated design is invalid. A small change of the code moves one element and keeps the relative order of the others; rewards that depend on relative order suit it better than rewards that depend on which exact position each element takes.

**The reward** is by default an **exact non-negative integer**, larger is better, computed in plain Python (integers, `fractions.Fraction`, the standard library, numpy on integers). To minimise a quantity q, return an upper bound minus q. With two quantities, ask the mathematician which comes first and return primary × (bound of the secondary + 1) + secondary, so that the first always decides. One verification should take about a millisecond, at most 20 ms: the data stage calls it about 300,000 times.

**A numerical reward** (floating point, an eigenvalue, an inner optimisation) is allowed: put `NUMERICAL = True` into the problem file and return a number. It is rounded to 6 decimals. The checker is a second computation of the same number and may differ by `CHECK_TOLERANCE` (default: one unit of the sixth decimal; set it larger, in the reward's unit, when the reward comes from an inner optimisation). The reward must be deterministic: fix every random seed inside `reward`. Tell the mathematician before the contract, and write in the final report, that the values of such a campaign are **numerical: computed, not certified**. The plain-word contract and the summary say so too.

Say plainly, and stop, when a problem does not fit: a design of variable size, a reward that needs SageMath or another external system, or a reward that takes longer than about 20 ms.

## Steps

`A` is the command `agenticdd`, by the full path that `agenticdd doctor` printed. Choose a short NAME in lower-case letters, digits and hyphens.

1. **Template.** `A problem new NAME --kind real` (or `sequence`, `graph`, `permutation`). It writes a small working problem to `~/.agenticdd/problems/NAME/`: the problem file, the checker file and `examples.json`.
2. **The problem file.** Edit the declarations (size; grid, alphabet or edge values; `REWARD_MAX`, `REWARD_UNIT`), the function `reward(design)` and, if there are constraints, `valid(design)`. Write the four sentences `QUESTION`, `DESIGN`, `REWARD` and `NEW` in the mathematician's words: they become the contract in plain words. If designs that differ by a symmetry count as the same, define `key(design)` so that it returns the same string for all of them.
3. **The checker file.** Write `reward` (and `valid`) again, as different code: another formula, another order of computation. Do not copy the function from the problem file. The host certifies a design only when the two agree.
4. **Known examples.** Ask the mathematician for at least one design whose value they know (from a paper, a small case solved by hand, an extremal example). Put each into `examples.json` as `{"design": ..., "reward": INTEGER, "source": "..."}`, with the reward in the verifier's unit (for a numerical reward, the number itself). The design has the form of the template's example: `{"entries_ticks": ...}`, `{"values": ...}`, `{"edges": ...}` (one entry per pair of vertices in the order 01, 02, ..., 12, 13, ...) or `{"permutation": ...}`. Without a known example the problem cannot be frozen.
5. **Check.** `A problem check NAME`. It tests that verifier and checker agree on random designs, that rewards are exact (or, for a numerical reward, deterministic), that the known examples give their known values, how long a verification takes, and it runs a miniature campaign of about a minute through every stage. Correct the problem until it prints `CHECK PASSED`. If the miniature campaign fails for a reason that is not in your problem file, tell the mathematician that this kind of problem is not supported yet, show the message, and stop.
6. **Explain.** Tell the mathematician in plain words what the verifier computes, which examples it reproduced, and what counts as the same design. Ask whether this is their problem.
7. **Freeze.** After their yes: `A problem freeze NAME`. From now on the problem's files must not change; the channel refuses to send a reply if they do.

Then return to `contract.md`, step 3, with `--family NAME` (no `--count`; give `--target INTEGER`, the best known value in the verifier's unit; for a numerical reward, the value times 10^6, rounded).

In the final report, state that the verifier was written by you and confirmed by the mathematician, and, for a numerical reward, that the values are computed and not certified.
