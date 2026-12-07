# AgenticDD brief: 21 equal spheres in the unit cube

An example brief. It is given to Marvin verbatim (`create --brief`). The contract that the host enforces is the JSON file `examples/contracts/cube21.json`; sections 2 to 6 say the same in words.

## 1. Problem

**Title:** Packing 21 equal spheres in the unit cube.

**Question:** place 21 non-overlapping equal spheres inside the unit cube so that their common radius is as large as possible.

**Mode:** qualification. Every stage runs, whether or not the target is met. The campaign is created with the development flag, because the built-in verifier is not packaged for signing.

## 2. Design

**Design type:** point set.

**Size:** 21 centres in dimension 3, so 63 coordinates. Each coordinate is an integer number of ticks, with 10⁹ ticks to the cube side.

**Ordered or unordered:** unordered.

**Symmetries:** the 48 isometries of the cube, and relabeling of the centres.

## 3. Verifier and reward

**Verifier:** the registered task `unit-cube-packing` (count 21, dimension 3), verifier `unit-cube-grid-radius-v1`.

**Reward:** `radius_ticks`, maximize. It is the largest radius r, in ticks, at which every sphere clears every wall and every other sphere: r = min(distance from any centre to any wall, half the smallest distance between two centres).

**Exactness:** exact integer.

**Worked examples:**
- Valid: 21 of the 27 points with coordinates in {1/6, 1/2, 5/6}. The spacing is 1/3 and the wall distance is 1/6, so the radius is 1/6 of the cube side (about 166,666,666 ticks; the host computes the exact value).
- Invalid: any configuration with a coordinate outside [0, 1], or with 20 centres.

**Independent check:** `agenticdd.verification.packing.check_packing`, run in a separate interpreter.

**Repair:** none. The host projects a proposal into the cube and scores it as it is. No local move is applied.

## 4. Hard constraints

- Exactly 21 centres, each coordinate an integer in [0, 10⁹].
- `wall`: every centre is at least r from every face.
- `pair`: every two centres are at least 2r apart.

`wall` and `pair` are the named constraints Marvin may give to PCFM.

## 5. Target

**Target:** 177,162,268 ticks (radius 0.177162268). This is a reference value from earlier runs of ours, not a claim about the literature.

**Proven upper bound:** 500,000,000 ticks (trivial).

**What counts as new:** a design that is not a near-copy of a training design. Two designs are near-copies when, after the best matching of their spheres over the 48 isometries of the cube, the root-mean-square displacement per sphere is below 10⁻³ of the cube side.

## 6. Budget

**Wall time:** 24 hours.
**CPUs:** 16. The data stage runs its optimizer runs in parallel.
**GPUs:** 1.
**Marvin:** any model with tool calling.
**Unanswered questions:** after 600 seconds the default Marvin stated is applied and recorded.

If the pilot shows that this budget cannot meet the floors, the campaign stops and reports the budget that would.

## 7. Prior knowledge

- **Prior data:** none.
- **Known construction:** the lattice subset of section 3 (radius 1/6). Marvin may propose it and variants of it.
- **Structure I expect:** good packings are rigid; most spheres touch several neighbours or a wall; layered arrangements are common.
- **Suggested encoding:** the set of 21 centres, without positional encoding.
- **Not worth trying:** nothing excluded.

## 8. Waivers

None. No floor is lowered.

## 9. Reporting

Beyond the standard report:
- the radius sweep as a table of the learned, zero-field and random-edit arms;
- the number of optimizer runs behind the training, validation and reference sets;
- the capture figure and the boosting figure, with their bin tables;
- Marvin's turns per stage and the number of rejected calls.

Reaching the target is reported but is not a condition of the run.
