# Brief: Heilbronn's triangle problem, 13 points in the unit square

**Question.** Place 13 points in the unit square so that the smallest triangle spanned by any three of them is as large as possible.

**Design.** 13 points; each coordinate is an integer number of ticks, with 10⁷ ticks to the side of the square. The points are unordered. Designs that differ by a symmetry of the square (the 8 rotations and reflections) or by relabeling count as the same.

**Reward.** Twice the area of the smallest triangle, in ticks squared: an exact integer, to be maximised. Reward / (2 · 10¹⁴) is the smallest triangle area. Three collinear points give reward 0.

**Verifier.** `heilbronn-min-triangle-v1`, with an independent checker. There is no repair: a proposal is projected into the square, rounded to the grid and scored as it is.

**Target.** 5,403,983,333,822 (area 0.0270199), the best value reported for 13 points (Karpov; see Erich Friedman's Packing Center and MathWorld). Reaching it would match the literature; it would not be a discovery. Every stage runs whether or not the target is met.

**What counts as new.** A design that is not a near-copy of a training design: after the best matching of the points over the symmetries of the square, the root-mean-square displacement per point exceeds 1/1000 of the side.

**Prior knowledge.** None is supplied. Good configurations are known to have many triangles of nearly equal smallest area, and points on the boundary of the square.

**Budget.** As in the contract. This is a development campaign under the tutorial floors.
