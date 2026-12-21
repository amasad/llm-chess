# Does a rook edit need examples from the difficult part of the game?

This is the last test of the rook specialist. Neither transfer from queens
nor transfer from short rook mates passed on starts at distance ≥25. During
development, increasing the maximum training distance changed how often we
could certify a win. A fit to *all* positive rook distances certified
12,468 of 20,461 classes at distance ≥9 with .001 ridge, including classes
whose successors were in training. It is not an independent test.

**Freeze before sampling:** retain five plies and the same pair of output
tokens. Select 256 previously unused long rook starts at distance ≥25
using seed 925611 and random orientations. Exclude every symmetry class
visited on White's turn in every previous game across all arms (including
the 512 long starts). There were 907 such unused long classes before
sampling. Do not select by any policy's score, result or proof.

Use **all distances** of positive rook teacher labels except the union
of **all legal direct successors of every new start**, including all
rotations and reflections. Fit one pair of rows on what remains, log
progress, .001 ridge, seed 92128. Reuse the opposite-piece and short-only
edits unchanged. The teacher gives no move labels, only distances.

This is same-domain supervised interpolation, not extrapolation, and
absolutely not a claim of unseen game trees. Five-ply lookahead necessarily
contains some states used in fitting; later decisions can use those too.
Report the coverage of the depth-five leaves. As a stricter local check,
evaluate the direct score on ranking the optimal move at each root, without
search or terminal features. Compare unedited, geometry and short-only.
Run the no-search policy through whole games too.

Same defender, rules, ties, and mate certificates as `QWEN_EDIT_ROOK.md`.
Primary comparison: gain at least 10 percentage points of mate delivery
and paired p < .05/11 separately versus 11 five-ply controls (native,
constant, geometry, short-only, queen-transfer, three matched randoms and
three label shuffles), and strictly more starts certified against all
legal replies and any top tie than every control. Count proofs on these
256 starts, not the full domain used in development. This protocol measures
benefit to the fixed specialist. It does not measure general chess or Elo.
Keep a complete replay record whatever happens. No additional rental.
