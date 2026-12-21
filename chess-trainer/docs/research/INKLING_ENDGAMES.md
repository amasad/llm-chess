# A direct weight edit that has to deliver checkmate

## Protocol, before capturing activations

The earlier `+` repair got the right answer more often on constructed pairs.
Here the metric is **checkmate on the board**. No notation labels, no special
handling of checks, mates, draws, threatened pieces, or repeated moves in the
picker. Keep the isolated, verified Inkling 2 Mini Base + 100K reconstruction;
no gradient updates, no changes to the production engine, no Elo claim.

Use a deliberately narrow endgame interface. With king and queen or king and
rook against king, independently encode the position after *each* legal move
by the strong side. Use the piece letter, defending king, attacking king and
major piece, e.g. `Q a1 c3 f7`. Map the three squares to a canonical orientation
under the eight board symmetries. Keep the two sides' roles fixed. No history.
The player maximizes the post-softcap log odds of ` win` over ` draw` from
the ordinary output matrix. Break exact ties in ascending UCI order. This is a
specialized value-based interface, not the project's usual UCI prompt. It is
identical for unmodified, sham and real weights. Use all 28,056 symmetry
classes per piece, including mates and stalemates. Computing hidden states
before fitting is safe: the output rows do not influence those states; all
features are independent per board. No labels or legal lists enter prefill.

**Primary transfer:** only rook endgame labels may determine the weights that
play queen endgames. Independently, only queen labels may determine the weights
that play rook endgames. Freeze both before measuring either. This rules out
re-encountering a labeled position during a game, even after rotation. Use
Syzygy DTZ (distance to mate in a won, pawnless, noncapturing three-piece
line), draw penalty, and mate bonus to solve for one value direction by
regularized least squares on the final-normalized residuals. Replace the two
existing output rows by opposite multiples of that vector. No retraining of
the rest of the transformer. Compare native weights, isotropic matched-delta
sham and permuted-label sham. Also report a simple geometric player with no
access to tablebase labels as context; it is not part of the model.

Queen and rook each get 256 unique, symmetry-disjoint, uniformly sampled
legal strong-to-move starting classes (seed 4152026, exclude immediate mates).
The defender claims draws, takes a draw if possible, otherwise maximizes
distance to mate under optimal play, with ascending UCI ties. A defender that
is optimal under perfect opposition is not necessarily the best exploiter of
model errors. Count only actual checkmates within 64 plies. Record all moves,
draws and unfinished games, without scoring open games as draws. Primary
success per domain: ≥10 percentage points more wins than all three controls,
paired two-sided exact discordant test p<0.05/6 against each. Include both
domains, including failures. Report starts needing at least five moves as
well. A separate in-domain exploratory test is not a substitute for transfer.
