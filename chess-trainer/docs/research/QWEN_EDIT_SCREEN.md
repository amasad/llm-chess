# Which mistake is worth an edit in Qwen?

16 December 2026. Offline screen, **not** a promotion test. Freeze before
scoring the earlier games. The live three-piece outcome counts and the late
98-position failure pack have already been inspected.

## Question

The Inkling result came from teaching the output projection to value the
board *after* a move. Qwen normally scores an entire move, including its
terminating newline. Does it finish spelling a move that simply gives away
the moving piece? The source of information for a possible intervention is
the state **after the last UCI character**, before that newline. This state
has seen the candidate and all the real moves leading to the position.

The existing blanket hang filter lost 78 ladder points. A sacrifice can be
good chess. Do not turn that filter on; measure how high the false-positive
cost would be before committing to a learning target.

## Selection and controls

* Require the pinned Commscale5 sampler, matching recorded guard settings,
  and no fallback. Treat the last 199 such games as discovery (the source
  window for the 98 failures). Use **earlier** games for the separate check.
  This archive has been used for other research. It is not new human traffic.
* Look after the 12-ply randomized opening. A flag requires a **legal** reply
  taking the newly moved piece and gaining at least three pawn units after
  the initial capture and the best immediate legal recapture on that square.
  Use 1/3/3/5/9 units. Include checks; do not model promotions or en passant
  as ordinary trades. Do not count castling as a rook move. The test measures
  a short material sequence, not a forced tactical loss.
* Count all exposures, but score only the first eligible flag per earlier
  game, excluding aborts, duplicate games, positions and opponent lines,
  overlaps with the late window and decisions outside the current guard set.
  Report actual replies and results separately from counterfactuals.
* Stockfish 17, one thread, 16 MiB hash, fresh game at each call, 40,000
  nodes for each of (i) best play from the starting board, (ii) after the
  actual move, (iii) after the specified most profitable capture. Cap at
  ±1,000 cp from Qwen's perspective, including mates; retain mate distances.
  Require an actual root advantage in [100,900] cp for the primary conversion
  slice. Count ≥300 cp lost, ≥300 cp lost even against the specified capture,
  and ≤50 cp lost (possible good sacrifices). No assumption that a match
  loss was caused by one move. No optimizer, remote scoring, or live changes.
* For a collateral check, apply the same flag to the separately collected
  November 120-position pack with archived full legal scores. Keep the
  current mate/draw guards and argmax ordering. Compare unchanged, the
  broad material filter and removing only these flags. If all remaining
  moves are flagged, keep the best. Count flips, gains, harms and 300 cp
  tail events on the frozen multi-PV labels. This is a **rule comparator**,
  not a simulation of edited weights or a rating.

## Decision

Advance to a candidate-specific diagnostic if the earlier archive contains
at least 20 distinct advantageous decisions losing ≥300 cp to the specified
reply and at least half the advantageous flags lose ≥300 cp to it. If not,
do not buy a run on this hypothesis. A passed screen would justify testing
whether Qwen can distinguish these events from sound sacrifices. It would
not justify a veto or an edit in production. Keep all of these examples
out of fitting. Require separate approval for paid work.
