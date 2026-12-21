# Beyond bare kings: frozen tests for Qwen

16 December 2026. Use the same exported Qwen3-8B champion, untouched
transformer, BF16 activations and untied output matrix. The $100 ceiling is
cumulative, including the preceding experiment. This is an isolated study:
no promotion, live policy change or incremental training of the adapter.

## One pawn each: can the attacker break a blockade and finish?

White and Black pawns block each other on the same file, kings free to
maneuver. Removing either pawn changes the game. Sample 256 distinct
tablebase wins at distance to the next zeroing move (capture here) ≥7 plies,
White to move, no symmetry duplicates. This is **not** distance to mate.
File reflection pairs a/h, b/g, c/f, d/e. Test b/g and d/e (128 each).

* Fit a two-row value readout to Qwen's final state after a compact
  seven- or nine-token representation of the resulting board. Encode
  defending king, attacking king, white pawn, optional black pawn. Only
  Black-to-move positions are scored. No distance, outcome or history in
  these inputs. Fit stages separately. Cross-compare a learned win/draw
  score and the same target rewarding shorter distance to a winning
  capture. Include a **file holdout** with no b/g or d/e blockade
  training examples at all. In the wider fit, exclude all immediate
  successors of all test roots and report deeper overlap. Fit a common
  king-and-pawn finisher, plus a common queen finisher using the prior
  activations, for everyone. These are supervised specialist evaluations,
  not ordinary move generation.
* Use identical five-ply legal minimax while locked. Give priority to
  retaining a pawn, and use the common pawn evaluator for transitions.
  Compare native rows, constant, king-distance rule, permuted labels,
  norm-matched noise, outcome, progress, and file holdout. Record winning
  captures separately from promotions and actual checkmates. The
  attacker has no tablebase access. Restrict promotion to a queen.
  Syzygy supplies labels, progress measurement and a fixed defender
  taking the strongest available result and delaying progress when lost;
  break exact ties using the last UCI move. Repeat with first tie for
  sensitivity. Stop on third occurrence, loss of White's last non-king
  piece, ordinary terminal or 100 plies; no credit for unfinished games.
  Never infer that a material gain means a forced win.
* Primary: count actual mates in the last-tie games. For a positive
  result require +10 percentage points and two-sided exact paired
  p < .05/15 vs each of the five controls, per edit. Also report
  whether the *capture* result persists against every defense (any tied
  choice for White), independent of that defender. Keep test and control
  parameters fixed before seeing game outcomes.

## Ordinary chess: does learning a preference help convert a lead?

From the first 4 MiB of compressed Lichess rated standard games for June
and September 2026, use separate months for fit and test. Take at most
one position per game. Retain the real move history and serving guards.
Exclude earlier diagnostic positions and duplicates ignoring move counters.
Reserve 256 September advantages (+200…+900 cp, no mate score, at least
eight pieces), not selected for incumbent failure. Use a cold 40k-node
Stockfish 17 referee at the root and after chosen moves; keep all games
regardless of what the model chooses. No Stockfish input to the player.

At the last character of a proposed move, fit a pair of effective output
rows to prefer better moves in each June candidate set. Use difference
of ` win` / ` draw` logits to re-rank candidates *in addition to* the
unchanged full legal sequence scores, not a change to the newline or
competing prefix probabilities. This is a different decoding policy.
Freeze its scale and criteria before test projections. Include unchanged
policy, shuffled labels and a simple short-material filter. Measure
first-move preservation of +200 cp and severe (≥300 cp) errors. If
possible play actual continuations from a fixed subset against the
same defender. No Elo or strength claim from static labels or an open
game. Retain the small results and recipes here; mirror large
evidence privately by digest and verify replay.
