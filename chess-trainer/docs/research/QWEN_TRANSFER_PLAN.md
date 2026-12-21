# Can the frozen sacrifice edit play better chess?

17 December 2026. Offline reconstruction only. The candidate is D
(`residual0`, not the later composition), its original input-column
permutation M, and the original Qwen checkpoint. No online opponent,
promotion, extra inference rules or production changes. Reserve one GPU
under the existing cumulative $100 limit.

1. Use non-mate Lichess puzzles from the frozen 128 MiB prefix. Reject
   prior tactical games and duplicate positions. Verify from the first
   three solution plies that a fork wins a target, a discovered line
   leads to a capture, or a recapturing defender leaves a different
   target. Require Stockfish 17 at 20k nodes with two PVs to prefer
   the solution by at least 100 cp, neither PV a mate. Hold out games
   and literal three-ply sequences. Use 128 fit and up to 256 test
   examples per family. Primary: correct first moves among all eligible
   moves, per family and aggregate. Grade substitutes separately.
2. Also test a precommitted extension E: at D, take the derivative of
   log probability of the correct move among eligible candidates on
   the 384 fit examples. Use the same eight head blocks, archived
   ordinary-play covariance and rank-four protected response with a
   12% relative step. Compare D plus this update with D plus a matched
   permutation of only this update. No tuning on the test panel.
3. Measure D in direct play against original Qwen, plus a matched
   permutation M vs original, regardless of puzzle results. Use 32
   independent, distinct 12-ply opening histories, each played with
   colors swapped. No opening sampling beyond ply 12. Use original
   guarded legal-choice scoring and full histories. Auto-claim current
   threefold/50-move draws. Stop at 160 additional plies; report caps
   separately, assign half a point in the fixed-schedule score, and
   bound their effect. Record scores, both sides' moves and final FEN.
   Replay every game independently. No Stockfish adjudication or Elo
   conversion. E is a diagnostic only; do not substitute it for D.

Report W/D/L and paired uncertainty resampling openings. Require a
positive score vs 50% and advantage over M, with lower 95% bounds above
zero for both differences before claiming game improvement. For puzzle
claims require two-sided exact paired p<.025 against both corresponding
controls, positive direction; subgroups exploratory. Static or tiny
gains are not permission to ship.
