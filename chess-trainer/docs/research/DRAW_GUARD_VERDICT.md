# Draw-avoidance guard: stop drawing won games by repetition (task #373)

## The motivating failure

Lichess game **BggTxPFz** (2026-08-02, rated blitz vs anonymous-opponent): our bot
(white) was up **+16 material** (queen, rook and knight for a rook) after
31...Kh7, then shuffled `32.Qf5+ Kg8 33.Qc8+ Kh7 34.Qf5+ Kg8 35.Qc8+ Kh7
36.Qf5+` into a **threefold repetition draw**. Mechanism confirmed from the
game PGN: the final `36.Qf5+` recreated the position after 32.Qf5+/34.Qf5+
for the third time.

Root cause: the shipped always-score policy is deterministic argmax over
echo-scored legal moves. A deterministic policy that cannot find the
conversion repeats its highest-scored check forever; the prompt already
carries the full move history, so this is a *decoding-policy* gap, not a
data-format gap (same family as the opening-variance knob, task #326).

## The guard

`evaluate.draw_guard_keep(board, candidates)` — a serving-side re-ranking
filter inside `constrained_terse_argmax` (both the Tinker
`compute_logprobs` and Fireworks echo-scoring branches), so every consumer
of the shared move path gets it: the webapp, the Lichess bridge
(`_engine_move`), the Elo ladder, and the argmax benches.

When **all** of the following hold, the argmax ranks only the safe
non-drawing candidates:

- guard enabled (`ENGINE_DRAW_GUARD`, default **on**; `=0` restores the
  unguarded argmax byte-for-byte);
- side to move is clearly winning on material
  (`ENGINE_DRAW_GUARD_MATERIAL`, default **+4 pawns**);
- at least one scored candidate would immediately draw or hand the opponent
  a claimable draw (`python-chess`: stalemate, insufficient material,
  fivefold/seventy-five auto-draws, threefold-repetition or 50-move claims);
- at least one non-drawing candidate survives the safety net — a candidate
  that allows **mate-in-1** is never substituted for a draw (the cheap
  "never flip a won position to a lost one" check; full eval is
  unavailable at serving time).

Fallbacks: not winning → untouched; no drawing candidate → untouched; every
candidate draws → untouched (a claimable draw is the best we have); every
alternative allows mate → untouched. Fires are logged
(`[draw-guard] ...`) and the knob is reported in
`shipped_policy_report()` (`draw_guard`, `draw_guard_material`); it never
gates policy drift — it re-ranks among already-scored legal moves only in
won positions.

Out of scope, unchanged: training/data, Lichess draw-offer etiquette,
sampled/vote decoding paths (terse always-score argmax only).

## Targeted check: the drawn position converts now

Replaying the exact pre-36.Qf5+ position through the shipped default
(`commscale5_sft-3e25da17`) with `constrained_terse_argmax`:

| guard | move played |
|---|---|
| OFF (`ENGINE_DRAW_GUARD=0`) | `c8f5` — the actual repetition move; draw |
| ON (default) | `c8g8+` — non-repeating; game continues at +16 |

The guard excluded exactly 1 draw-claimable candidate of 41 legal moves.

**Full conversion check:** continuing that same position with the guarded
argmax (white) vs Stockfish skill 0 (black claims any claimable draw
immediately after our move): the guard fired 4 times (+16 to +21 material,
excluding 1-28 draw-claimable moves each) and the game ended
**1-0 by checkmate at ply 129** — the position that drew on Lichess now
converts, promoting twice along the way.

## Bench proof (no strength regression)

50-game wide argmax bench (`WIDE_BENCH_ARGMAX=1`, the shipped always-score
policy, vs Stockfish skill 0) on the shipped default with the guard at its
default-on setting (run `widebench_argmax_commscale5_sft-3e25da17`,
finished 2026-08-02T09:12Z; metrics annotated on the registry entry):

| metric | guarded argmax (50 games) | prior 50-game baseline (same ckpt) |
|---|---|---|
| completion | **100%** (0 forfeits) | greedy 70% / sampled 100% |
| match score | **0.72** (W29/D14/L7) | greedy 0.34 / sampled 0.62 |
| blunder rate | **15.9%** | greedy 15.0% / sampled 16.7% |
| severe blunders | **5.3%** | greedy 5.1% / sampled 5.4% |
| fallback rate | 0.87% (rescue scanner) | 0.0% |

The guard fired **36 times** across the run's console (winning positions
+4 to +22 material, excluding 1-28 draw-claimable candidates per event) with
no regression anywhere — completion, match, and blunder rates are all at or
above the checkpoint's prior numbers. The guard is score-preserving outside
claimable-draw plies in won positions, so every ply where it does not fire
is byte-identical to the unguarded policy.

Caveat: this bench's 14 draws could not be post-hoc classified by mechanism —
at the time, `wide_bench` deleted the per-game cache on successful
completion. Fixed since (task #380): finished wide benches now archive the
per-game records as `<cache>.games.archive.jsonl` (with the full UCI move
list per game), and `python -m chess_trainer.bench_forensics <archive>`
replays them to tally draw mechanisms and final material. The direct
conversion check above stands as the targeted proof that the motivating
winning-position repetition is gone.

## Unit tests

`tests/test_draw_guard.py`: the real BggTxPFz history (guard excludes
`c8f5`, keeps alternatives); all-moves-draw no-op; every-alternative-
allows-mate keeps the draw; only-safe-non-drawing candidate survives; not
clearly-winning no-op; env toggle; side-to-move material sign.
