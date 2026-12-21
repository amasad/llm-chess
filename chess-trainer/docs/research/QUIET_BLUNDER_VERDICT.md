# Quiet-blunder verdict — what the behind+quiet collapses actually are

**Verdict: no measurable, trainable pattern exists. The "mean 568cp" quiet-move
leak is mate-score death throes in positions that were already lost with best
play. No CoT detector, no data-diet A/B, no lever is warranted. Lane closed.**

## Setup

- Analysis: `chess_trainer/quiet_blunder_analysis.py` — a pure local Stockfish
  re-analysis (depth 14, same as the probe) of the trade-down probe's logged
  games (`artifacts/runs/trade_down_games.jsonl`, 16 games vs calibrated 1500,
  shipped checkpoint `commscale_sft-bf6c5d9c` under always-score argmax).
- Scope: every model **quiet** move played while **≥2 pawns down**, cp-loss
  **≥300** (the bench blunder bar). Results:
  `quiet_blunder_breakdown.json`.
- Patterns (precedence): `allowed_mate` (opponent has forced mate after the
  move, best move avoided one) → `hung_piece` (best reply captures a minor or
  better) → `wing_shuffle` (quiet a/b/g/h pawn push) → `other`. Each blunder
  also records whether the position was *already lost* with best play
  (best cp ≤ −500).

## The breakdown

21 blunders out of 312 behind+quiet plies (6.7%):

| pattern | n | already lost | savable |
|---|---|---|---|
| allowed_mate | 18 | **18** | **0** |
| hung_piece   | 1  | 1 | 0 |
| wing_shuffle | 1  | 0 | 1 |
| other        | 1  | 0 | 1 |

Key facts about the 18 allowed-mates, the entire "mean 568cp" inflation:

- **Every single one came from a dead position.** Best-play evals ranged
  −555 to −1312 cp — down a rook or more, or in a mating net already.
- 12 of 18 allowed mate-in-4 or shorter; 3 were mate-in-1. Several are
  consecutive plies of the *same* king hunt (e.g. game 9 plies 163/165/167,
  game 13 plies 63/69/73) — one collapse graded three times.
- Only 7 of 18 faced a pre-existing mate threat (null-move probe); even those
  are "which square does the cornered king die on", not a missed defense that
  changes the result.

The two savable blunders (one wing pawn push in a −281 endgame, one pawn push
missing a knight shot at −166) are **0.6% of behind+quiet plies** — far below
anything a fixed-budget A/B could resolve (the CoT-blend A/B needed
double-digit-pp effects on 20+ game benches to clear noise).

## Why this closes the lane

The trade-down verdict already showed behind+quiet **median** cp-loss is 25cp
and win-prob loss is indistinguishable from captures. This pass shows the mean
is inflated exclusively by mate-score saturation in positions where the game
result was already decided — the same survival confound documented for the
development benchmark. There is no "missed defenses to mate threats" cluster,
no hung-piece cluster, no wing-shuffle cluster in savable positions.

A lever aimed at these 18 plies could not change a single game result, and the
falsified-lane history says exactly this: the anti-blunder curriculum (sharp +
own-mistake diet) already failed to move blunder rates, and reward shaping on
saturated losing positions is what produced wing-pawn collapse in the first
place. Per the task gate — intervene only if a measurable, trainable pattern
exists — **nothing is built**.

If a future checkpoint changes the picture, re-run the probe
(`echo '<ckpt-id> [games]' > artifacts/.arm-trade-down`, restart "Trade Down
Probe") and then `PYTHONPATH=chess-trainer python -m
chess_trainer.quiet_blunder_analysis`.
