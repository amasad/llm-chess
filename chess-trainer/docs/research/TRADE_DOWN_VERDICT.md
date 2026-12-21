# Trade-down verdict — does trading-while-behind cost strength?

**Verdict: the bias is marginal and does NOT cost measurable strength. No CoT
detector, no data-diet, no training intervention is warranted. Lane closed.**

## Setup

- Probe: `chess_trainer/trade_down_probe.py` (workflow "Trade Down Probe",
  arm file `.arm-trade-down`). Results: `trade_down_results.json`.
- Checkpoint: the shipped default `commscale_sft-bf6c5d9c`, played under the
  exact shipped policy (always-score argmax-legal on every ply).
- 16 games vs the weak rung (`sfmix-20`, sub-1320) + 16 games vs calibrated
  UCI_Elo 1500; every ply logged to `artifacts/runs/trade_down_games.jsonl`
  (re-analysis is a local Stockfish pass, no resampling).
- Note: no stored bench/ladder artifact keeps per-move data (aggregates only),
  so the metric is computed over *fresh* games under the shipped policy rather
  than replayed logs — same harness, same opponents as the Elo ladder.
- Grading: depth-14 Stockfish; "behind" = ≥2 pawns of material down (mover's
  view); cp-loss vs best move; win-prob delta via the lichess logistic.

## 1. Is the capture-eagerness real? Barely.

Capture-initiation rate on plies where the model is ≥2 pawns down, vs the rate
at which Stockfish's *own preferred move* in those same positions is a capture:

| opponent | behind plies | model captures | SF prefers capture |
|---|---|---|---|
| 1500     | 369 | 15.4% | 11.7% |
| sfmix-20 | 23  | 52.2% | 43.5% |
| overall  | 392 | 17.6% | 13.5% |

A ~4 pp excess over engine-preferred play. Not the "trades eagerly whenever
behind" picture the hunch suggested — and in 58–61% of the positions where the
model does capture while behind, Stockfish's best move is itself a capture.

## 2. Does it cost strength? No — the opposite.

Quality of the model's moves *while behind*, vs 1500 (the rung where behind
positions actually occur):

| move kind (behind, vs 1500) | n | median cp-loss | mean win-prob loss |
|---|---|---|---|
| captures    | 57  | **12 cp** | 0.017 |
| quiet moves | 312 | 25 cp (mean 568 — mate-score blowups) | 0.018 |

Captures-while-behind are among the model's *best* moves in those positions:
median 12 cp loss, win-prob loss statistically indistinguishable from quiet
moves. The strength leak while behind is quiet-move blunders (mean cp-loss is
inflated by allowing forced mates), not simplification. Suppressing captures
when down would push the model toward the demonstrably worse move class.

(Means are dominated by mate-score saturation in already-lost positions; read
medians and win-prob deltas. This is the same survival confound documented for
the development benchmark.)

## 3. The completion counter-argument, answered with data

Vs the weak rung the model went 16-0 and was behind for only 23 plies total —
trade-down behavior is simply irrelevant to completion against weak opponents.
Vs 1500 (2W/3D/11L) it spends 30% of its plies behind, and there its captures
are fine (see above). Neither side of the counter-argument creates a case for
a fix.

## Decision

Per the task's own gate — "ONLY if the verdict says it costs strength" — the
conditional material-context CoT detector is **not built**. This matches the
anti-blunder-curriculum lesson: the behavioral hunch did not survive
measurement. The probe and its game logs remain available to re-run against
any future checkpoint (`echo '<ckpt-id> [games]' > artifacts/.arm-trade-down`,
restart "Trade Down Probe").
