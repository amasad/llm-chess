# Direct rules-teaching: the chess-modeling data A/B (task #492)

**Outcome: MATCH.** **Lane closed.** State-tracking data at this dose does not move the instruments that predict Elo. Scaling the slice up is pre-declared NOT to be the next step -- that is the data-scale lane's lesson. The diagnostic transfer numbers below are the mechanism's record.

## What was tested

The ChessGPT paper's synthetic *chess modeling* subset (1.9M python-chess tasks: PGN->FEN, UCI->FEN, legal-move prediction, board drawing, move-format conversion) was blended into the production recipe at a fixed total-token budget, displacing token-matched terse rows. The standard ~8% commentary-CoT slice is identical in both arms. Training-side only: zero serving cost.

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state; 1 epoch, rank 128, batch 128, shuffle seed 492, arms trained serially.
- Modeling slice: 27,522 rows / 4,902,377 tokens (~10% of the control's total tokens), corpus-proportional task mix.
- Displaced terse rows: 46,430 (4,902,473 tokens).

Loss-token asymmetry (reported, favours mod): terse rows carry ~5 loss tokens each; modeling completions are mostly loss-bearing. A LOSE is therefore strong; a FOLD must be read with this in mind.

## Pre-registered decision rule

- **primary**: wide_bench sampled match_score (mod - ctl)
- **guards**: ['wide_bench_argmax greedy match_score', 'wide_bench sampled completion_rate']
- **noise_band**: 2*sqrt(0.25/games) (~0.14 at 50 games)
- **FOLD**: mod wins the primary beyond noise with no guard tripped -> the modeling slice joins the standard recipe; a dose sweep is follow-up work, not run in this campaign
- **MATCH**: all axes inside the noise band -> lane CLOSED; scaling the slice up is pre-declared NOT to be the next step (data-scale lane lesson); diagnostic transfer recorded for the record
- **LOSE**: ctl wins the primary beyond noise, or mod trips a guard without winning the primary -> lane closed hard
- **diagnostic**: chess_modeling_eval state-tracking scores on both arms are a mechanism probe only, NEVER a verdict axis

## Wide bench (50+50 games per arm)

| metric | ctl (production recipe) | mod (+ modeling slice) |
|---|---:|---:|
| sampled match score (PRIMARY) | 0.48 | 0.49 |
| sampled completion | 100% | 100% |
| sampled blunder rate | 16% | 19% |
| sampled severe blunders | 5% | 6% |
| greedy match score | 0.33 | 0.37 |
| greedy completion | 76% | 74% |

## Always-score argmax bench (50 games per arm; shipped policy)

| metric | ctl (production recipe) | mod (+ modeling slice) |
|---|---:|---:|
| match score | 0.68 | 0.68 |
| completion | 100% | 100% |
| blunder rate | 16% | 18% |

Move-quality numbers are survival-confounded: read them next to completion rate, never alone.

## State-tracking diagnostic (mechanism probe -- NEVER a gate)

Shipped-default baseline (pre-campaign): state-tracking exact 0.000, legal-set F1 0.005, conversion exact 0.076.

| metric | ctl (production recipe) | mod (+ modeling slice) |
|---|---:|---:|
| state-tracking exact | 0.000 | 0.392 |
| legal-move set F1 | 0.015 | 0.599 |
| conversion exact | 0.065 | 0.883 |

Reading: if mod's diagnostic moved but the bench did not, state-tracking competence does not transfer to legality in play -- the honest risk this campaign was designed to price.

## Decision

- sampled match (primary): mod - ctl = +0.010 (noise band +-0.14).
- argmax match (shipped policy): mod - ctl = +0.000 (noise band +-0.14).
- sampled completion (survival): mod - ctl = +0.000 (noise band +-0.14).
- every axis inside the noise band -> MATCH (lane closes; scaling up is pre-declared not to be the answer).

Noise band: ~2 SE over 50 games = +-0.14.

## Reproduce

```bash
touch chess-trainer/artifacts/.arm-chessmodeling   # then restart the launcher
```

Results JSON: `docs/research/chessmodeling_results.json`. Slice builder: `chess_trainer/chess_modeling_pipeline.py` (registry keys `chess_modeling_v1`, `chess_modeling_holdout_v1`); diagnostic: `chess_trainer/chess_modeling_eval.py`.
