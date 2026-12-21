# Commscale5 verdict (production continuation with the ~8% CoT blend)

- Parent: `commscale_sft`; budget 2,000,000 fresh rows, 1 epoch, rank 128, batch 128.
- Blend: 160,000 CoT rows (8.0%) from `commentary_cot_cp15_v5` (the cot_blend standard).
- Checkpoint: `commscale5_sft-3e25da17`; gate: 50+50-game wide bench vs the pure-terse equivalent (`commscale_sft-bf6c5d9c`, same budget/lineage depth-1).

## Verdict: **PASS -- production blend checkpoint wide-benches sampled match 0.62 >= pure-terse equivalent 0.52; the ~8% CoT blend is baked into the production lineage.**

| metric | baseline | commscale5 |
|---|---:|---:|
| greedy completion | 62% | 70% |
| greedy match score | 0.34 | 0.34 |
| sampled completion | 96% | 100% |
| sampled match score | 0.52 | 0.62 |
| sampled blunder rate | 18% | 17% |
| sampled severe blunders | 7% | 5% |

Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so future lanes cannot silently regress to pure terse.

(Auto-generated at campaign completion.)

## Promotion decision (2026-08-01): **PROMOTED — registry default is now `commscale5_sft-3e25da17`**

Extra evidence gathered before promotion: a full Elo ladder (6 rungs x 50 games,
shipped always-score argmax-legal policy — the same policy the app plays):

| checkpoint | Elo (95% CI) | 1320 rung | 1500 rung | 1700 rung | 1900 rung |
|---|---|---:|---:|---:|---:|
| `commscale_sft-bf6c5d9c` (old champion) | 1375 (1323–1427) | 0.46 | 0.27 | 0.19 | 0.19 |
| `commscale5_sft-3e25da17` (candidate) | **1433 (1381–1485)** | 0.62 | 0.25 | 0.26 | 0.14 |

Rationale: the candidate beat the champion on the 50+50 wide-bench gate
(sampled match 0.62 vs 0.52, sampled completion 100% vs 96%, greedy completion
70% vs 62%, blunder rates no worse) AND rates +58 Elo under the shipped policy,
with zero fallback fires and 300/300 honest completions on the ladder.
Promotion performed via `checkpoints.set_default("commscale5_sft-3e25da17")`.
