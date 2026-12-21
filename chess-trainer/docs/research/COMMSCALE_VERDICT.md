# Commscale verdict (production continuation with the ~8% CoT blend)

- Parent: `mix_sft`; budget 1,000,000 fresh rows, 1 epoch, rank 128, batch 128.
- Blend: 80,000 CoT rows (8.0%) from `commentary_cot_cp15_all` (the cot_blend standard).
- Checkpoint: `commscale_sft-bf6c5d9c`; gate: 50+50-game wide bench vs the pure-terse equivalent (`mix_sft-35d76d5f`, same budget/lineage depth-1).

## Verdict: **PASS -- production blend checkpoint wide-benches sampled match 0.52 >= pure-terse equivalent 0.49; the ~8% CoT blend is baked into the production lineage.**

| metric | baseline | commscale |
|---|---:|---:|
| greedy completion | 54% | 62% |
| greedy match score | 0.26 | 0.34 |
| sampled completion | 96% | 96% |
| sampled match score | 0.49 | 0.52 |
| sampled blunder rate | 17% | 18% |
| sampled severe blunders | 5% | 7% |

Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so future lanes cannot silently regress to pure terse.

(Auto-generated at campaign completion.)
