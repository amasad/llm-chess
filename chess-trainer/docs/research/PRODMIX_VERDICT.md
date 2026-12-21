# Prodmix verdict (task #261: bake the proven ~8% CoT blend into production)

- Parent: `mix_sft`; budget 160,000 fresh rows, 1 epoch, rank 128, batch 128.
- Blend: 12,273 CoT rows (7.7%) from `mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000` (the cot_blend standard).
- Checkpoint: `prodmix_sft-20e2c055`; gate: 50+50-game wide bench vs the pure-terse equivalent (`abt_sft-e7053704`, same budget/lineage depth-1).

## Verdict: **PASS -- production blend checkpoint wide-benches sampled match 0.27 >= pure-terse equivalent 0.20; the ~8% CoT blend is baked into the production lineage.**

| metric | pure-terse equivalent | prodmix |
|---|---:|---:|
| greedy completion | 34% | 48% |
| greedy match score | 0.11 | 0.19 |
| sampled completion | 60% | 86% |
| sampled match score | 0.20 | 0.27 |
| sampled blunder rate | 21% | 20% |
| sampled severe blunders | 8% | 6% |

Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so future lanes cannot silently regress to pure terse.

(Auto-generated at campaign completion.)
