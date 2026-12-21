# Prodv3 verdict (production continuation with the ~8% CoT blend)

- Parent: `mix_sft`; budget 160,000 fresh rows, 1 epoch, rank 128, batch 128.
- Blend: 12,800 CoT rows (8.0%) from `commentary_cot_cp15_v3` (the cot_blend standard).
- Checkpoint: `prodv3_sft-c803d175`; gate: 50+50-game wide bench vs the pure-terse equivalent (`abt_sft-e7053704`, same budget/lineage depth-1).

## Verdict: **PASS -- production blend checkpoint wide-benches sampled match 0.44 >= pure-terse equivalent 0.20; the ~8% CoT blend is baked into the production lineage.**

| metric | baseline | prodv3 |
|---|---:|---:|
| greedy completion | 34% | 62% |
| greedy match score | 0.11 | 0.28 |
| sampled completion | 60% | 98% |
| sampled match score | 0.20 | 0.44 |
| sampled blunder rate | 21% | 18% |
| sampled severe blunders | 8% | 6% |

Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so future lanes cannot silently regress to pure terse.

(Auto-generated at campaign completion.)

## Promotion decision (2026-07-31): **KEEP the current default (`commscale_sft-bf6c5d9c`)**

Prodv3 was benched under the shipped always-score policy (50-game argmax-legal
wide bench vs Stockfish skill 0, same protocol as the default's registry bench):

| shipped-policy metric | commscale (default) | prodv3 |
|---|---:|---:|
| completion rate | 100% | 100% |
| match score | 0.64 | 0.63 |
| blunder rate | 17.3% | 15.7% |
| severe blunder rate | 5.9% | 5.2% |
| fallback move rate | 1.42% | 0.98% |

Match score is a statistical tie at 50 games (0.63 vs 0.64); prodv3's blunder
rates are marginally lower but within noise. Away from the shipped policy the
default is clearly ahead: wide sampled match 0.52 vs prodv3's 0.44, and it
carries a ladder rating (Elo 1375, 95% CI 1323-1427). Promotion requires a win,
not a tie, so the registry default stays on `commscale_sft-bf6c5d9c`.

Prodv3's value was never as a serving candidate — it is the 160k-budget proof
that the ~8% commentary-CoT blend beats pure terse at fixed budget; that lesson
is already baked into the production lineage (commscale itself is the 1M-row
blend continuation). The argmax bench is recorded on prodv3's registry entry
(`metrics.wide_bench_argmax`) for future comparisons.
