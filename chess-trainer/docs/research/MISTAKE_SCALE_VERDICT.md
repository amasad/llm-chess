# Scaled own-mistake A/B verdict (task #286)

- Parent: `mix_sft` (`mix_sft-35d76d5f`); per-arm budget 400,000 rows, 1 epoch, rank 128, batch 128, same shuffle seed.
- Mistake slice: `mistake_mix_sft_35d76d5f_cp100_g4000` -- 36,871 unique own-blunder positions (cp-loss >= 100, Stockfish-best labels) from 4,000 champion self-play games (vs the first campaign's 9,256 from 1,000).
- Arm ctl (`msc_sft-95282575`): all-terse tail rows [35,760,000, +400,000).
- Arm mist (`msm_sft-47abc7eb`): same first 252,516 terse rows + the slice x4 (36.9%).
- Gate: 50+50-game wide bench each, blunder grading on.

## Verdict: **NEUTRAL -- completion holds but blunder rate did not clear the 2pp bar even at 20k+ rows; own-mistake correction is now properly falsified as a blunder lever at this scale.**

| metric | ctl | mist | delta |
|---|---:|---:|---:|
| greedy blunder rate | 13.6% | 20.7% | +7.1pp |
| greedy severe rate | 4.5% | 7.4% | +2.9pp |
| greedy completion | 52.0% | 52.0% | 0.0pp |
| greedy match score | 0.210 | 0.240 | +0.030 |
| sampled blunder rate | 18.3% | 17.6% | -0.7pp |
| sampled severe rate | 5.6% | 5.5% | -0.1pp |
| sampled completion | 88.0% | 76.0% | -12.0pp |
| sampled match score | 0.410 | 0.420 | +0.010 |

Decision rule (identical to the first blunder campaign): blunder rate (primary) must drop >= 2pp on one policy without rising on the other; completion (guard) must hold within 12pp on both. No promotion of the serving default either way (separate decision).

Prior context: docs/research/BLUNDER_CURRICULUM_VERDICT.md (NEUTRAL at 9,256 rows inside a 13.7M mixed diet -- confounded by the sharp slice and the huge terse tail; this A/B isolates the mistake slice).

(Auto-generated at campaign completion.)
