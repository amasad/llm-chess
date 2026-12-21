# On-policy SFT A/B verdict

**Question:** does re-weighting the SFT distribution toward the positions the engine actually reaches (its own games) move game strength at a fixed data budget?

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`, the shipped default); per-arm budget 400,000 rows, 1 epoch, rank 128, batch 128, same shuffle seed, standard 8% CoT blend (`commentary_cot_cp15_v5`) in BOTH arms.
- On-policy slice: `onpolicy_commscale5_sft_3e25da17_d12_g1200` -- 31,056 unique positions from the engine's own games (104,305 raw self-play positions under the shipped always-score policy with opening variance, 218 from real Lichess bot games), Stockfish-best labels at teacher depth 12 with fresh-game engine resets; 2,297 positions dropped as overlapping already-trained corpus rows (disjointness proof).
- Arm ctl (`opc_sft-c1897cbd`): terse cache tail [38,920,000, +400,000) + CoT.
- Arm onp (`opo_sft-2f09e801`): same rows with the LAST 31,056 terse rows swapped for the slice x1 (7.8% of the diet).
- Gate: 50+50-game wide bench each, blunder grading on.

## Verdict: **NEUTRAL**

No beyond-noise movement on match or completion under either policy at a 8% slice. Clean negative: on-policy re-weighting does not move game strength at this fraction; recommended on-policy fraction: 0% (not worth the harvest cost).

| metric | ctl | onp | delta |
|---|---:|---:|---:|
| greedy completion | 74.0% | 70.0% | -4.0pp |
| greedy match score | 0.410 | 0.340 | -0.070 |
| greedy blunder rate | 14.5% | 17.9% | +3.4pp |
| greedy severe rate | 5.4% | 5.8% | +0.4pp |
| greedy median forfeit ply | 66.000 | 80.000 | +14.000 |
| sampled completion | 98.0% | 86.0% | -12.0pp |
| sampled match score | 0.550 | 0.490 | -0.060 |
| sampled blunder rate | 19.2% | 16.4% | -2.8pp |
| sampled severe rate | 6.2% | 5.7% | -0.5pp |
| sampled median forfeit ply | 146.000 | 109.000 | -37.000 |

Decision rule: game strength primary -- match score (noise +/-0.14) and completion rate (noise +/-14pp) on either policy; WIN needs a beyond-noise gain with no beyond-noise loss. Blunder rates and forfeit ply are diagnostic.

**Survival confound note** (development-eval-confound): per-move rates (blunder rate, and any per-move tallies) are conditioned on how LONG each arm survives -- an arm that lives deeper into games faces harder positions, inflating its per-move rates. Completion rate + forfeit ply carry the cross-arm strength signal; per-move deltas are read only alongside them.

Scope guard: labels are always Stockfish's best move (never our played move), and the slice is every-position re-weighting -- NOT the falsified mistake-targeted composition (MISTAKE_SCALE_VERDICT.md).

(Bench did not separate beyond noise; no Elo ladder run -- both arms sit inside each other's error bars.)

(Auto-generated at campaign completion.)

## Addendum: does the ctl arm beat the shipped default? (task follow-up)

Side question: `opc_sft-c1897cbd` (the ctl arm = shipped default + 400k more ordinary
corpus rows) wide-benched well enough to ask whether it's a free strength bump over
the shipped `commscale5_sft-3e25da17`.

Equal footing already holds: both have 50+50-game wide benches (default's from its
2026-07-31 promotion entry, ctl's from 2026-08-02), same bench harness, fallback 0.

| metric | shipped default | opc_sft (ctl) | delta | noise |
|---|---:|---:|---:|---|
| greedy completion | 70.0% | 74.0% | +4.0pp | +/-14pp |
| greedy match score | 0.340 | 0.410 | +0.070 | +/-0.14 |
| greedy blunder rate | 15.0% | 14.5% | -0.5pp | diagnostic |
| sampled completion | 100.0% | 98.0% | -2.0pp | +/-14pp |
| sampled match score | 0.620 | 0.550 | -0.070 | +/-0.14 |
| sampled blunder rate | 16.7% | 19.2% | +2.5pp | diagnostic |

**Verdict: DON'T PROMOTE.** Every delta is inside the campaign's noise bands, and the
two policies move in opposite directions (greedy slightly up, sampled slightly down) —
the signature of sampling noise, not a real gain. Under the WIN rule (beyond-noise gain
with no beyond-noise loss) this is a wash, so per the gate no Elo ladder was run and
the 400k extra rows are not a free strength bump at this scale. `default` stays
`commscale5_sft-3e25da17`. If more ordinary-corpus continuation is wanted, it should
ride a larger planned run (e.g. the ~30% endgame-recipe campaign), not this checkpoint.
