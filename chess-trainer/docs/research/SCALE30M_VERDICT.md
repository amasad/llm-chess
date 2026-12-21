# 30M endgame-weighted SFT: the 100M gate

## Verdict

**GO to a separately reviewed 100M campaign.**

The predeclared gate was satisfied on the best point in the trajectory:
sampled completion at least 85%, **or** greedy completion at least 40%. The
confirmed step-147,712 checkpoint reached **46% greedy completion** in a
50-game benchmark. This is a 16-point absolute gain over the best 10M
checkpoint and is larger than the roughly 5–10 points expected from the
decelerating raw-scale trend.

This is not a recommendation to promote the checkpoint to the app. This
campaign did not change the registry default; it was
`scale10m_sft-057113c7` when the campaign closed. Later independent work may
promote a different checkpoint, but neither 30M milestone is made default by
this task.

## What was trained

The run resumed the rank-128 Tinker training state from the 10M lineage rather
than starting from fresh weights. It trained for one epoch over a disjoint
19,998,229-position incremental corpus:

- 13,698,229 new Lichess-eval positions, beginning after the 10M offset.
- 6,300,000 fresh Syzygy positions, deduplicated against the old endgame cache
  and the general corpus.
- 31.5% endgames in the incremental slice.
- 30,198,229 positions and 21.5% endgames in the cumulative corpus.

The step-zero resume check passed before the long run started. The campaign
then completed all 156,242 steps in 47.16 cumulative training hours, with live
benchmarks throughout the trajectory.

## Benchmark results

All results are against Stockfish skill 0. “Shipped vote” is the app's
best-of-N legal majority-vote policy, not a random-legal fallback.

| Checkpoint | Games per policy | Greedy completion | Greedy match | Shipped-vote completion | Shipped-vote match |
|---|---:|---:|---:|---:|---:|
| 10M best baseline | 20 | 30% | 0.025 | 75% | — |
| Endgame-heavy baseline (2M, 15% endgame, 74% epoch) | 20 | 15% | — | 50% | — |
| **30M best trajectory, step 147,712** | **50** | **46%** | **0.13** | **68%** | **0.16** |
| 30M final epoch | 20 | 35% | 0.00 | 80% | 0.10 |

The best trajectory checkpoint is registered as `scale30m_sft-9af9e813`.
The final-epoch comparison remains registered as `scale30m_sft-1a6511f0`.

The live 8+4 screen at step 147,712 was 62.5% greedy / 100% shipped vote. A
larger 50+50 confirmation reduced those estimates to 46% / 68%, demonstrating
why the small live points are useful for candidate selection but not for the
final decision. Another live leader at step 144,134 completed a 50-game greedy
screen at 32%; its workflow was reaped at the start of the sampled half, and it
was not resumed because the fully evaluated step-147,712 candidate had already
cleared the gate.

## Did the 10M → 30M slope hold?

**Yes on the greedy-strength axis; no on the shipped-policy completion axis at
the same checkpoint.**

- Greedy completion rose from 30% to 46%, and greedy match score rose from
  0.025 to 0.13.
- Shipped-vote completion at that same best-greedy checkpoint fell from 75% to
  68%, although its match score was 0.16.
- The final-epoch checkpoint showed the opposite tradeoff: only 35% greedy,
  but 80% shipped-vote completion.

The trajectory therefore improved, but did not move monotonically. The best
checkpoint must be selected mid-epoch, and “best” depends on whether the
objective is greedy model strength or shipped-policy completion.

## Endgame-composition finding

The +16-point greedy gain is larger than the approximate +5–10 points expected
from another threefold increase in raw data, and it is far above the earlier
endgame-heavy run's 15% greedy completion. This is evidence consistent with
the heavier endgame mix adding value beyond scale alone.

It is not a clean causal estimate: data volume and endgame composition changed
together. The safe conclusion is that a cumulative 21.5% endgame mix did not
prevent general play from improving and likely helped greedy completion and
match score. It did **not** guarantee higher shipped-vote completion at the
same checkpoint.

## Recommendation for 100M

Proceed only as a new, separately approved campaign, with these constraints:

1. Preserve live mid-epoch checkpointing and benchmark candidate selection;
   the final epoch was not the strongest point.
2. Gate on both greedy and shipped-vote policies. Do not trade away the app's
   completion rate while optimizing greedy strength.
3. Keep the endgame-enriched composition, because the greedy and match-score
   gains are strong enough to justify carrying the hypothesis forward.
4. Leave app promotion out of the campaign. Evaluate and promote explicitly
   after the 100M verdict.
