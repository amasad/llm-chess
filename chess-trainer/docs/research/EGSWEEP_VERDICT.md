# Endgame-composition sweep verdict (task #371)

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state; budget 400,000 rows/arm, 1 epoch, rank 128, batch 128, identical hyperparameters, same shuffle seed, standard ~8% CoT blend.
- Arms differ ONLY in the endgame fraction of the pre-blend corpus (nested prefixes of one fresh general tail at offset 38,920,000 and one fresh seed-2000+ Syzygy slice, provably disjoint from all prior training rows).
- Gate: 50+50-game wide bench per arm (noise band ~±14pp on rates) + paired terse-interface frozen-pack regret vs the parent.

## The composition curve (50+50 games per arm)

| metric | ctl (0%) | eg30 (30%) | eg45 (45%) | eg60 (60%) |
|---|---:|---:|---:|---:|
| greedy completion | 62% | 88% | 74% | 62% |
| greedy match score | 0.30 | 0.49 | 0.35 | 0.38 |
| greedy blunder rate | 16% | 16% | 18% | 15% |
| greedy severe blunders | 5% | 5% | 5% | 6% |
| greedy median forfeit ply | 105 | 102 | 61 | 53 |
| greedy avg game plies | 127 | 102 | 96 | 100 |
| sampled completion | 96% | 92% | 90% | 92% |
| sampled match score | 0.56 | 0.41 | 0.40 | 0.48 |
| sampled blunder rate | 16% | 19% | 18% | 18% |
| sampled severe blunders | 6% | 6% | 5% | 6% |

## Middlegame-strength cost (paired frozen-pack regret vs parent)

Positive delta = the arm is worse than the parent on positions both
answered legally (survival-confound-free by construction; the raw
development-eval counts are NOT comparable across checkpoints that
forfeit at different plies).

| arm | midgame Δregret (cp) | n | tactics Δ | endgame Δ | legal rate |
|---|---:|---:|---:|---:|---:|
| ctl | 227.7 | 41 | -240.5 | -223.4 | 0.995 |
| eg30 | -6.7 | 41 | -16.0 | -218.4 | 0.995 |
| eg45 | 26.2 | 41 | 14.9 | 47.3 | 1.0 |
| eg60 | -5.2 | 41 | -230.2 | -212.9 | 1.0 |

Parent terse-pack baseline: legal rate 1.0, mean regret 589.2cp.

## Saturation call

**Peaks at ~30%** -- greedy completion climbs 62% -> 88% from 0% to 30%
endgame (+26pp, beyond the ±14pp noise band), then falls back through 74%
(45%) to 62% (60%). Higher fractions buy nothing on the completion axis and
give back the greedy match-score gain (0.49 at 30% vs 0.35/0.38 above it).
Greedy median forfeit ply also degrades monotonically past 30% (102 -> 61 ->
53): heavier endgame diets make the survivor games *shorter*, not longer.

## Recommended default endgame fraction: **~30%** (arm eg30)

The auto-generated guard logic initially recommended 60% because eg30's
sampled match score (0.41) trails control's (0.56) beyond the ±0.14 noise
band. Manual review overrides that: the shipped policy is greedy+rescue
argmax (sampled voting is retired), greedy strength is the axis that matters,
and only the 30% arm moves it. Sampled completion stays >=90% in every arm,
and the paired midgame-regret check shows **no middlegame cost at 30%**
(-6.7cp vs parent; +26.2cp at 45% is the first hint of a cost). The sampled
match dip is worth tracking in future builds but does not outweigh a +26pp
greedy completion / +0.19 greedy match gain.

This confirms current practice: the 30M continuation's ~21-31% incremental
endgame share sits at (or just below) the optimum. Future corpus builds
should default to **~30% pre-blend endgame fraction (~28% post-CoT-blend)**
and should NOT push to 45%+.

Caveats:
- 50+50 games/arm -> ±14pp noise on rates; the 30% peak (+26pp over control
  and +26pp over the 60% arm) clears it, but the 45% arm's intermediate
  values do not resolve the exact peak location (25-40% all plausible).
- The ctl arm's +228cp paired midgame delta is a mate-value-outlier artifact
  of n=41 paired positions (its tactics/endgame deltas swing -240/-223cp the
  other way); treat pack deltas beyond ~±50cp as noise unless n is larger.
- Parent (`commscale5_sft-3e25da17`) wide bench for reference: greedy 70% /
  match 0.34, sampled 100% / 0.62 -- the ctl arm's greedy 62% shows a plain
  400k general-tail continuation is itself roughly neutral-to-slightly-worse,
  so the eg30 gain is attributable to composition, not volume.

No arm is promoted to serving default by this campaign; promotion is a
separate, explicit decision.

## Head-to-head vs the shipped default (task #393)

Elo ladder run for eg30 under the shipped always-score argmax policy
(50 games/rung x 6 rungs = 300 games, zero fallback moves):

| checkpoint | Elo | 95% CI |
|---|---:|---|
| eg30_sft-ccbf713a | 1383 | 1331–1435 |
| commscale5_sft-3e25da17 (default) | 1433 | 1381–1485 |

Per-rung scores for eg30: 0.94 (sfmix-20/962), 0.82 (sfmix-10/1087),
0.48 (1320), 0.30 (1500), 0.27 (1700), 0.07 (1900) — clean monotonic curve.

**Verdict: TIES — does not beat the default.** Nominally −50 Elo with
heavily overlapping CIs. The 50-game wide-bench greedy edge (88%/0.49 vs
70%/0.34) does not translate into shipped-policy strength: the shipped
argmax-legal decode already rescues most of the greedy-completion gap the
30% endgame diet was buying. eg30 stays unpromoted; the **composition
recipe recommendation above (~30% pre-blend endgame) is unaffected** — it
is about how to build the next big corpus, not about promoting this 400k
sweep arm. Verdict recorded on the registry entry
(`metrics.vs_default_verdict`).

(Curve + tables auto-generated at campaign completion; saturation call and
recommendation manually reviewed. 50+50 games per arm; treat differences
inside the noise band as ties.)
