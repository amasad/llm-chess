# Conversion-targeted RL verdict (task #411)

## Question and answer

The conversion audit indicted *finishing*, not general move quality: the engine
won only ~56% of the Lichess games it had already taken to +300, took ~60% of its
mate-in-one chances, and blundered **worst when crushing**. This lane asked
whether one RL chunk, trained only on won positions with a reward that can tell a
slip from a thrown win, moves that bucket.

> **Verdict: no. The always-score bench tied, conversion drifted down, and the
> one whole-game measurement against a graded opponent got significantly worse.
> `commscale5_sft-3e25da17` (the SFT parent) stays.**

Per the pre-registered rule this was **one chunk, stop** — unconditional. The
child `convrl_rl-ad076a14` is registered, is not promoted, and must not seed a
warm start. The app default was never touched.

A first chunk was voided before this one: it enabled the conversion *reward* but
never pointed the sampler at the won-position *corpus*, so it trained on the
ordinary static pool where the reward barely fires. It was not the experiment, so
it does not count against the one-chunk rule; its artifacts are quarantined in
`artifacts/runs/voided_nocorpus/`. See the void log in
[`CONVERSION_RL_DESIGN.md`](CONVERSION_RL_DESIGN.md#void-log-the-first-chunk-did-not-train-on-the-corpus).

## What was run

| stage | what | where |
| --- | --- | --- |
| corpus | 2354 won positions (1660 winning / 378 crushing / 316 mate), 1700 from real Lichess bot games + 654 from shipped-policy bench self-play, deduped by FEN, drawn round-robin across strata | `conversion_corpus.py`, dataset `conversion_positions_v1` |
| reward | cp-loss + threshold-crossing drop penalty + mate-progress credit, legal branch only, behind `rl_conversion_reward` | `rl_env.conversion_shaping` |
| gate | reward decomposition on the base model, pre-registered thresholds | `scripts/conversion_reward_decomp.py` |
| chunk | 1 chunk x 4 heavy-blend steps from `commscale5_sft-3e25da17`, rehearsal anchor rebuilt from that base's own sampler, boundary gating, static won-position pool | `conversion_rl_run.py` |
| verdict | always-score wide bench + conversion metrics + Stockfish eval buckets + Elo rung | `scripts/conversion_verdict.py` |

Design and the pre-registered gate: [`CONVERSION_RL_DESIGN.md`](CONVERSION_RL_DESIGN.md).

## The gate passed — the reward was real

The decomposition (1024 candidates, 128 corpus positions, base model) split every
candidate's reward into `legality + cp_loss + conv_mate - conv_drop = total` and
reproduced the production reward exactly:

* conversion terms carried **15.4%** of *within-group* reward variance
  (`cp_loss` 79.3%, `legality` 5.4%, `conv_drop` 9.5%, `conv_mate` 5.9%);
* the drop penalty fired on **8.5%** of legal candidates, mate credit on 6.0%;
* 32% of groups had conversion spread at all.

Both pre-registered thresholds (>= 5% variance share, >= 5% fire rate) cleared.
This is not the R1-Zero failure mode of training on a term that never registers.

One caveat was recorded **before** training and is the leading explanation of the
result: the conversion terms never changed *which* candidate ranked first in its
group (0% argmax flips). They re-ordered the tail, not the head.

## Training

4 steps on the won-position pool (128 sampled positions per step, drawn
round-robin across `winning` / `crushing` / `mate`), rehearsal weight 1.0 at
batch 112, boundary gating on. Final step: mean reward 0.83, legal rate 1.00,
legal spread 0.31, collapse rate 0.0, wing fraction 0.09, 6% of groups gated
out. The 20+20 gate bench (stop signal only, never the verdict) read greedy
completion 85% / match 0.42, sampled 85% / 0.45. Nothing about the run itself
looked broken.

## Verdict: always-score, 50 games each, guard arm `guards`

`guards` is the live serving configuration (mate guard + draw guard, confine 2,
hang filter off), so both sides are measured exactly as the app plays.

### The wide bench (the axis promotion uses)

| metric | parent | child | delta |
| --- | ---: | ---: | ---: |
| completion | 100% | 100% | — |
| match score | 0.75 | 0.74 | −0.01 |
| blunder rate | 15.75% | 16.86% | +1.1pp |
| severe blunder rate | 4.94% | 5.18% | +0.24pp |

A tie, with a slight downward tilt. Nothing here is outside 50-game noise.

### Conversion (the metrics the lane exists for)

Engine-free tally over the archived games, from the shared audit primitive
(`bench_forensics.conversion_stats` — never a second counter):

| metric | parent | child | Fisher p |
| --- | ---: | ---: | ---: |
| games that reached +300 | 34 | 37 | — |
| **converted to a win** | **27 (79.4%)** | **28 (75.7%)** | 0.78 |
| drawn from winning | 5 | 9 | 0.38 |
| lost from winning | 2 | 0 | — |
| mate-in-one taken | 29/29 (100%) | 29/29 (100%) | — |
| median model moves after crushing | 8 | 7 | — |

Stockfish half (depth-12 audit pass over the same games). Conversion counted from
the evaluation rather than the game record is the stricter measure, because it
also counts advantages that were given back before the game ended:

| metric | parent | child | Fisher p |
| --- | ---: | ---: | ---: |
| conversion from +300 | 29/40 (72.5%) | 29/45 (64.4%) | 0.49 |
| conversion from +900 | 29/30 (96.7%) | 29/30 (96.7%) | 1.00 |

Severe-blunder rate by pre-move eval bucket — the "worst when crushing" number
this lane targeted:

| bucket | parent | child | Fisher p |
| --- | ---: | ---: | ---: |
| balanced | 4.68% | 6.18% | — |
| better | 6.35% | 7.12% | — |
| winning (+300..+900) | 5.13% | **8.38%** | 0.083 |
| crushing (>= +900) | **10.65%** | **8.40%** | 0.43 |
| all moves | 4.91% | 5.09% | 0.77 |

The one number that moved in the intended direction is the crushing bucket
(−2.3pp, p = 0.43) — and it is paid for by the winning bucket immediately below
it (+3.3pp, p = 0.083), which has twice the move count. Severe-blunder taxonomy
shows the same trade: the child allows fewer mates (30 → 15) and hangs
substantially more material (49 → 83).

Game record over the 50: parent 29W-4L-17D, child 29W-5L-16D.

### Elo — the one measurement that is significant

One rung, UCI_Elo 1500, 50 games, identical policy string on both sides
(always-score + mate/draw guards), no fallback moves either side:

| | parent | child |
| --- | ---: | ---: |
| score at 1500 | **0.46** (17W 12D 21L) | **0.27** (11W 5D 34L) |
| implied rating | 1523 (full ladder, 95% CI 1470–1576) | 1327 (this rung only, CI 1213–1431, below the 1500 calibration floor) |

Score delta −0.19 ± 0.085 (z = −2.24, **p = 0.025**) — about **−145 Elo** against
this opponent. This is the only comparison in the whole verdict that clears
significance, and it is negative.

## Reading the result honestly

Most of this table is noise: 34–37 winning games per side is a small denominator
and the conversion p-values are all > 0.35. What can be said is precise:

1. **The targeted bucket did move a little — and the lane still lost.** Severe
   blunders when crushing fell 10.65% → 8.40%, the first time any intervention
   has touched that number. But the bucket just below it rose 5.13% → 8.38%, the
   overall severe rate was flat, and conversion itself fell (79.4% → 75.7% by
   game record, 72.5% → 64.4% by evaluation). Shifting a blunder from ">= +900"
   to "+300..+900" is not finishing games.
2. **The shipped-policy bench is a tie**, so there is no compensating gain
   elsewhere to trade against.
3. **The whole-game measurement is significantly worse.** 0.46 → 0.27 at the
   1500 rung (p = 0.025). Whatever the child learned about won positions, it
   costs more in the ~2900 moves per 50 games that are *not* won positions than
   it returns in the ~600 that are.

The most likely mechanism is the caveat recorded before training: the conversion
terms carried variance but never changed the top-ranked candidate in a group. RL
that only re-orders the tail teaches little the cp-loss term was not already
teaching — while still spending 4 steps of drift on a narrow, unrepresentative
distribution. Training exclusively on won positions is itself the hazard: the
model spends every gradient step on 12% of the positions it will actually face,
and the Elo rung is where that bill arrives.

## What this closes, and what it does not

* **Closed:** conversion as an *RL reward* target on this stack. This was the
  third RL objective (cp-loss, outcome/completion, conversion) to fail to beat
  its own SFT parent under always-score, and the first to lose a graded-opponent
  measurement outright. Treat "reward shaping on the shipped policy's own
  distribution" as spent.
* **Not closed:** conversion as a *problem*. The audit finding stands, and the
  two live levers are untouched by this result — serving-side finishing guards
  (already merged; ladder-gated) and SFT data. Note that the mate guard is
  visible in both columns above: mate-in-one is now 100% in both, versus ~60% in
  the pre-guard Lichess audit. The serving lane fixed the mate half of the
  finding without any training at all.
* **Kept:** the corpus (`conversion_positions_v1`) and the decomposition harness
  are reusable, and `scripts/conversion_verdict.py` is now the one command that
  compares any two checkpoints on conversion the way promotion decides.
* **For the next reward experiment:** pre-register **argmax-flip rate** beside
  variance share. A term with variance but 0% flips cannot move an argmax policy,
  and that is exactly what happened here.

## Artifacts

* run status / metrics: `artifacts/runs/conversion_rl.json`,
  `docs/research/conversion_rl_results.json`
* reward decomposition: `artifacts/runs/conversion_reward_decomp.json`
* verdict comparison: `artifacts/runs/conversion_verdict.json`
* benches: `artifacts/runs/widebench_argmax_guards_{commscale5_sft-3e25da17,convrl_rl-ad076a14}.json`
* Elo rung: `artifacts/runs/elo_convrl_rl-ad076a14_guards.json`
* voided first attempt: `artifacts/runs/voided_nocorpus/`
* registry entry: `convrl_rl-ad076a14` (registered, not promoted)
