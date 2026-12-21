# Chapter 9 — Production-scale diversity proof: does it make a stronger real engine?

Chapter 8 showed the diversity SFT prior survives RL as a less-passive policy —
but only at toy scale (845 positions, 6 RL steps, 0% completion both arms). The
open questions were: does the effect hold at **production scale**, and does the
diversity prior **complement the entropy bonus** to compound the anti-collapse
benefit?

This chapter is the production-scale proof.

## The setup

| axis | value |
|---|---|
| Dataset | 2,899 unique positions, 5,903 diversity rows (2.04× labels/position) |
| Diversity margin | 40 cp, ≤ 3 labels per position |
| SFT | 2 epochs, batch 64, LR 2e-4, on the diversity dataset |
| RL | 30 on-policy steps, batch 16, group 8, LR 4e-5, `min_plies=0`, `max_plies=40` |
| Arm A | diversity SFT → RL with `rl_entropy_coef=0` |
| Arm B | diversity SFT → RL with `rl_entropy_coef=0.03` |
| Baseline | current default (`rl-0fe33540`): single-best SFT → 82-step RL, `entropy=0` |
| Checkpoint prefixes | `prod_div_` (arm A), `prod_div_ent_` (arm B) |

Dataset was built with `chess_trainer/experiments/build_diversity_pair.py` using the
env-var path overrides added this chapter (`DIV_DATASET_PATH`, `SINGLE_DATASET_PATH`,
`DATASET_PATH` for `sft_train`).

## RL-loop evidence: 30 steps, no passive collapse

The most striking headline from the in-loop diagnostics across all 30 steps of
both arms: **zero passive collapses in 450 GRPO groups**.

The collapsed frontier from Chapter 8 had 5–7 passively-collapsed groups out of
16 per step (31–44% of steps collapsing onto wing-pawn shuffling). Here, even
though the arms ran for 30 full steps:

| metric (30-step average) | Arm A (entropy off) | Arm B (entropy 0.03) |
|---|---|---|
| passive collapsed groups / total | **0 / 450** | **0 / 450** |
| wing-pawn candidate share | ~12% | ~13% |
| minor-dev candidate share | ~19% | ~17% |
| legal rate (late steps) | 75–97% | 71–95% |

Compare the collapsed frontier: wing=51–66%, passive 5–7/16 groups, legal_rate
stagnating. The diversity prior shifts the starting policy far enough from the
wing-pawn fixation that GRPO never gets trapped in the passive mode — not even
after 30 steps.

## Benchmark results vs the current default

### Completion benchmark (greedy vs Stockfish skill 0)

| checkpoint | steps | completion | median forfeit ply | avg game plies |
|---|---|---|---|---|
| **Default** (`rl-0fe33540`) | 82 | **5%** | 17 | 17.4 |
| Arm A (diversity, entropy off) | 30 | 0% | **18.5** | **21.1** |
| Arm B (diversity, entropy 0.03) | 30 | 0% | **21.5** | 20.3 |

Both arms reach a **higher median forfeit ply than the default after only 30
steps**, despite the default having had 82 steps of RL. Arm A's games ranged all
the way to 41 plies (max); arm B's forfeit plies clustered 10–26, showing very
consistent mid-game survival. The diversity prior reaches the default's survival
level in fewer than half the RL steps — a clear efficiency gain.

0% completion at 30 steps is expected: the pattern across all prior campaigns is
that non-zero completion typically needs 50+ steps. The forfeit-ply distribution
is the honest early signal, and it tells an unambiguous story here.

### Development benchmark (greedy, 8 games, first 12 model moves)

Survival-normalised rates so the result is not inflated by checkpoint strength:

| metric (per-move rate) | Default | Arm A | Arm B |
|---|---|---|---|
| wing-pawn rate | *(not measured)* | **0.175** | 0.271 |
| minor-dev rate | *(not measured)* | **0.333** | 0.300 |
| central:wing ratio | *(not measured)* | **1.50** | 0.89 |
| dev shape index | *(not measured)* | **+0.25** | +0.16 |

Arm A shows the best development shape: one in three moves develops a minor piece,
and central pawn moves outnumber wing-pawn pushes 1.5:1. Arm B develops similarly
well (30% minor-dev) but allows more wing-pawn moves, depressing the central:wing
ratio to sub-1.

## The compounding question: does diversity + entropy compound?

The short answer: **it depends which axis you measure.**

- **Survival (forfeit ply):** arm B (entropy 0.03) is better — median 21.5 vs 18.5.
  The entropy bonus keeps GRPO groups from ever going low-variance, so more gradient
  flows and the model improves legality faster.

- **Development shape:** arm A (entropy off) is better — lower wing-pawn rate,
  higher minor-dev rate, better shape index. The diversity prior alone provides
  ample exploration; the entropy bonus appears to add *undirected* exploration that
  occasionally wanders into wing-pawn territory without penalty.

- **No passive collapse:** **identical** — both arms had zero passive collapses
  for all 30 steps. The diversity prior already prevents the passive mode; the
  entropy bonus adds nothing on this axis when starting from a diverse prior.

**Reading:** the two levers target different things. The diversity prior attacks
collapse *prevention* (keeping the starting policy away from the fixated mode
before RL begins) and shapes *openings*. The entropy bonus attacks collapse
*recovery* (injecting gradient back into already-zero-variance groups) and boosts
*survival*. Starting from a diversity prior, the entropy bonus is not needed for
collapse prevention — but it still helps the engine stay alive longer, suggesting
the two levers are complementary rather than redundant.

## Head-to-head vs the entropy anti-collapse campaign

The honest question isn't just "does the diversity prior beat the single-best
*default*" — it's "does it beat the *best* checkpoint the entropy campaign ever
produced" (Chapter 8's ~49-step `entropy_coef=0.03` peak). Same move-quality probe
(avg centipawn-loss vs Stockfish's best, teacher depth 12), lower is better:

| Metric | Single-best baseline (`v2_rl`) | Single-best **peak** (~49 steps, 0.03) | Single-best late (~81 steps) = default | Diversity Arm A (30 steps, entropy 0) | Diversity Arm B (30 steps, 0.03) |
|---|---|---|---|---|---|
| Avg cp-loss (lower better) | 328 | **265** | 322 | 340 | 306 |
| Completion rate | 0% | 0% | **5%** | 0% | 0% |
| Median forfeit ply | 15 | 18 | 22 | 18.5 | 21.5 |
| Avg game length | 16 | 18 | 22 | 21.1 | 20.3 |
| Per-step collapse | 9–13/16 | 1–3/16 | 5–9/16 | 0–7/16 | 0–2/16 |
| Passive-dominated groups | many | 0 | some (creeping back) | **0 (all 30)** | **0 (all 30)** |

**The honest reading — the diversity prior does not yet win outright:**

- **Move quality:** the single-best entropy *peak* (265 cp-loss) is still the best
  of any checkpoint. The 30-step diversity arms (306–340) do not beat it. Arm B
  edges past the baseline and the default; Arm A is actually the weakest on this axis.
- **Completion:** the single-best *late* run (5%) remains the only checkpoint that
  finishes games. Both diversity arms sit at 0%, tied with the entropy peak.
- **Where the diversity prior clearly wins:** it reaches the 49–81-step *survival*
  levels in just 30 steps, and holds **zero passive-collapsed groups the entire
  run — even Arm A with entropy OFF.** The entropy peak needed the bonus to get
  there; the late run let collapse creep back. The diversity prior is a more
  *efficient and structurally stable* route to the anti-collapse behavior, not a
  free upgrade on raw strength.

Caveat: cp-loss here is over 30 freshly-sampled positions (a different set than
Chapter 8's, legal rate 70–77%), so treat ±30 cp as noise.

**Verdict on the head-to-head:** the diversity prior is a better *foundation*
(collapse-proof in half the steps, no entropy bonus required), but at 30 steps it
has not surpassed the entropy campaign's best on the two metrics that define "a
stronger real engine" — move quality and completion. Confirming the foundation
translates into a genuinely stronger engine requires the longer continuation run.

## Continuation run: does extending past 30 steps break the completion barrier?

We continued both arms to answer the promotion question head-on. All numbers
below are the completion benchmark on **20 games**, greedy vs Stockfish skill 0
(the earlier per-arm numbers were 10 games, so we re-benchmarked the 30-step
checkpoints on 20 games for an apples-to-apples comparison):

| Checkpoint | RL steps | Completion | Median forfeit ply | Avg plies |
|---|---|---|---|---|
| Arm B (entropy 0.03) | 30 | 0% | **25.0** | 22.3 |
| Arm B (entropy 0.03) | 51 | 0% | 16.0 | 16.0 |
| Arm A (entropy off) | 42 | 0% | 19.5 | 21.1 |
| Live default (`rl-0fe33540`) | 82 | **5%** | 17 | 17.4 |

**The extension did not break the completion barrier — every diversity checkpoint
is still 0%.** Two clear findings:

- **Arm B regressed under extension.** Median greedy forfeit ply fell from 25
  (@30) to 16 (@51). The in-loop wing-move fraction crept from ~13% up to 25–32%
  over the added steps — the entropy bonus, useful early for escaping collapse,
  keeps paying for wing-pawn exploration once legality is already solved, and that
  exploration erodes greedy survival. This is the same "wing-pawn drift when
  training runs long" failure the v3 campaign hit.
- **Arm A (entropy off) held a healthier shape but didn't win either.** At 42
  steps its move mix stayed clean (wing 9%, minor development up to 41%), yet its
  median forfeit ply (19.5) still landed *below* arm B @30 (25) and it never
  finished a game.

**Conclusion:** on this foundation, the diversity arms *peak around 30 steps* and
more RL steps of the same recipe do not translate into completion — they plateau
or regress. The 0% completion wall is not a step-count problem; breaking it needs
a different lever (e.g. a reward that credits *finishing* a game rather than only
per-move centipawn loss, a lower learning rate to consolidate rather than drift,
or a weaker-opponent curriculum), not simply a longer run. The strongest
diversity checkpoint on greedy survival remains **arm B @30 steps** (median
forfeit ply 25), but it is still not promotable over the default's 5% completion.

## Verdict

1. **Production scale confirms the small-experiment result.** A broader SFT prior
   (multi-label, 40 cp margin) survives 30 steps of on-policy RL as a demonstrably
   less-passive policy — zero passive collapses across all 450 GRPO groups, wing-pawn
   candidate share ~12–13% vs 51–66% on the collapsed frontier.

2. **The diversity prior is more RL-efficient.** Both arms reach the single-best
   default's survival level (median forfeit ply 17) in fewer than half the steps.

3. **The levers compound but target different things.** Diversity prior → better
   development shape and collapse prevention. Entropy bonus (on top of diversity
   prior) → better survival. The two are complementary, not redundant.

4. **Neither arm is ready to promote today** — 0% completion at 30 steps is below
   the current 5%. More steps of the same recipe don't close the gap.

Next: [Chapter 10 — The vote-preserving RL campaign](10-vote-preserving-rl.md).
