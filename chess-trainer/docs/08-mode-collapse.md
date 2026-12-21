# Chapter 8 — Breaking the wing-pawn mode collapse

By the end of the cp-loss RL campaign the engine had developed a bad habit:
instead of developing pieces it would shuffle its **wing pawns** (a/b/g/h) back
and forth. This is a classic *mode collapse* — the policy narrows onto one family
of moves and can't climb back out. This chapter is the diagnosis, the fix, and
the evidence.

The reward was **not** the culprit. An earlier round already reshaped it from
"win-probability of the resulting position" (which saturated — every legal move
scored ~0.5) to "centipawn loss vs the best move" (see
[what went wrong](07-what-went-wrong.md)). That reward genuinely discriminates:
in the measurements below the *spread of reward among legal moves* is small but
consistently **positive**. So a better move really does out-score a lazy one. The
question was why RL still wasn't using that signal to escape the wing pawns.

## The hypothesis: an exploration failure that feeds itself

RL here is GRPO. For each position we sample a **group** of candidate moves, score
them, and train on how each candidate did *relative to its group's average*
(that's the "advantage"). Crucially, if every candidate in a group scores about
the same, the group's reward variance is ~0 — there's no "this one was better"
signal — so the group is **skipped** ("nothing to learn from here").

That creates a trap:

1. The policy leans slightly toward wing-pawn pushes.
2. Now most candidates in a group *are* wing-pawn pushes — nearly identical moves.
3. Nearly identical moves score nearly identically → group variance ~0 → **skipped**.
4. Because the group is skipped, **no gradient ever pulls the policy back out.**
5. Go to 1, but worse.

The reward being discriminative doesn't help if the model never *proposes* a
developing move to contrast against. This is an **exploration** failure, not a
reward-scope failure — and the two call for completely different fixes.

## The diagnosis: instrument the collapse

To tell the two hypotheses apart we made the RL loop *count* the collapse. Every
step now logs:

- **`collapsed=k/N`** — how many of the N groups had ~zero reward variance and got
  skipped (no gradient).
- **`(passive j)`** — how many of those collapsed groups were **wing-pawn
  dominated** (≥ half their legal candidates are wing-pawn pushes).
- **`moves: wing/central/minor/castle/other/illegal %`** — the move-type mix of
  *all* sampled candidates, using one shared classifier
  (`chess_core.classify_move_type`, the same definition the
  [development benchmark](04-eval.md) uses, so the two can never
  silently disagree about what "passive" means).

Run against the campaign's frontier checkpoint (`v2_rl`), the picture is
unambiguous:

```
step 000 | mean_reward=+0.490 | legal_rate=93.75% | legal_spread=0.035 | datums=56 | collapsed=9/16  (passive 5) | wing=66% central=6% minor=8%
step 001 | mean_reward=+0.472 | legal_rate=93.75% | legal_spread=0.025 | datums=24 | collapsed=13/16 (passive 7) | wing=51% central=6% minor=18%
```

Read that off:

- **56–81% of groups collapse** and are skipped — most of the batch teaches
  nothing.
- **~55% of the collapsed groups are wing-pawn dominated** — the collapse is
  specifically onto the passive mode.
- **Half to two-thirds of every candidate the model proposes is a wing-pawn
  push**, versus ~6% central-pawn and ~8–18% piece development.
- Yet **`legal_spread` stays positive** — the reward is still discriminating; it's
  just rarely getting a diverse group to discriminate *within*.

That is the exploration-failure signature, confirmed. It is **not** the
reward-scope signature (which would look like `legal_spread ≈ 0` — good and lazy
moves scoring the same).

## The fix: add exploration pressure (config-gated, reversible)

Because the root cause is exploration, the fixes add exploration pressure and
leave the reward math alone. All are **off by default**, so the production engine
and the running campaign are byte-for-byte unchanged until you opt in.

- **`rl_entropy_coef`** (primary). Before centering a group's rewards into
  advantages, add `coef · (−Σ log p(move))` to each candidate — a per-sample
  **entropy bonus** that pays the policy for *surprising* (rarer) moves. Two
  effects: (1) it keeps the policy's probability mass spread over time instead of
  narrowing, and (2) it **re-injects variance into groups that had none on task
  reward alone** — a group of eight not-quite-identical wing-pawn pushes now has a
  gradient again, one that favours the less-common candidate. The logged
  `mean_reward` remains the raw *task* reward; the bonus only reshapes advantages.
- **`rl_explore_temperature`** (complementary). Sample the candidate *groups* at a
  higher temperature so they're more diverse to begin with. On-policy rollout
  sampling still uses `rl_temperature`, so the positions the model is graded on
  stay realistic — only the proposals explore wider. This is the lever for the one
  case the entropy bonus *can't* fix: a group of literally identical moves has
  identical tokens → identical logprobs → still zero variance.
- **`rl_collapse_std_threshold`** — exposes the historical `1e-6` skip test as a
  knob, so the collapse diagnosis can be tuned.

> The reward-scope lever (an explicit passivity penalty in the reward) was
> **deliberately not added**. The diagnosis shows the reward is already
> discriminative, so a passivity term would only invite reward hacking. If a
> future diagnosis ever shows `legal_spread ≈ 0`, that's when to revisit it.

## The evidence: does the entropy bonus break the collapse?

Same frontier checkpoint, same 2-step isolated chunk, entropy bonus on vs off:

| metric (step 0 / step 1)   | baseline (off) | `entropy_coef=0.03` |
|----------------------------|----------------|---------------------|
| collapsed groups           | 9/16, **13/16**| 7/16, **7/16**      |
| usable training datums      | 56, **24**     | 72, **72**          |
| wing-pawn candidate share   | 66%, 51%       | 50%, 45%            |
| legal_rate                  | 93.8%          | 87.5%, 82.8%        |
| mean_reward (task)          | 0.49           | 0.35, 0.40          |

The mechanism works exactly as intended: **the collapse rate roughly halves**
(the worst step, 81% → 44%) and the amount of usable gradient **triples** at the
step that was starving (24 → 72 datums). The candidate mix also tilts away from
wing pawns.

The cost is a modest dip in legality and task reward — the expected
exploration/exploitation trade. A weaker `entropy_coef=0.015` was too small to
move the collapse rate (it stayed ~69%, like baseline): the bonus has to be large
enough relative to the reward spread (`legal_spread ≈ 0.03`) to matter.

### A live 11-step campaign

To see whether the mechanism holds up over an actual (short) campaign — not just
two steps — we ran 11 steps of `entropy_coef=0.03` from the frontier on an
isolated prefix. As training progressed the collapse healed further and behaviour
broadened:

- **collapse rate fell** from 7–10/16 early to **3–5/16** by step 11;
- **legality recovered** to 88–98% (well above the 2-step dip);
- **task reward rose** to ~0.51–0.57;
- **real piece development appeared** — a late step sampled **30% minor-piece
  developing moves** with only 3/16 groups collapsed, exactly the behaviour the
  collapse had been suppressing.

But the **full-game completion rate stayed 0%** (greedy, vs Stockfish skill 0),
same as the frontier it started from — with the one real improvement that
forfeits happen *later* (median forfeit ply 16 → 18, min 6 → 8). The reading is
honest and unsurprising: the frontier base already completes 0/8 games, and
reaching non-zero completion took earlier campaigns 30+ steps. 11 steps is enough
to *demonstrate the collapse breaking* but not to *convert that into finishing
games*. The lever works; turning it into a playable strength gain is a
compute-bound, longer campaign.

**Caveat on the numbers.** These are 2-step chunks with stochastic on-policy
rollouts, so single-run `legal_rate` / `mean_reward` are noisy (one `0.015` run
wandered into messy positions and read 25% illegal at both steps — rollout
variance, not the coefficient). The **robust, repeatable** signals are the ones
the mechanism directly controls: collapse rate and usable-datum count. Precisely
tuning the coefficient — and confirming the game-level payoff (completion rate,
forfeit ply, move cp-loss) — needs a full multi-step campaign, which is the
[longer-training](../README.md) task's job. The lever is now in place for it to
use.


## The full campaign — turning the lever into a schedule

The 11-step run proved the collapse *breaks*; the question the longer campaign had
to answer is whether that **pays off at the game level** and how to *tune* it. We
branched a fresh isolated prefix (`ent_`) from the same frontier (`v2_rl`) and ran
**93 on-policy steps** in resumable 4-step chunks, benchmarking the sampler
against three signals every ~16 steps: move quality (cp-loss on a fixed-seed
position pool), the development benchmark (piece development vs wing pushes), and
greedy full-game completion vs Stockfish skill 0.

The headline: the payoff is **real but has a peak**. Holding `entropy_coef=0.03`,
the checkpoint improved monotonically for the first ~50 steps, then continued
training slowly *regressed* it. Measured against the no-entropy frontier baseline:

| steps (coef)      | cp-loss | minors dev | central:wing | dev-index | completion | frft-ply med |
|-------------------|:-------:|:----------:|:------------:|:---------:|:----------:|:------------:|
| **0 (baseline)**  | 328     | 0.60       | 1.05         | −0.50     | 0/20       | 15           |
| 17 (0.03)         | 312     | 1.00       | 1.04         | −0.15     | 0/20       | 14           |
| 33 (0.03)         | 334     | 1.30       | 1.00         | +0.25     | 0/20       | 16           |
| **49 (0.03)**     | **265** | 1.50       | 0.95         | **+0.50** | 0/20       | 18           |
| 65 (0.03)         | **249** | 1.80       | 0.47         | −0.20     | 0/20       | 16           |
| 73 (+0.015)       | 315     | 1.40       | 0.53         | −0.50     | 0/20       | **21**       |
| 81 (+0.0)         | 322     | 1.90       | 0.42         | −0.50     | **5%**     | **22**       |
| 89 (+0.02)        | 349     | 1.30       | 0.33         | −1.70     | 5%         | 21           |

Reading the arc:

- **The mechanism win is decisive and durable.** At 0.03 the per-step collapse
  rate fell from the baseline's **9–13/16 to 1–3/16**, wing-pawn-dominated
  ("passive") collapsed groups went to **zero**, and usable training datums roughly
  doubled (24–56 → 96–120). This is the robust, monotonic result.
- **Move quality and anti-passivity peaked at ~49–65 steps**: cp-loss dropped ~20%
  (328 → 249–265) and the development-index flipped from net-passive to
  net-developing (**−0.50 → +0.50**), with minor-piece development rising steadily
  (0.6 → 1.5).
- **Then it over-trains.** Past ~65 steps, wing-pawn pushes in the opening *climbed*
  (2.1 → 6.0 moves), dragging central:wing and dev-index back down and nudging
  cp-loss up. The entropy bonus rewards *any* rare move — including wing pushes — so
  running it long re-broadens the opening into flank-pawn storms mixed with the new
  development. Breaking the collapse is not the same as erasing the wing habit.
- **Game survival kept improving longer than move quality** — forfeits migrated
  from median ply 15 to **22**, average game length 16 → 22 plies — and the
  **first completed game** appeared at step 81 (5%, matching the current default).
  Completion rate was **not** decisively beaten; finishing full games needs
  sustained ~95% *greedy* legality this run never held.

#### Verdict

- **`rl_entropy_coef ≈ 0.03` for ~40–50 steps is the sweet spot.** 0.015 alone was
  too weak (confirmed earlier); sustained 0.03 broke the collapse best but
  over-trains past ~65 steps. Don't run it open-ended — stop near the move-quality
  peak.
- **Annealing to 0.0 backfires.** Dropping the coefficient to zero to "sharpen"
  the policy re-introduced passive collapse within a few steps (passive-dominated
  groups reappeared). The bonus is what *holds* the collapse down; keep some.
- **Sustained 0.02** held sampled legality highest (92–99%) but did not undo the
  entrenched wing habit — legality is necessary, not sufficient.
- **`rl_explore_temperature` does not help on top of the entropy coef.** A probe at
  `explore_temperature=1.2` only cost legality (71–93% vs 92–99%) with no reduction
  in wing pushes. The entropy coefficient is the effective lever; extra rollout
  temperature is just noise here.

The campaign's best-balanced checkpoint (49 steps, coef 0.03: cp-loss 265,
dev-index +0.50, collapse broken) is registered as a **selectable milestone** in
the checkpoint registry (label *"Entropy campaign peak"*) — the pinned default is
**deliberately unchanged**, since the completion-rate win needed to justify
promotion did not materialise.

### How to reproduce

```bash
# Diagnosis only (entropy off) — read the per-step collapsed=/passive/wing lines:
CKPT_PREFIX=exp_diag_ RL_RESUME=1 RL_STEPS=2 RL_ENTROPY_COEF=0 \
  python -m chess_trainer.rl_train

# With the anti-collapse entropy bonus:
CKPT_PREFIX=exp_ent_ RL_RESUME=1 RL_STEPS=2 RL_ENTROPY_COEF=0.03 \
  python -m chess_trainer.rl_train
```

(Seed the experiment prefix's `rl` pointer from the frontier first so both branch
from the same weights, and keep `CKPT_PREFIX` distinct so the live default is
never touched.)

### A broader prior: the SFT diversity variant

There's also an *optional* upstream lever. The default SFT dataset teaches exactly
one label per position — Stockfish's single best move — which makes the starting
policy sharply peaked and *easy* to collapse. Setting `sft_diversity_margin_cp > 0`
instead teaches **every move within that centipawn margin** of the best (capped at
`sft_diversity_max_labels`), so the model starts from a broader, higher-entropy
distribution over good moves. Whether that broader prior *survives* RL or gets
overridden is a question only a full SFT→RL comparison can answer.

#### The experiment we ran

To change **exactly one variable** we built a *controlled pair* of SFT datasets
over the **same 845 positions**: a single-best-move set (845 rows) and a diversity
set (`margin=40cp`, `≤3` labels → 1855 rows, a 2.2× labels-per-position
multiplier). Because game generation isn't reproducible (the explore engine uses
wall-clock `think_time`), we generated the diversity set *once* and **derived** the
single-best set from it by keeping only the first (best) row of each FEN — so the
two datasets cover byte-for-byte the same positions and differ *only* in how many
good moves each teaches. (`chess_trainer/experiments/build_diversity_pair.py`.)

Both were then trained identically: SFT (2 epochs, batch 64) into isolated
`dexp_div_` / `dexp_single_` prefixes, then **6 identical on-policy RL steps**
(batch 16, group 8, LR 4e-5, `min_plies=0`/`max_plies=40`, **anti-collapse
entropy OFF** — so any difference is the prior's doing, not the entropy lever's).

**GRPO candidate mix, averaged over the 6 RL steps** (the in-loop signal):

| signal (6-step avg)        | single-best | diversity |
|----------------------------|-------------|-----------|
| collapsed groups / total   | 9/96 (9.4%) | 6/96 (6.3%) |
| wing-pawn candidate share  | ~13%        | ~9%       |
| minor-dev candidate share  | ~17%        | ~25%      |

**Opening development, greedy vs Stockfish skill 0** (10 games, first 12 model
moves), on the two RL checkpoints:

| metric                | single-best RL | diversity RL |
|-----------------------|----------------|--------------|
| minors developed / 4  | 0.80           | **1.50**     |
| wing-pawn moves/game  | 1.40           | **0.60**     |
| central pawn moves/game | 1.90         | 1.90         |
| central : wing ratio  | 1.36           | **3.17**     |
| development index     | +0.10          | **+1.20**    |

**Full-game completion, greedy vs skill 0** (12 games): both **0%**, median
forfeit ply **10** for each (avg game 13 vs 11 plies). At this scale — a small
dataset and only 6 RL steps — neither checkpoint can finish a game yet, exactly as
the [longer-training](../README.md) history predicts (positive completion took
earlier campaigns 30+ steps).

#### Verdict

- **It doesn't "cure" a collapse — because in a short run neither arm collapses.**
  Both stayed near ~6–9% collapsed groups, nowhere near the 56–81% of the
  *already-collapsed* frontier this chapter diagnosed. You can't cure a disease the
  patient doesn't have yet. So the framing "does diversity survive RL as a collapse
  cure?" is the wrong question for a fresh prior.
- **But the broader prior demonstrably survives RL as a *less-passive policy*.**
  After identical RL, the diversity checkpoint develops **nearly 2× the minor
  pieces** (1.50 vs 0.80), plays **less than half the wing-pawn moves** (0.60 vs
  1.40), and has a **2.3× healthier central:wing ratio** (3.17 vs 1.36). Two
  independent measurements agree — the in-loop GRPO candidate mix *and* the greedy
  development benchmark — so it isn't 10-game noise. Notably the single-best arm
  survived slightly *longer* (8/10 forfeits vs 10/10), which by the
  [survival confound](04-eval.md) would inflate *its* move counts of
  every kind — yet it still developed less and shuffled more wing pawns, so the
  confound works *against* the diversity result and it holds anyway.
- **Reading:** the diversity prior attacks the collapse's *fuel* (a policy already
  leaning toward passive wing-pawn pushes) rather than the collapse itself. It
  makes the starting and post-RL policy broader and more developing, which is
  exactly the tendency the entropy bonus has to fight in-loop.

The production-scale proof — 2,899 positions, 30 RL steps, two full arms — is in
[Chapter 9](09-diversity-at-scale.md). Short version: zero passive
collapses across all 30 steps of both arms, and both arms already beat the
single-best default's median forfeit ply after fewer than half the RL steps.

Next: [Chapter 9 — Production-scale diversity proof](09-diversity-at-scale.md).
