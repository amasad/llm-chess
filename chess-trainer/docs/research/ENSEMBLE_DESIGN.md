# Ensembling different-lineage checkpoints — design and pre-registration

Task #440. **Written before the Stage-0 probe ran.** The floors in section 4
are the ones the probe code carries in `ensemble_probe.GATES`; the verdict
(`ENSEMBLE_VERDICT.md`) reports against these numbers and nothing else.

## 1. The question

The shipped policy scores every legal move with **one** checkpoint and plays
the argmax (`ARGMAX_EVERY_MOVE_VERDICT.md`). We have a shelf of checkpoints
from genuinely different lineages — different corpora, different scales,
different parents, one trained by RL rather than SFT. Averaging decorrelated
scorers is the oldest free strength gain there is, and it needs no training.

Two things make this worth a lane even though it is cheap:

* If the members' errors are **independent**, combining their scores should
  beat the best single member for free (at N× inference).
* If they are **not** — if four checkpoints we believe are different pick the
  same move nearly everywhere — that is a finding about a year of composition
  A/Bs, not a null result. Disagreement rate is the headline number either way.

### This is not the retired vote

The vote (`vote-preserving RL`, retired July 2026) was *one* model sampling
several completions and playing the majority. It measured that model's own
decoding noise. This is *several different models* scoring the same legal set
under teacher forcing — zero sampling noise in any member, so any disagreement
is a real difference of opinion between two sets of weights.

## 2. Members

All four are terse-format `tinker://` checkpoints (Tinker `compute_logprobs`
is the only teacher-forced scorer we have; River exposes none and the
Fireworks deployments are deleted). They share a base model and tokenizer, so
their prompts and completions are byte-identical and their scores are
index-aligned over `chess_core.legal_moves_sorted`.

| id | lineage | why it is different | wide bench (50g) | ladder |
|---|---|---|---|---|
| `commscale5_sft-3e25da17` | commscale: 2M rows, 8% CoT blend, from `commscale_sft` | the pinned default, and the strongest thing we have | match 0.34, blunder 15.0% | **1523** |
| `eg30_sft-ccbf713a` | endgame sweep: 400k rows, **30% endgame**, from the commscale line | a deliberately different *composition* — endgame-heavy | match 0.49, blunder 15.8% | 1383 |
| `abv_sft-f060a9ce` | CoT A/B arm `v2commentary`: 160k rows, from **`scale30m_sft`** | a different *parent and vintage* — never saw the commscale corpus | match 0.45, blunder 13.7% | — |
| `vote14_rl-fbf46f59` | vote-preserving **RL** v14, 4 steps | a different *training objective* entirely (RL, not SFT) | match 0.34, blunder 15.3% | 1346 |

**Anchor / strongest single member: `commscale5_sft-3e25da17`.** The ladder is
the instrument that decides promotions and it rates commscale5 140 Elo above
the next-best rated member; `eg30`'s higher bench match score is exactly the
kind of static-pack lead that `SEARCH_TWO_PLY_VERDICT.md` showed does not
survive contact with games. Every offline and ladder comparison in this lane is
against the anchor, never against the average member.

Four is the whole roster. Inference cost is members × legal moves per ply, so
this lane never grows past a handful by construction.

## 3. Combination rules (both fixed in advance, no combiner is trained)

Raw summed completion logprobs are **not** comparable across adapters: each
LoRA has its own calibration and its own absolute scale, so a plain sum would
let whichever member happens to be most confident dictate every pick. Both
rules therefore normalise **within a position, per member** first.

1. **`zmean`** — z-score each member's score vector over the position's legal
   moves (`(s − mean) / stdev`, all-zeros if the spread is zero), then take the
   arithmetic mean across members. Keeps the *size* of a member's preference
   gap, in units of that member's own spread.
2. **`rankmean`** — replace each member's scores with their average ranks
   (ties averaged) mapped to `[0, 1]`, then take the mean. Completely
   scale-free: only the ordering survives, so one wildly-confident member
   cannot outvote three.

Nothing else is on the table: no learned weights, no strength weighting, no
per-position gating. If the mean of the normalised scores buys nothing, a
weighted mean is not the missing ingredient.

## 4. Pre-registered floors (Stage 0)

The probe runs on the frozen eval pack (`r1z2_evalpack_v1`: 200 positions,
every legal move labelled at Stockfish depth 12), applying the finishing
guards before ranking so it measures the candidate list serving actually
chooses from. Regret is mover-view centipawn loss vs the pack's best move,
clipped at 1000cp.

**Gate 1 — decorrelation exists.** Mean pairwise top-1 disagreement across the
six member pairs **≥ 0.20**. If four supposedly-different lineages pick the
same move on more than 80% of positions, there is nothing to average and the
lane closes here with that as its finding.

**Gate 2 — the combination beats the anchor where it changes its mind.** For
the better of the two rules, restricted to positions where the ensemble's pick
differs from the anchor's:

* **better/worse decision ratio ≥ 1.5** (strictly more decisions improved than
  worsened), and
* mean regret delta **≤ −10cp** with the upper end of a paired position
  bootstrap 95% CI **below 0**.

The better/worse split leads on purpose. `SEARCH_TWO_PLY_VERDICT.md` passed
every mean-regret gate on this exact pack and then bought 0 Elo; the lesson
recorded from it is that a mean over a static pack, dominated by a few
huge-regret positions, does not predict games. Medians and the changed-decision
split are reported next to every mean in this lane.

**Gate 3 — non-inferior ranking.** Ensemble best-move rate ≥ the anchor's.
A combination that ranks the pack worse than its best member is not worth 4×
the inference no matter what the regret mean says.

All three must pass to spend a ladder A/B. Any failure closes the lane at
Stage 0.

## 5. Serving path (built regardless, flag-gated, default off)

`ENGINE_ENSEMBLE=1` turns it on. `chess_trainer.ensemble` scores the legal set
with the anchor plus `ENGINE_ENSEMBLE_MEMBERS` concurrently, normalises per
member, combines by `ENGINE_ENSEMBLE_RULE`, and hands one score vector back to
`constrained_terse_argmax`, which then runs the **existing** finishing guards
and picks as it always has. Guards after combination, unchanged.

Never break a game: every member call is wrapped in the same resilient client
the eval harnesses use (`ResilientSamplingClient` + `run_resilient`, the
hung-session watchdog), the member wave runs under one wall-clock budget whose
stragglers are abandoned rather than joined (a hung session must not stall the
move), and **any** member failure, timeout, or candidate-list mismatch
degrades that ply to the anchor's own scores — i.e. exactly the shipped
single-checkpoint policy.

The policy label carries the rule and the member roster, so an ensemble rung
can never be merged with a one-model rung in the ladder's rung cache.

## 6. Ladder A/B and the verdict

`chess_trainer.ensemble_ab` plays two arms on the same rungs, same games, same
guards, same checkpoint as anchor — the only difference is `ENGINE_ENSEMBLE`.
Each arm is a child process (serving flags are read at import time in several
places) and neither annotates the registry (`elo_ladder` replaces a
checkpoint's `elo_ladder` metrics wholesale; a 4-rung A/B must not destroy the
anchor's production 6-rung rating). Both arms are priced: calls, tokens and
seconds per move, reported as a multiple.

* **BEAT** — ensemble Elo separated from the *anchor's* CI (not the average
  member's). Ship behind the flag and spec distilling the ensemble's picks into
  training rows for a single checkpoint.
* **MATCH / LOSE** — close the lane, and record what the disagreement numbers
  say about how different our vintages actually are.
