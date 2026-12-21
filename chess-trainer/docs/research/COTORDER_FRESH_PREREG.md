# Pre-registration: commentary placement for a FROM-SCRATCH model (task #479)

**Status: pre-registered before the first arm trains.** Everything below —
design, primary metric, noise band, decision rule, escalation trigger — is
fixed in advance. The verdict doc (`COTORDER_FRESH_VERDICT.md`) may only
report against this rule; it may not invent a new one after seeing numbers.

## The question

Does a **commentary-first curriculum** help a model that starts from a raw
`Qwen/Qwen3-8B` base, or is the production **interleaved** ~8% blend already
the best placement in the from-scratch regime too?

## Why the continuation A/B does not answer it

The placement A/B settled ordering **for continuations**: three arms trained
the identical row multiset, and neither a commentary-first stage nor a
front-weighted decaying dose beat plain interleaving (the staged arm lost by
0.12 sampled match and destroyed the CoT interface; frontload's +0.027 stayed
inside the ±0.082 band at 150+150 games).

But every one of those arms continued from a parent that had already absorbed
~8% interleaved commentary across its whole lineage. A commentary-first block
on such a parent is a *tail on a saturated model*, not an **initialization**.
Whether commentary-first is a better *starting* curriculum has never been
measured — it was parked open, not closed, because it is expensive.

It is not a drop-in re-run of that A/B: from-scratch models sit on the bench
floor (the public-data lineage reads sampled match 0.04 at 10M rows), so at
the continuation A/B's 160k-row budget all three fresh arms would read ~0.00
and resolve nothing. Hence a bigger budget and a metric that actually moves
down there.

## Design (fixed)

| | |
|---|---|
| Base | `Qwen/Qwen3-8B`, **fresh LoRA** per arm (no resume, no warm start) |
| Budget | **1,000,000 rows per arm**, 1 epoch, rank 128, batch 128, LR 2e-4 |
| Corpus | 920,000 terse public Lichess-eval rows (`min_depth=20`, cache tail at `GENERAL_OFFSET_ROWS`) + 80,000 grounded commentary CoT rows (`commentary_cot_cp15_v3`) = the settled ~8% dose |
| Arms | `inter` (uniform shuffle — the production default), `staged` (all CoT rows first, then all terse rows), `front` (linearly decaying CoT density over 20 segments: ~2× mean in the first segment, ~0.1× in the last) |
| Identity | All three arms are **orderings of one row multiset**, proven by a sha256 digest over the sorted per-row digests. A mismatch is a hard failure, not a warning. Token budget is therefore identical by construction. |
| Training order | `SFT_SHUFFLE=0` — file order **is** training order (otherwise the trainer's per-epoch shuffle erases the curriculum under test) |
| Execution | Arms train **one at a time** from the same base (they would otherwise contend on one provider pool), `inter` first |

Why 1M rows: the from-scratch scale curve reads ~50% *sampled completion* at
1M rows (70% at 2M, 80% at 10M). 1M sits mid-range, where the primary metric
has the most room to move in either direction, and three serial arms are
still affordable.

### Recorded deviations from the settled production recipe

* **No Syzygy endgame slice** (the production recipe blends ~30%). Endgame
  rows are a completion lever orthogonal to placement, they cost hours to
  generate, and every arm would carry the identical slice anyway. This makes
  the arms comparable to the *public-data scale lineage* (general + CoT), not
  to production checkpoints — no arm here is promotable, which is fine: this
  is a research A/B and promotion is out of scope.
* **CoT slice `commentary_cot_cp15_v3`** (108,571 unique rows) rather than
  v5, because 80,000 unique rows must cover the whole 8% budget with **no
  repeat and no raw overflow** — a repeated or raw-padded slice would make
  "the same multiset in a different order" a weaker claim.

## Metrics

**Primary — sampled completion rate** (best-of-8 legal @ T=0.5, 50 games,
Stockfish skill 0). The from-scratch axis that actually moves at this budget.

**Primary — legality**, read at *move* level from the same bench as
`legal_move_rate = scored_moves / (scored_moves + forfeits)`: a game ends at
the first illegal move, so this is the per-move legality rate implied by the
bench, over thousands of moves rather than 50 games. Much tighter band than
completion; it is the tie-breaker the escalation rule below leans on.

**Secondary — match score** (win=1, draw=0.5), sampled and greedy; greedy
completion; median forfeit ply; blunder rate.

**Secondary — always-score argmax bench** (50 games, the shipped serving
policy) — reported for every arm so a placement effect that only exists under
one decoding policy is visible.

**Guard — CoT interface** (`frozen_eval` pack: greedy legal/format rate, mean
cp regret, grounded-claim rate) for every arm. The fresh arms have no parent,
so **`inter` is the reference** for `cot_guard`; a failing guard on `staged`
or `front` is a *finding to report*, not a veto on the placement decision
(all three arms carry the identical CoT dose).

**Descriptive — stage-boundary bench.** The `staged` arm is trained as two
consecutive runs (80k CoT rows, then 920k terse rows), so its
commentary-stage checkpoint is benched (20+20 games + CoT interface) **before
terse training touches it**. This is descriptive: it says what a
commentary-only model looks like. It is never a gate.

> *Clarification added 2026-08-08, after the arms began training and without
> changing any metric or rule:* stage A's checkpoint is frozen the moment
> stage B resumes from it, so the campaign grades that checkpoint once stage B
> has finished rather than pausing training at the boundary. The model
> measured is bit-identical either way; only the wall-clock ordering of the
> bench differs, and the arm's training is not interrupted.

## Noise band (fixed)

Both primary metrics are proportions compared **between two arms**, so the
band is two standard errors of the *difference*, not of one arm:

```
band = 2 * sqrt( p̂(1-p̂) * (1/n_a + 1/n_b) )      # pooled two-proportion SE
```

* Sampled completion at n=50 per arm: **±0.20 at p̂≈0.5** (±0.18 at p̂≈0.3).
  Coarse — which is exactly why the legality tie-break and the escalation
  trigger exist.
* Move-level legality: n is the bench's move count (thousands), so the band
  is typically **±0.02–0.04**.
* Match score at n=50 per arm: ±0.14 per arm ⇒ **±0.20** on the difference.

The band is recomputed from the observed rates and counts at decision time
(pooled SE, same formula) and printed in the verdict; the numbers above are
the expected magnitudes, not hard-coded thresholds.

## Decision rule (fixed)

Let `Δ = arm − inter` on sampled completion.

1. **OPEN — placement is a lever from scratch.** An ordering arm has
   `Δ > band` on sampled completion **and** does not lose on sampled match
   score by more than its own band. Verdict: placement is a real lever for
   from-scratch runs; the follow-up is a confirmation at a bigger budget
   before anything touches the production default.
2. **REGRESSION.** An ordering arm has `Δ < −band`. Verdict: that placement
   is actively worse from scratch; interleaving stands.
3. **MATCH — close placement in this regime too.** Every ordering arm lands
   inside the band on sampled completion (after escalation, if it triggered).
   Verdict: placement is not a lever from scratch either; the production
   interleaved default is unchanged and the "left open on purpose" caveat in
   the continuation verdict is closed.

The production default does not change on any outcome of this A/B — an OPEN
verdict buys a follow-up experiment, not a promotion.

### Escalation trigger (fixed)

If the leading ordering arm's sampled-completion margin lands **inside** the
band, but move-level legality separates in the **same direction** beyond
*its* (much tighter) band, then the sampled halves of the leader and `inter`
are extended to **150 games each** (the per-game resume cache makes this
incremental: games 51–150 only) and the same rule is applied at the tighter
band.

Escalation fires **at most once**, only for the single leading arm, and only
when the two primary metrics point the same way. If completion and legality
both land inside their bands, the answer is MATCH and nothing is escalated —
"keep playing games until it separates" is exactly the failure mode this
pre-registration exists to prevent.

## What invalidates the run

* Any digest mismatch between the arms' corpora (hard failure at build time).
* An arm that does not complete its full 1M-row pass: arms are only comparable
  at equal exposure, so a short arm is reported as short and excluded from the
  decision rather than compared at face value.
* A CoT blend that had to repeat rows or fall back to raw overflow (the
  builder hard-fails instead).
