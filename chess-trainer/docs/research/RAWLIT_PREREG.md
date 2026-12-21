# RAWLIT pre-registration -- raw chess-literature pretraining stage before terse SFT

Task #522. Fixed BEFORE any training. The campaign driver is
`chess_trainer/rawlit_run.py`; results land in `RAWLIT_VERDICT.md` +
`rawlit_results.json`.

## Question

Does front-loading a large volume of **unanchored raw chess text** (books,
annotated-game comments, articles -- plain next-token rows, no FEN grounding)
onto a fresh `Qwen/Qwen3-8B` make the subsequent terse SFT land higher **at
matched terse budget**? This is an **additive pretraining stage** in the
ChessGPT style (extra tokens on top of the terse budget), NOT a re-run of the
fixed-budget placement/dose A/Bs.

Honest priors, stated up front:

- Commentary-first placement bought nothing in continuations (staged -0.12 vs
  interleaved, `COTORDER_VERDICT.md`), and the ~8% dose peaks within a fixed
  budget (`COMMDOSE`). Both held total rows fixed; neither tested an additive
  stage from a fresh base.
- Pure-commentary SFT dose decayed early on every base it was scaled on
  (`RIVERCOMM_VERDICT.md`; rank-32 caveat).
- The terse 5x scale step regressed on the ladder (-63/-75 Elo) and 2000 Elo
  extrapolates to ~25B rows. **The testable claim is a level/slope shift at
  1M terse rows, NOT "reach 2000 Elo"** -- no 1M-row endpoint can show that.

## Drift from the task text (pre-declared)

The task names "the byte-identical 1M-row corpus the fresh-base placement
campaign trained" and "the already-benched interleaved control checkpoint from
that campaign". That campaign's artifacts do not exist in this workspace, in
object storage, or in any reachable branch (its corpus was never mirrored --
the builder only pushes corpora with an endgame slice -- and its checkpoint
pointers lived in its own unmerged branch). The campaign is therefore
**self-contained**: both arms train here, from the same fresh base, on a
corpus built by the production builder (`prodmix_run._build_corpus`) with the
digest recorded. Cross-references go to `COTORDER_VERDICT.md` (which parked
fresh-base ordering) and `RAWTEXT_VERDICT.md` / `RAWTEXT_SUPPLY.md` instead of
the unavailable fresh-placement verdict.

## Supply audit + GO/NO-GO (gate declared before the books build ran)

**Threshold: the curated unanchored pool must hold >= 50M tokens, or the task
shrinks to a supply NO-GO record.** Rationale, fixed before measuring books:
the cotorder staged arm already showed a ~25.8M-token commentary stage (80k
rows x ~322.8 tok) is not enough to move a 1M-row run; an additive stage worth
one full training slot must be materially bigger -- >= 2x that stage, i.e.
comparable to the terse corpus's own token mass (~78M total tokens for 1M
rows). Bulk "chess-filtered" crawls stay excluded (proven noise,
`RAWTEXT_SUPPLY.md`).

Pool composition:

- `rawtext_chunks_v4` (mirrored, meta verified): **124,368 rows / 67,049,380
  tokens** across video, pgn comments, stackexchange, wikipedia, chessable,
  reddit. Already clears the gate on its own, so GO/NO-GO does not hinge on
  the books build.
- `rawtext_chunks_v5` = **books-only delta** (`RAWTEXT_SOURCES=books`,
  `RAWTEXT_PRIOR=rawtext_chunks_v4`, budget 0 = mine dry): the 14
  public-domain books the structured lane could only use at ~10 rows/book
  (FEN dedup killed structured yield, not text access -- the PD-books OCR
  lane). Measured: **1,311 rows / 701,166 tokens** from the 14-book
  inventory (0.9-minute build). Books are a small additive bonus, not the
  pool -- consistent with the OCR lane's finding that these books are thin.
- **Total pool: 67,750,546 tokens / 125,679 rows -> GO.**

## Arms (one campaign, `rawlit`, all from fresh `Qwen/Qwen3-8B`)

| arm | trains on | init |
|---|---|---|
| `control` | the shared 1M-row corpus, file order | fresh base |
| `rawstage` | raw-literature stage corpus, file order | fresh base |
| `treat` | the SAME 1M-row corpus file, file order | `rawstage` final **training state** |

- **Stage corpus:** v4 + v5 concatenated, deduplicated by chunk key at build
  (v5 is books-only, disjoint from v4 by source), shuffled once with seed 522,
  minus a **2,000-chunk held-out slice** (for boundary perplexity; never
  trained). One epoch, no token cap.
- **Terse corpus (shared file, digest recorded):** the production recipe at
  1M rows -- fresh general-cache tail at offset **60,600,000** + 30% pre-blend
  endgame (seed-3000 Syzygy lineage, FEN-deduped against every prior endgame
  cache and small-piece general FENs), realistic move counters, then the
  standard ~8% CoT blend (`commentary_cot_cp15_v9`, 80,000 structured rows --
  supply 163k >= budget, so no raw fill), corpus shuffle 392 / blend shuffle
  0. Both `control` and `treat` train the byte-identical file; the campaign
  records the corpus file's line-multiset digest and both arms' dataset path
  must be that one file.
  - Offset derivation: local registry absent in this workspace; an
    object-storage scan of every mirrored corpus meta puts the maximum
    consumed frontier at 60,600,000 (`fresh2m` = 58.6M offset + 2.0M
    consumed; every other meta ends lower). Residual risk that an unmerged
    campaign consumed past this is accepted and does not affect internal
    validity (both arms share every row).
- **Trainer shuffle OFF (`SFT_SHUFFLE=0`) for all three arms** so the stage
  boundary is real and both SFT arms see identical batches in identical
  order.
- **Recipe (all arms):** rank-128 LoRA, batch 128, constant LR 2e-4 (no
  warmup, no decay -- a schedule would confound the stage boundary), 1 epoch.
  Steps: control/treat 7,813 each; rawstage = ceil(stage_rows/128).
- **Adam-state carry (accepted confound, declared):** the only continuation
  mechanism in this stack is `create_training_client_from_state`, which
  carries optimizer moments across the stage boundary (there is no
  weights-only warm start for LoRA state here). The treatment therefore
  tests "stage + carried optimizer state", exactly like every staged arm
  before it (cotorder staged arm precedent).
- **LoRA capacity caveat (declared):** rank 128 is the production standard
  and caps what pretraining can store; a null result does NOT rule out
  full-parameter raw pretraining. Full-param is a recorded escalation option
  for a follow-up, never run in this task.
- Stage checkpoint registers as `modes=terse` and is never promoted; nothing
  in this campaign touches the serving `default` pointer.

## Metrics and decision rule (fixed)

Gate per SFT arm: the standard 50+50-game wide bench (sampled + greedy) plus
a 50-game always-score argmax bench (the shipped policy), via the shared
bench lanes; `rawstage` gets no wide bench (it has never seen a FEN --
characterized descriptively instead).

- **Primary axes (both must hold to call a win):**
  1. Sampled completion_rate: `treat - control` must exceed
     `ab_stats.cross_arm_threshold(games)` (+/-0.200 at 50+50; +/-0.115 at
     150+150).
  2. Move-level legality under the shipped policy: argmax-bench
     `fallback_move_rate` (share of moves the legal-argmax rescue had to
     play) must not be worse by more than **3pp** (pre-registered fixed band;
     per-move SE at n~3.5k moves is ~0.8pp, inflated ~3x for game
     clustering).
- **Secondary (reported with bands, never gating):** sampled match_score,
  greedy completion/match, blunder + severe-blunder rates, median forfeit
  ply.
- **Shipped-policy guard (cotorder rule):** argmax greedy match_score must
  not lose to control beyond the band, else the win is vetoed
  (`verdict_fallback.pick_guarded_winner`).
- **CoT-interface guard:** frozen-pack CoT metrics for `treat` vs `control`
  through `cot_guard` -- **reported, not disqualifying** (thresholds were
  calibrated for continuations; both arms carry the same 8% blend).
- **Corroboration:** `verdict_fallback.corroborate` with any registry Elo on
  the arms; a bench win the ladder reverses is "not corroborated".
- **Escalation (games):** if the sampled-completion delta is inside the band
  at 50 games, re-bench `control` + `treat` at **150 games** (decision
  recorded in the campaign doc BEFORE the re-bench), then decide at the
  150-game band. No further game escalation.
- **Escalation (budget):** a **larger terse budget** run is proposed as a
  follow-up task ONLY if the treatment separates beyond the band here. Never
  run inside this task.

**Verdict mapping:** win on both primaries + guards + corroboration ->
**lever OPEN** (raw pretraining shifts the curve; escalate budget as
follow-up). Anything else -> **lever CLOSED at this budget** (including
"treatment worse beyond band", recorded as harm). Either way the verdict
publishes through the shared table guard with cross-references, and memory is
updated.

## Stage-boundary characterization (descriptive ONLY -- never in the rule)

1. **Held-out chess-text perplexity:** mean per-token logprob over a fixed
   512-chunk subsample of the 2,000-chunk held-out slice, scored on (a) the
   fresh base and (b) the `rawstage` checkpoint. Expected: large drop.
2. **Terse-interface probe:** frozen-pack terse legality/format rate for the
   same two, expected ~0 for both (the stage teaches prose, not FEN->move) --
   recorded so nobody later reads the stage checkpoint as a chess engine.

## Ops (standard contract)

Arm-file launcher (`.arm-rawlit` / `rawlit_campaign.json` resume), one
training at a time (serial: control -> rawstage -> treat), run-status lease +
per-arm run docs, checkpoint+resume everywhere, bench trend rule (2+
consecutive degrading benches = stop), status polls <= 1/5min. Forecast: each
SFT arm ~11-30h at recent 8B rates, stage ~similar token mass to one SFT arm;
benches ~1h per arm pair. Total ~2.5-4 days serial.

## Addendum (2026-08-08, post-launch, pre-data)

Task #479 ("commentary-first teaching from scratch" -- the fresh-base placement
campaign whose interleaved control this task's original spec referenced) merged
into the project mainline minutes AFTER this campaign launched. Its outputs are
not readable from this task's isolated environment (cut before that merge), so
the self-contained two-arm design pre-registered above proceeds unchanged; no
part of the decision rule is affected. The verdict must cross-reference the
#479 fresh-base placement verdict once both are visible in one branch, and note
that this campaign's control arm (fresh Qwen3-8B, production interleaved 1M
recipe) is itself a fresh-base interleaved datapoint adjacent to that campaign's
arms -- built independently, on an independently drawn corpus window.

## Ops note (2026-08-08 ~21:35Z, mid-control-arm, pre-endpoint)

The generic ops trend rule ("degrading = stop, keep best earlier checkpoint")
fired on the control arm's mid-run watcher benches at step 4,901 (sampled
completion 75% -> 25% -> 0% across steps 3,750 / 4,333 / 4,901). Decision:
NOT stopped, and the same will apply to the treatment arm. Rationale, recorded
before any endpoint data exists: this campaign is a fixed-terse-budget A/B —
the pre-registered decision compares the two arms' 7,813-step ENDPOINTS on the
50-game wide bench; watcher points are 8+4-game curve-shapers whose sampled
axis is quantized to 25pp and has oscillated 0<->75% all run (loss normal
throughout). Truncating an arm on this signal would break the matched-budget
contrast the campaign exists to measure. Any true mid-epoch-peak effect
applies to both arms identically at matched budget and is visible in the two
bench trajectories, which the verdict must show side by side.

### Ops note (2026-08-09, post-bench): characterization crash + fix

After all four wide benches completed, the campaign crashed in
`characterize_stage`: the held-out-ppl code called `compute_logprobs` on
*training* clients, but that method exists only on the sampler API
(`AttributeError: 'TrainingClient' object has no attribute
'compute_logprobs'`). Fixed by scoring both models on
`ResilientSamplingClient`s (the stage checkpoint via its exported sampler
path) with the ppl pass routed through the hung-session watchdog. No
methodological change: same held-out chunks, same NLL math, same
descriptive-only status; all bench results were banked before the crash and
are adopted unchanged on resume. Separately, the Tinker provider had a
~45-minute outage (~01:16-02:00Z, server-side sampler-allocation config
error) during the first bench round; bench lanes resumed from their game
caches with no games lost.

## Wider re-bench pre-registration (task #547, 2026-08-09 -- declared BEFORE the re-bench runs)

One-shot confirmation bench of the SAME two banked endpoint checkpoints
(`rawlit_control_sft-0654a180`, `rawlit_treat_sft-1db3e9d3`). **Inference
only -- no training of any kind.** Driver: `chess_trainer/rawlit_rebench.py`.

- **Game count: 300 games per arm** on the standard sampled+greedy wide bench
  (shared bench lanes; game caches make partial runs resumable).
- **Decision band: `ab_stats.cross_arm_threshold(300)` = ±0.0816** on the
  sampled completion delta (treat − control), the campaign's PRIMARY 1.
- **Argmax benches are NOT rerun**: the banked 50-game always-score results
  (fallback −2.7pp, argmax match +0.090, both guards passed) are carried over
  unchanged; the shipped-policy guards are re-evaluated on those same numbers
  at the new band. Corroboration via `verdict_fallback.corroborate` with any
  registry Elo, as in the original rule.
- **One-shot: no further game escalation whatever the result.** This
  pre-registration is the only decision point.

Mapping, fixed now:

- delta > +0.0816 AND guards pass AND corroboration does not reverse it →
  **CORROBORATED** -- the machine rule now agrees with the owner's OPEN call.
- |delta| ≤ 0.0816 → **NOT CORROBORATED** -- the original +0.100 is recorded
  as consistent with noise at this budget. The owner-decision and
  machine-decision blocks in RAWLIT_VERDICT.md are preserved either way; the
  lane's status after a not-corroborated result is an owner call (the stage
  metrics stand on their own), but the verdict doc must say the wider band
  did not confirm the endpoint gain.
- delta < −0.0816 → **OVERTURNED (harm)** -- recorded as the treatment losing
  beyond the band at 300 games.
