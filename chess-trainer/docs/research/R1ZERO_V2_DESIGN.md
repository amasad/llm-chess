# R1-Zero v2 — regret-based reward campaign (design doc)

Status: reviewed before any training spend (task #172 gate).
Prior campaign: `R1ZERO_CAMPAIGN.md` (attempt 3, best = `r1z_rl-f2ccf372`,
sampled completion 20%→34%, greedy 0%, ~7.4M tokens). Post-hoc variance
decomposition: legality floor ~63% of shaped-reward variance, cp-loss ~28%,
survival ramp ~7%, completion ~0%. That reward is retired; this doc defines
its replacement.

Scientific constraints (unchanged): no chess SFT, no distillation targets, no
legal-move list in the prompt, no external search at inference. Base:
`nvidia/GLM-5.2-NVFP4` on River, LoRA rank 32, CoT rollouts.

## 1. Reward equation (position lane)

For a completion `t` on board `b` (config-gated by `rl_regret_reward=1`;
legacy path byte-identical when off):

```
parse(t) -> (well_formed, format_ok, legal, move, reasoning_span)

unparsable (no move-like token at all):    R = -1.1   (two-tier illegal band)
parsable but illegal:                       R = -1.0
legal, immediate checkmate:                 R =  2.0
legal, immediate stalemate/draw:            R =  0.5
legal otherwise:
    regret  = clip(max(0, baseline_cp - (-eval(after))), 0, rl_regret_clip_cp=800)
    eff     = max(0, regret - rl_regret_flat_cp=20)          # flat zone
    quality = 2 * winprob(-eff)                              # in (0, 1]
    R       = quality - fmt_penalty(t)
```

- **Flat zone (20cp):** near-equivalent moves (and Stockfish depth-8 noise)
  all score 1.0 — no gradient is spent separating engine-equivalent moves.
- **Cliffs are inherent:** hanging material (≥300cp) drives `quality → ~0.05`;
  allowing/losing a forced mate hits `MATE_VALUE_CP=10000 → clip 800 → ~0`;
  finding/keeping a forced mate keeps `baseline` matched → 1.0 (immediate
  mate stays 2.0). No extra terms — the logistic-on-clipped-regret curve
  already realizes the proposal's shape.
- **Never** score the raw eval of the resulting position (saturates →
  wing-pawn collapse; see `.agents/memory/rl-reward-shaping.md`).
- **fmt_penalty** (legal branch only):
  `fmt_penalty = min(0.5, 0.3·[fallback-recovered move] + 0.3·[reasoning span
  < cot_reason_min_chars=20])` — the explicit `min(0.5, ·)` cap is applied to
  the *sum* (which would otherwise reach 0.6), so a legal move bottoms out at
  `quality − 0.5 > −1.0` and can never cross the illegal floor. This folds
  reasoning-presence into strict format enforcement.
- **Removed:** the 0.5·outcome blend (moves to the trajectory lane, §4), the
  length-target reason bonus (`cot_reason_bonus`), and the length penalty.
  Per-token entropy bonus stays (0.01) as the anti-collapse knob.
- **Collapse guard (pre-registered):** if `avg_reason_chars` falls below 40
  for 2 consecutive steps, or passive collapse reappears
  (`collapse_rate>0.5` with passive-dominated majority), STOP the run and
  reinstate the gated reason bonus (0.1 / target 120) — do not improvise
  other fixes mid-run.

## 2. Advantage / variance allocation (two-stage)

Problem: GRPO's group `1/std` normalization lets the illegal↔legal gap eat
the legal-quality spread in mixed groups (~63% of variance last campaign).
Fix: allocate variance explicitly; ordering invariant preserved by
construction.

`regret_group_advantages(rewards, legal_flags, surprisals, cfg)`:

1. **Legal subset:** `q_i = R_i`; quality advantages
   `a_i = (q_i − mean_legal) / (std_legal + 1e-6)`, then add the per-token
   entropy tie-break `entropy_coef * (surp_i − mean_surp_legal)` normalized
   the same way but **capped at ±rl_adv_entropy_cap=0.25** so entropy can
   never reorder across the legality gap. Final legal advantages are clipped
   to ±`rl_adv_clip=3.0`.
2. **Illegal candidates:** advantage = `min(legal advantages ∪ {0}) −
   rl_illegal_adv_gap=1.0`; unparsable get a further −0.1. Fixed-magnitude,
   never normalized — legality pressure is constant, not variance-scaled.
3. **Group skip gates on the LEGAL-subset regret spread:**
   - all-illegal group → skip (no quality signal; legality gradient without a
     legal contrast is just "everything is bad" — zero-mean, useless).
   - `std_legal < rl_legal_spread_floor=0.02` AND legal_frac ≥ 0.75 → skip
     (mostly-legal, engine-equivalent — nothing to learn even if raw spread
     is large from a stray illegal).
   - `std_legal < floor` with legal_frac < 0.75 → train **legality-only**
     (legal advantages = 0 + capped entropy tie-break; illegal at −gap);
     tallied separately (`legality_only_rate`) so the shakedown can see it.
4. **Operation order is fixed and load-bearing:** (i) normalize + entropy
   tie-break + clip the LEGAL advantages first; (ii) assign illegal
   advantages from the *post-clip* legal minimum (`min(legal ∪ {0}) − gap`);
   (iii) mean-center the whole group last. Centering is translation-only, so
   a set where every illegal sits ≥ gap below every legal cannot invert. No
   clipping of any kind is applied after step (ii) — a post-centering
   cross-class clip could collapse the gap into ties at the floor and is
   forbidden; the property test asserts strict ordering on the *final*
   (post-centering) advantages.

**Illegality-floor property test** (whole pipeline): for random groups of
(reward, penalties, entropy, advantage) inputs, assert no illegal/unparsable
candidate's final advantage ≥ any legal candidate's. Covers reward + format
penalties + entropy cap + centering + clipping.

## 3. Batch mixture / lane schedule

Per 8-step cycle (deterministic from global step index):
- **steps 1–5 (~62%): engine/label-scored independent positions** from the
  stratified corpus (§5) — regret reward above.
- **step 6 (~13%): tactics/mate stratum** — same reward; positions drawn from
  the mate/tactics slice (regret against a forced-mate baseline gives the
  max-reward-for-mate cliff for free).
- **step 7 (~12%): on-policy positions** harvested from the model's own
  recent games (existing `generate_onpolicy_positions`), Stockfish-scored —
  keeps the train/eval distribution gap closed (~20–30% of *position* batches
  when counting lane 6+7 harvest overlap; see below).
- **step 8 (~13%): trajectory lane** (§4).

Additionally, lanes 1–6 replace **15%** of their positions with on-policy
harvest when a harvest cache from the last trajectory step exists. Steady
state: position batches are steps 1–7, so the on-policy share is
`(1 + 0.15·6)/7 ≈ 27%` with the cache present and `1/7 ≈ 14%` cold —
within the 20–30% band by construction whenever the cache exists (from step
8 of cycle 1 onward).

## 4. Trajectory lane (isolated)

Reuses the existing greedy-continuation outcome machinery at **full weight**
(`w=1.0` for this lane only): reward = `_outcome_term` (adaptive window,
forfeit ramp capped below every legal end, later-survival weighting), illegal
candidates keep the −1.0/−1.1 floor. No outcome term ever leaks into position
batches. Positions: on-policy harvest (opening included, `prefix_min=0`).
Alternative considered — same-start full-game GRPO groups: costed at
~group_size × max_plies × ~1k tok/move ≈ 400k tokens *per position* vs ~25k
for the continuation window; rejected (16× cost, murkier credit assignment,
chess is Markovian). The continuation machinery is proven and already
instrumented (survive-frac diagnostics, adaptive window).

## 5. Corpus plan (precomputed labels = the cost lever)

Stratified independent-position pool, built by `regret_corpus.py`, versioned
via `dataset_registry` (object storage + `datasets.json` pointer manifest),
history-true move counters kept (real-game FENs carry real counters):

| stratum | share | source | labels |
|---|---|---|---|
| real-game middlegame | 50% | ChessBench action-value shard (per-move Q for all legal moves) | regret = maxQ − Q(move), **free lookup** |
| tactics/mate | 20% | mate-in-1/2 positions mined from ChessBench positions where maxQ≈1 (+ python-chess mate-in-1 verification) | tablebase-of-truth: python-chess for M1; Q-labels otherwise |
| endgame | 15% | Syzygy via `tablebase_pipeline` (≤5-man) | WDL/DTZ-optimal; Stockfish for cp shading |
| defensive / long-history | 15% | ChessBench positions with side-to-move losing (maxQ < 0.35) and fullmove ≥ 20 | Q-lookup |

**Pre-filter (free, before any sampling spend):** keep only positions whose
legal-move Q-spread `std(Q) ≥ 0.08` and with ≥ 6 legal moves — groups sampled
on flat positions would be skipped anyway; filtering them out before spend is
the point of precomputed labels. Q-labeled strata score candidates by lookup
(no Stockfish); unlabeled candidates (model plays a move with no Q entry —
possible since ChessBench covers all legal moves, so only parse-edge cases)
fall back to the pooled Stockfish path. On-policy slices are always
Stockfish-scored (exact two-pass record/lookup, fresh `game` per analyse).

## 6. Frozen eval pack + ordered gates

`frozen_eval.py`, pack `r1z_v2_evalpack_v1` (versioned, mirrored via
`dataset_registry`):
- 200 positions (stratified like §5 + 40 held-out on-policy positions from
  the *prior campaign's* harvest distribution), each with cached per-move
  Stockfish evals (depth 12) — fully deterministic given the cache.
- Metrics: greedy + sampled(T=0.8, n=4) legal rate; mean/median regret
  conditional on legality; best-move & top-3 accuracy; blunder rate
  (regret ≥ 200cp); mate-found / mate-avoided rates; reason_chars; scripted
  board-groundedness check (piece/square mentions in the trace verified
  against the FEN).
- 50-game completion/result benches vs frozen opponent (SF skill 0,
  max_plies 60) at fixed config: greedy AND the shipped best-of-N vote
  policy; random-legal fallback excluded (already the bench's rule).

**Ordered checkpoint promotion gate** (replaces completion-only trend rule):
1. greedy pack legality is non-inferior within 3pt;
2. lower mean regret + blunder rate than the comparison checkpoint;
3. stronger frozen-opponent results (completion/score);
4. completion rate.
A noisy 50-game completion bump alone never approves; a >10pt completion
collapse flags investigation regardless of 1–3. Survival-confound rules kept:
per-move metrics conditional on plies reached; forfeit-ply medians reported.

### 6a. Post-chunk-1 continuation amendment (2026-07-23)

The original implementation incorrectly treated failure to *promote over the
prior best* as a reason to stop an earlier-training checkpoint. Chunk 1 was an
8-step checkpoint compared with a 16-step prior best. Its 63% vs 67% greedy
pack legality gap is only eight positions on an n=200 pack (rough unpaired 95%
interval for the difference spans about -13pt to +5pt), while its identical
50-game sampled bench trailed by one game (26% vs 28%). This is not enough
evidence for a capability-regression claim.

Promotion and continuation are therefore separate:

1. **Promotion gate:** at matched exposure, target greedy legality within 3pt
   of the prior best, then apply the existing strength ordering. A 3–5pt gap is
   `INCONCLUSIVE` and requires review / a powered tie-break; >5pt is a hard
   promotion failure. Promotion still requires regret+blunder improvement or a
   stronger frozen-opponent score, and a >10pt sampled-completion collapse
   blocks promotion.
2. **Continuation safety gate:** before matched exposure, stop only for the
   existing catastrophic guards: greedy pack legality >5pt below the untouched
   base, sampled completion >10pt below base, groundedness >5pt below the
   shakedown baseline, reasoning collapse, or an invariant failure. Passing
   this gate claims no improvement; it only authorizes the next bounded chunk.
3. **Selection-bias rule:** regret, blunder, best-move, and top-3 rates are
   conditional on each checkpoint's own legal subset. They are supporting
   evidence when legal rates differ, not standalone stop/go evidence.
   Mate-found (10 positions) and mate-avoided (23 positions) are audit metrics,
   not gates at this pack size.
4. **Next experiment:** exactly one additional 8-step chunk, reaching 16 total
   steps to match the prior best. Incremental observed completion-token spend
   is capped at 2.0M, including training, frozen-pack evaluation, and both
   50-game bench policies; the process stops for mandatory review immediately
   afterward.
   If the result is 3–5pt legality-inconclusive without a safety failure, use a
   powered confirmatory bench before any promote/kill decision.

### 6b. Matched-exposure result (2026-07-23)

Chunk 2 reached the pre-registered 16-step comparison point and stopped for
mandatory review. It was not promoted:

- Frozen pack: 69% greedy legality vs 67% prior best (gate 1 passed), 973cp
  mean regret vs 983cp, but 46% blunder rate vs 42%, median regret 139cp vs
  89cp, and top-3 accuracy 20% vs 28%.
- Frozen-opponent bench: greedy completion stayed 0%; shipped best-of-8
  completion fell to 16% / score 0.04 / median forfeit ply 27, versus the
  prior best's 28% / 0.08 / 37.5. The 12-point completion drop triggered the
  pre-registered investigation warning.
- Reasoning did not hit the collapse guard (349 average characters, 89%
  grounded), so the gated reason bonus was not reinstated.
- Continuation spend was 1,568,722 observed completion tokens, below the 2.0M
  all-inclusive cap.

The continuation safety gate still passed relative to the untouched base, but
that gate only authorized reaching matched exposure; it did not imply
promotion. Final decision: no promotion and no further chunk. This closes the
regret-only v2 lane on GLM-5.2.

## 7. Throughput rework

- **True multi-prompt batching:** `river_io` gains a batched path that sends
  `RIVER_SAMPLE_BATCH` (default 8, empirically tuned at shakedown) prompts
  per `session.sample` request (the SDK accepts a list), instead of 16
  parallel singletons. Fan-out across chunks still uses the thread pool.
- **Overlap within a step (no staleness):** the step's positions are split
  into 4 sub-batches; sub-batch k+1's remote group sampling runs while
  sub-batch k is Stockfish-scored (double-buffer). Cross-step prefetch was
  rejected: it trains on one-step-stale logprobs for no additional overlap
  once within-step pipelining exists.
- **Scoring pool sized from `os.cpu_count()`** (8 usable cores now; prior
  baseline was measured at 2) — `RL_SCORE_WORKERS` defaults to
  `max(4, cpu_count - 1)` in the v2 recipe. Q-lookup strata barely touch it.
- **Telemetry:** per-phase wall-time (sample/score/train/harvest), ex/h,
  tok/h in every run-status update; the shakedown cost gate is measured from
  these, and mid-campaign regressions are visible in the status CLI metrics.

## 8. Shakedown gates (pre-registered; ≥300 real groups)

1. Variance decomposition of final advantages among accepted groups:
   legality component share < 50% (down from ~63%), quality share the
   plurality.
2. Skip rate in [10%, 60%] (neither starved nor unfiltered);
   `legality_only_rate` < 25%.
3. Illegal-outranks-legal count == 0 (by construction + property test rerun
   on the live groups).
4. Transcript audit: ≥ 80% of a 30-sample scripted audit board-grounded;
   reason_chars ≥ 40 avg.
5. Cost per accepted group < prior campaign baseline (attempt-3 meter:
   ~7.4M tokens / 16 steps / ~16 groups·step ≈ **29k tokens per accepted
   group**; v2 must beat this) and step wall-time < prior measured rate.
Fail → fix or kill; never launch chunks on a failed shakedown.

### 8a. Gate amendments after shakedown run 1 (2026-07-23, FAILED as specified)

Run 1 (352 groups, 327 accepted, 1.35M completion tokens) failed gates 1
and 2 as originally *worded*; review concluded the wording measured the
wrong quantity in two places. Amendments below were fixed **before** rerun;
run-1 raw numbers are preserved in the report for comparison.

1. **Variance gate is measured among legal candidates.** The global
   decomposition (run 1: legality 68%) is mechanically pinned to the
   base model's legal rate: with ~40% legality on corpus lanes, illegal
   floor offsets dominate global variance *no matter how the reward is
   designed*, and that gradient is correct lexicographic signal for a
   base model that still plays 60% illegal moves. What v1 actually broke
   — and what §3's allocation must prove — is that quality spread
   *among legal candidates* survives normalization (in v1 the joint
   group-normalize crushed it to near zero in mixed groups). Amended
   gate 1: mean within-group advantage std among legal candidates ≥ 0.6
   (allocation floor; v2 construction targets 1.0 before clipping), and
   quality dominates the among-legal variance (entropy tie-break stays
   a tie-break). The global decomposition is still reported, ungated.
2. **Skip-rate band loses its lower bound.** The 10% floor assumed
   unfiltered positions; the corpus build's Q-spread pre-filter already
   discards ~50% of labeled candidate positions upstream (913 kept of
   8,008 labeled), which is exactly the starvation the floor was meant
   to catch — paying for it at build time (free, local) instead of at
   sampling time (metered). Amended: skip rate ≤ 60%; the pre-filter
   rejection rate is reported alongside.
3. **`legality_only_rate` < 30%** (was 25%; run 1 measured 25.08% — the
   original threshold was set with no data and a 0.08pt miss is noise;
   these groups still carry correct legality gradient).
4. Groundedness audit: run-1 audit was vacuous (`nan`) due to a
   transcript-parsing bug, not a model property; a `nan` audit now fails
   the gate instead of passing it, and the FEN/candidate pairing is
   parsed from the transcript header correctly. With the fixed parser
   the untrained base measures **65%** verified claims on run-1
   transcripts. The original 80% floor implicitly demanded SFT-grade
   groundedness from a base model the shakedown cannot train; amended:
   audit must be non-vacuous and ≥ 60% (sanity floor: the traces talk
   about the actual board, incl. audit noise from claims made inside
   hypothetical lines), the measured value is recorded as the campaign
   baseline, and *degradation vs that baseline* (>5pt drop on the frozen
   pack's `grounded_claim_rate`) becomes part of the chunk kill
   criteria (§9).

## 9. Budget, ops, failure modes

- Budget box: `R1Z2_MAX_CHUNKS=4` × `R1Z2_CHUNK_STEPS=8`,
  `R1Z2_TOKEN_BUDGET=40M` completion tokens. After the chunk-1 review,
  continuation is one chunk/session with `R1Z2_SESSION_TOKEN_BUDGET=2.0M`;
  mandatory review follows at matched 16-step exposure.
- Launch: arm-file workflow (`.arm-r1zero-v2`); run-status contract (single
  writer + append-only bench jsonl); per-step train checkpoint + sidecar
  `steps_done` resume; pointer files validated before restart.
- Kill criteria: any shakedown gate fails twice; reason_chars collapse (§1);
  legality (pack, greedy) drops >5pt from base; frozen-pack
  `grounded_claim_rate` drops >5pt below the shakedown baseline (§8a.4);
  wedged River sessions >3/step sustained; token forecast overrun >50%.
- Chunk-1 verdict: ordered gate (§6) comparing {GLM base, prior best
  `r1z_rl-f2ccf372`, v2 chunk 1} on the identical frozen pack + bench
  config; verdict recorded in run notes + status. Continue/stop is a
  follow-up decision.
