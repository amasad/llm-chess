# FRESHCONT — Pre-registration: does continued training still pay? (2M all-fresh continuation)

**Status: pre-registered before launch. Decision bands, comparisons, instrument and
freshness plan below are frozen; the campaign module refuses to launch unless this
document exists, and stamps its sha256 into the campaign doc.**

Date: 2026-08-09 · Task #556 · Campaign module: `chess_trainer/freshcont_run.py`
Campaign doc: `chess-trainer/artifacts/freshcont_campaign.json`

## 1. Question and stakes

The data-scale lane was closed by the 5× run (task #475: both arms rated ~60–75 Elo
*below* the champion) whose ~8% CoT slice was ~98% re-seen. Task #541 has since
proven that repeating a spent CoT slice is actively harmful, and made fresh CoT
renewable (agreement-filtered on-policy generation, adopted as the default fill).
The closure caveat names **a fresh-CoT scale step as the one untested escape
hatch**. Small continuations cannot answer it: every ~160k child of the champion
lands below the parent (the LR-restart transient), while the only ≥1M-row step on
this lineage gained +148 Elo.

This run is an **information purchase**, not an expected strength gain:

- **PASS** → continuation training stays in the toolbox; the corrected full 5×/10M
  rerun becomes a *proposable* question (not run here).
- **FAIL** → the scale caveat is resolved **closed for good**, and refresh-style
  continuation training (including engine-refresh rebuilds) is recorded dead —
  preventing future spend on either.

Both outcomes pay. Promotion, serving changes, RL, and composition experiments are
all out of scope.

## 2. Design

### 2.1 Corpus — 2,000,000 rows, every slice fresh (2026-08-07 directive)

**Size choice (1–2M allowed; 2M chosen):** the champion itself was created by a
2M-row continuation that gained +148 Elo. A FAIL at 2M exactly mirrors the
lineage's own winning step and is unimpeachable; a 1M null would be contestable
("maybe it needed 2M"). Ledger headroom (~7.05M fresh rows) covers 2M.

| Slice | Rows | Freshness argument |
|---|---|---|
| Terse (general cache, `public_eval_d20`) | 2,000,000 pulled; 1,840,000 survive the blend swap | Offset resolved at build time as `max(scanner high-water, declared consumption)` — expected **60,760,000** (ledger `next_offset` at prereg time); machine-checked live by the disjointness scanner with `raise_on_overlap`; declared at build; recorded at train. |
| Structured CoT (agreement-filtered) | 160,000 unique-FEN rows (8.0%) | Union of (a) the sealed 12,800-row slice `agreecot_commscale5_cp15_s41000` — **fresh to this lineage**: only ever trained by the discarded A/B arm `agr_sft-ec8c6a57`, never by any production ancestor; explicitly permitted as seed by the task — and (b) **≥147,200 newly generated rows** (seed base 52000, FEN-deduped against the seed slice and across chunks), never trained by anything. |

Blend: **one** `cot_blend.blend_cot_slice` call on the 2M corpus with
`budget_rows=160000`, `max_repeats=1`, interleaved placement
(`cot_guard.CONTINUATION_DEFAULTS`: fraction 0.08, ordering interleaved). Hard
asserts, launch-to-verdict: `unique_cot_rows == 160000`, `shortfall_rows == 0`,
zero raw overflow, zero pad rows, zero repeats. Campaign-wide unique-supply
accounting is trivially exact by construction: one blend, emission 160,000 over
unique supply 160,000 → repeats 1.0.

The blended 2M corpus is split into **4 contiguous shard files of 500,000 rows**
(post-shuffle, so composition is uniform); each shard's structured-CoT share is
asserted within [6.5%, 9.5%].

### 2.2 Generation (before training; not a training run)

Generator = the #541 machinery unchanged (pilot already recorded GO for this
generator + parent; no re-pilot). Knobs pinned: cp gate 15, 4 samples × 2
attempts, T=0.8, 160-token trace cap, top-k 5, 250 positions/chunk, recorded-game
fraction 0.25 (pool: 748 recorded production games → pool cap 12,000, 8
positions/game), 6 worker processes, filter = trace conclusion equals the
parent's shipped always-score argmax.

Degradation guards (abort = loud SystemExit, investigate before re-arming):
- `MAX_CHUNKS = 1600` exhausted before 160,000 unique rows.
- Trailing-window guard: marginal unique yield below **40 rows/chunk averaged
  over the last 200 chunks** (expected ~125–146; #541 observed keep|gate 0.929,
  yield 0.586 rows/position).

The sealed slice is mirrored via the standard pointer flow under key
**`agreecot2m_commscale5_cp15_s52000`** (meta records seed-slice inclusion +
generation stats + policy stamp).

### 2.3 Training

- From the champion's **STATE** checkpoint: pointer `commscale5_sft`
  (`tinker://sample-run/weights/chess-sft-final`), never a sampler.
- 4 chained shards (SFT_RESUME chain seeded from the parent state), each ending
  in a durable state + registered sampler checkpoint (`CKPT_PREFIX=freshcont_`),
  exactly the scale5x/scale30m shard pattern.
- Hyperparameters = the lineage's: LoRA rank 128, batch 128, LR 2e-4, 1 epoch,
  `SFT_MODES=terse,cot`. Trajectory benches every 500 steps; durable checkpoints
  every 250 steps + wall-clock trigger; arm-file-guarded, restart-proof workflow;
  spawn-not-fork after any gRPC client exists.
- Step-0 sanity: load the parent state, export a throwaway sampler, quick greedy
  bench must land near the champion reference (~70% completion, median forfeit
  ply ~100) before shard 1 spends anything.

### 2.4 Candidates and the best-mid rule

Mid-trajectory candidates = shard 1–3 boundary checkpoints (registered samplers).
Each mid gets a 50-game argmax screen (`wide_bench_argmax`). **best-mid = highest
argmax match among the three mids; ties → later shard.** Final (shard 4) and
best-mid then each carry the full 50+50 wide bench (sampled `wide_bench` +
argmax) and a CoT-interface bench.

## 3. Instrument (pinned)

- Policy label (today's shipped policy, stamped):
  **"shipped argmax-legal on every move (always-score) + opening variance +
  finishing guards (mate, draw/soft1/race)"** — no `ENGINE_*` overrides;
  `CHESS_PROVIDER=tinker`.
- Elo ladder: levels **sfmix-20, sfmix-10, 1320, 1500, 1700, 1900, 2100, 2300**
  × **50 games** (the default instrument the champion was rated under). Three
  lanes: child final (annotated), best-mid (annotated), **parent control**
  (`ELO_SAMPLER`, no checkpoint id — the champion's registry rating is never
  touched; control result lands in
  `chess-trainer/docs/research/freshcont_parent_control.json` + campaign doc).
- Wide benches: 50 games/leg. Noise bands (shared conventions):
  cross-arm `ab_stats.cross_arm_threshold(50) = 0.20` match;
  h2h `ab_stats.h2h_threshold(50) ≈ 0.141`.
- CoT-interface reference: parent annotation (grounded-claim rate 0.825, greedy
  legal rate 0.96); guard = shared `cot_guard` with `CONTINUATION_DEFAULTS`.

## 4. Decision rule (frozen)

Let `R_par` = parent-control ladder rating (this campaign), `R_child` =
max(final, best-mid) ladder rating. Ladder is the verdict instrument; benches
screen and corroborate.

- **PASS ("continuation still pays")** iff `R_child − R_par ≥ +50` **and** the
  shared `verdict_fallback.corroborate` upholds the win, with the 50-game wide
  argmax bench as the independent instrument (wired through the guard's
  `ratings`/`independent_check` path — a two-arm `axis_points` list would be a
  silent no-op, `ordering_along_axis` needs ≥3 points). Margin-free by the
  shared guard's own convention: uphold iff the winning child's argmax
  `match_score` is **not strictly below** the parent's (exact tie upholds).
  The 0.20 cross-arm band is still computed and quoted in the verdict table
  for context, but the contradiction test itself carries no margin — when the
  two instruments disagree on which arm is best, the spread is noise.
- **FAIL ("doesn't pay")** otherwise — including a within-band MATCH and any
  regression. Consequence: scale caveat resolved CLOSED; refresh-style
  continuation training recorded dead; `SCALE5X_VERDICT.md` caveat + closure
  notes updated to final.
- Two-look caveat (final + best-mid vs one band) is accepted and inherited from
  the scale5x convention; noted here for honesty.
- **CoT-interface guard** (final and best-mid vs parent annotation): never flips
  the Elo verdict; a PASS with a failed guard is recorded as *strength-pass,
  recipe-incomplete* — promotion-blocked (promotion is out of scope regardless)
  but still reopens the scale question.
- **Comparison B — fill-at-scale (informational):** instrument drift (two
  policy-label generations since #475) makes deltas, not absolute ratings, the
  comparable quantity; the #475 arms are **not** re-rated.
  `Δ_fresh = R_child − R_par` vs `Δ_stale = 1460 − 1523 = −63` (best #475 arm vs
  champion, both rated under the era's instrument in-campaign). Fresh fill
  *beats* stale fill if `Δ_fresh ≥ Δ_stale + 50` (i.e. ≥ −13); *matches* within
  ±50; *worse* below.

## 5. Reference points (context, not decision inputs)

| Point | Rating / result |
|---|---|
| Champion / parent `commscale5_sft-3e25da17` (2M continuation, +148 step) | 1523 (95% CI 1470–1576) |
| #475 final `scale5x_sft-d523725c` (10M, stale CoT fill) | 1448 (1395–1500) |
| #475 best-mid `sft-7ccf5882` (stale CoT fill) | 1460 (1408–1512) |
| fresh2m (2M continuation, raw-only fill) | bench MATCH vs parent; CoT interface destroyed — this run is the structured-fill correction |
| #541 160k arms (transient regime) | agr 1436 (1370–1500) vs comm-ctl 1386 (1317–1452); both below parent |

## 6. Budget (informational)

Generation ~30–45 h (dominant; 6 procs, ~147k new unique rows), training
~30–40 h (4 × 500k shards), benches 4×argmax + 2×sampled + 2×interface, ladders
3 lanes × ~40–60 min. ≈ 4–5 days wall clock, restart-proof at every phase.

## 7. Launch gate

`freshcont_run.py` refuses to start unless this file exists; it stamps
`prereg_sha256` into `freshcont_campaign.json` at launch. Any post-launch edit
to bands/comparisons would be visible as a hash mismatch.
