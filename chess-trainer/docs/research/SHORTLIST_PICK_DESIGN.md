# Shortlist-pick campaign — engine shortlists, model reasons and picks (design doc)

Status: architect-reviewed 2026-07-24 (must-fix items folded in below) before
any training spend (task #187 gate).

Prior art this must not repeat: the CLOSED full-enumeration pick lane
(`pick-harness-lane.md`, `PICK_RL_RESULT.md`) — reward saturated (~0.85 mean
from step 0, no GRPO gradient), ~2-3% confident pseudo-legal-into-check
off-list picks, `compute_logprobs` argmax rescue played 0%. And the CLOSED
regret-only pure-RL lane (task #172): legality + strength cannot be optimized
together on GLM-5.2.

**Retired constraint:** "no external search at inference" no longer applies to
this lane. The harness is part of the shipped policy: Stockfish proposes a
top-K shortlist, the model reasons and picks, the harness *only ever plays a
shortlist member*. Constraints that remain: no SFT/distillation on picks, no
candidate evals/rankings revealed in the prompt, non-harness engine paths and
the shipped default checkpoint untouched.

Base: `nvidia/GLM-5.2-NVFP4` on River, LoRA rank 32, CoT rollouts
(`COT_MAX_TOKENS=1024`), isolated `CKPT_PREFIX=slp_`, run id `slp_rl`.

## 1. Pick prompt + output format

New prompt (module seam `chess_core.render_shortlist_prompt(board, candidates)`),
*structurally different from the closed pick lane's*: only K candidates, all
near-reasonable, plus the move history the CoT prompt already carries.

```
You are a strong chess player. An engine has shortlisted candidate moves for
the position below. Think step by step about the position, compare the
candidates, then answer with the single best candidate in UCI notation
wrapped in <move></move> tags, for example: <move>e2e4</move>. Only a listed
candidate is a valid answer.
Moves so far: <history or "(game start)">
FEN: <fen>
Side to move: white|black
Candidates: <k candidates, ascending-UCI order>
```

- **No eval hints:** candidates are printed in ascending UCI order (order
  carries no ranking information), never with scores or engine ordering.
- Output format = the r1zero_v2 strict-CoT contract: reasoning span, then the
  last `<move>uci</move>` tag; `COT_STOP_SEQUENCES`; empty/short reasoning is
  a format penalty exactly as in v2.
- **Parse** (`chess_core.parse_shortlist_move(text, candidates)`): exact UCI
  match against the shortlist. Off-list (even if legal on the board) ⇒
  `legal=False` — a wrong answer at the reward floor. No SAN fallback, no
  prose scanning. The pseudo-legal-into-check failure mode cannot ship a
  move: the harness substitutes and tallies (§3).

## 2. Shortlist construction

- **K = 4**, one Stockfish `multipv=4` search, **depth 12** (the frozen-pack
  depth; deeper than the corpus' old depth-10 labels because K candidate cps
  are the *entire* reward signal here). Same depth everywhere: corpus build,
  frozen pack, and inference-time harness (fresh `game` sentinel per analyse,
  Threads=1 — the reproducibility rule).
- If a position has < K legal moves, the shortlist is all legal moves (K'≥2
  required; K'<2 positions are excluded from corpus/pack and, in play, the
  single legal move is played without a model call).

## 3. Harness (the shipped policy shape)

`shortlist_harness.play_shortlist_games`: engine → shortlist → model pick →
**play the picked shortlist member**. On off-list/malformed pick: play a
*seeded random shortlist member* and tally `off_list`. (Not top-1: a top-1
fallback would silently launder engine strength into the model's score.)
Property invariant (unit-tested): **only shortlist members ever reach the
board** — off-list-played rate is 0 by construction; `off_list_rate` counts
picks, not played moves. Completion is 100% by construction; benches measure
strength only.

## 4. Reward = regret among candidates (labels free at train time)

For a completion `t` given shortlist `C = {uci: cp}` (mover-view cp at build
depth):

```
unparsable (no move-like token):  R = -1.1   (two-tier band, as v2)
parsable but off-list:            R = -1.0
on-list:
    regret  = clip(max_cp(C) - cp(pick), 0, 800)      # rl_regret_clip_cp
    eff     = max(0, regret - 20)                     # rl_regret_flat_cp
    R       = 2 * winprob(-eff) - fmt_penalty(t)      # r1z2 curve + strict format
```

- **Terminal-override resolution (pre-registered, review must-fix #1):** the
  reward is a pure cached-cp lookup — the pick is **never pushed on the
  board** at reward time, so `compute_reward`'s terminal branches
  (checkmate→2.0, draw→0.5) are *disabled for this lane*. A mating candidate
  carries a mate-sized cp label from the multipv search, so it wins through
  the regret curve anyway; a stalemating candidate is scored by its cp label
  like any other. Reward semantics therefore match the pack metrics exactly.
  The scorer (`shortlist_reward`) reimplements only the curve arithmetic
  (clip 800 / flat 20 / logistic / strict-format penalty / two-tier off-list
  band) and a property test pins it equal to `compute_reward`'s legal branch
  on non-terminal moves — the single-source-of-truth guarantee is by test,
  not by call.
- **Zero Stockfish calls at reward time** for corpus positions. No on-policy
  lane in chunk 1 (the harness guarantees the train distribution == play
  distribution up to opponent variety; revisit only after a chunk-1 pass).
- Advantages: `rl_train.regret_group_advantages` unchanged, with
  `legal := on-list`. Group size G=8, batch 16 positions/step.

## 5. Corpus (spread pre-filter is the saturation defense)

`shortlist_corpus.build` reuses the `regret_corpus` machinery (ChessBench FEN
stream as a real-game position source, realistic counters preserved, QLabeler
multipv self-labeling — but `multipv=K` at depth 12, so labeling is ~K/30th of
the full-enumeration cost per position).

Row: `{"fen", "stratum", "cands": {uci: cp}, "depth"}`. Version
`slp_corpus_v1`, mirrored to object storage via `dataset_registry`
(datasets.json pointer), like every other slice.

**Pre-filter (pre-registered):** keep a position iff, within its top-K
shortlist,

- `max regret among candidates ≥ 60cp` (a wrong pick must cost something
  real: > flat zone + depth noise), and
- `count(candidates with regret ≤ 20cp) < K` (not all engine-equivalent),

i.e. the group has reward spread *by construction* — the exact failure that
killed the old lane is filtered out before any sampling spend. Report the
build-time rejection rate; runtime skip-rate gates are upper-bound-only
(r1z2 lesson: floors double-count pre-filtering).

Strata (same classifier as regret_corpus, on the full-position multipv? No —
on the K-candidate map): `midgame 60% / endgame 20% / tactics 20%`
(tactics = best candidate is mate-in-≤2 or ≥ +800cp swing). The defensive
stratum is dropped: it exists for the completion wall, which the harness
removes. Target 1,500 rows (≥ 3 epochs of 32 steps × 16 positions never
repeats a row within a chunk).

## 6. Frozen pick pack + baselines + ordered gate

**Pack** `slp_evalpack_v1`: 200 held-out corpus-build rows (disjoint from
training rows by construction — built first, split deterministically),
cached candidate cps. Deterministic metrics given the cache:

- `top1_pick_rate`, `mean_regret_cp` (among candidates), `blunder_pick_rate`
  (regret ≥ 200cp), `off_list_rate`, `avg_reason_chars`,
  `grounded_claim_rate` (scripted audit, eval-only).

**Free baselines (measured before any spend):**

- *random-pick-from-K*: expected regret = mean over candidates — computed
  from labels alone, zero tokens. The floor.
- *always-top-1*: regret 0 on the pack by construction; in games = pure
  depth-12/K=4 engine. The ceiling.
- *untrained GLM-5.2*: one pack eval + one 50-game harness bench.

**Pre-registered no-go (before chunk 1):** if base GLM already picks
near-top-1 — `mean_regret_cp ≤ 30cp` (≈ flat zone + noise) or
`top1_pick_rate ≥ 70%` — RL has nothing to buy: record and stop.

**Ordered gate (chunk verdict, trained vs base):**

1. `off_list_rate` must not exceed base + 2pt (format health);
2. pack pick-regret improves: `mean_regret_cp` lower AND `blunder_pick_rate`
   not worse;
3. harness game results improve: 50-game bench vs SF skill 0 (greedy pick +
   the shipped sampled policy), `match_score` and avg cp-loss/move, with the
   random-pick floor and top-1 ceiling on the same table.

Gate 2 without gate 3 = "picks better, doesn't cash out" → inconclusive, stop
and review. Groundedness: kill if > 5pt below the base audit (~65%), as v2.

## 7. Campaign mechanics (r1zero_v2 skeleton, simplified)

- `shortlist_campaign.py`: arm-file-guarded workflow launcher
  (`.arm-shortlist-pick`), `RunStatus` contract (`slp_rl.json` +
  `slp_rl.bench.jsonl`), single-writer, crash-safe state
  (`slp_rl.state.json`), evaluation-only resume (`pending_chunk`), mandatory
  review latch after each chunk (`SLP_REVIEW_APPROVED=1` to continue).
- **Shakedown first** (`SLP_SHAKEDOWN=1`, no optimizer steps, ≥300 groups on
  the untrained base). Pre-registered gates:
  - on-list allocation floor: mean within-group on-list advantage std ≥ 0.6;
  - quality variance dominates entropy among on-list picks;
  - runtime skip rate ≤ 40% (upper bound; the pre-filter already paid the
    floor — **saturation kill**: if flat_legal-style skips exceed this
    because the base model already picks near-best, the lane dies here, no
    reward improvisation);
  - off-list `illegal_outranks_zero` (ordering invariant holds);
  - reasoning alive (`avg_reason_chars ≥ 40`), groundedness ≥ 60%;
  - cost/accepted group < 8k completion tokens (no legality tax, no
    Stockfish at score time; v2 measured 4.1k — box at 2× that).
- **One chunk**: 16 steps × 16 positions × G=8 (≈ 2,048 completions).
  Token box: `SLP_SESSION_TOKEN_BUDGET=3,000,000` completion tokens covers
  shakedown + baselines + chunk + evals with margin (v2 accounting seam,
  reserve-before-request, persisted spend). LR 2e-5, entropy coef 0.01,
  explore T=1.0.
- In-run collapse guard: reason-chars < 40 for 2 consecutive steps → stop
  (reinstate gated reason bonus per v2 plan, not mid-run improvisation).
- **Pre-registered ops kills (review must-fix #2):**
  - *budget forecast:* refuse chunk launch if shakedown-measured
    cost/accepted-group × planned accepted groups (16×16, skip-adjusted)
    exceeds 60% of the remaining session token box;
  - *provider wedge:* ≥3 River session resets within a single step, or 2
    consecutive steps ending in a wedge, → fail the run (resume later via
    state file), never spin on a poisoned channel;
  - *token box:* `CompletionTokenBudgetExceeded` is a hard stop with the
    review latch set, as in v2.
- **Bench-noise inconclusive rule (pre-registered):** 50-game match score has
  ~±0.07 (1σ) binomial noise; gate 3 counts as *improved* only if
  Δmatch_score ≥ +0.10 vs base (greedy or shipped-sampled, same policy
  compared), and as *regressed* only if ≤ −0.10; anything between is
  inconclusive → stop and review, never auto-continue on noise.

### Reviewed continuation amendment — 2026-07-24

After the original box stopped before optimizer step 1, the user explicitly
directed the campaign to continue into training. This changes only operations,
not the experiment: reward, corpus, model, one-chunk cap, frozen pack, and the
ordered verdict gates above remain unchanged. An architect re-reviewed the
implemented continuation state machine before this additional spend.

- Explicit arm mode `continue` is the review approval. It opens a fresh
  completion-token session at the persisted meter; implicit workflow restarts
  remain disarmed.
- Additional continuation spend is capped at **6,000,000 completion tokens
  total**, split into sessions of at most **3,000,000**. Exhausting either box
  pauses cleanly with a review latch; it never silently expands a box.
- To honor "training now", the already-cached frozen-pack base result and free
  baselines satisfy the pre-training no-go. The unfinished 50-game base harness
  bench is deferred until the one optimizer chunk has saved its checkpoint.
  It remains mandatory before the ordered game gate.
- Phase state is crash-safe: optimizer steps/checkpoint are persisted before
  evaluation; base and trained game benches use deterministic four-game
  shards. A later bounded-session pause resumes evaluation and cannot repeat
  completed optimizer steps.
- The gate is evaluated in its registered order. If frozen-pack format or pick
  quality fails, the campaign stops before either remaining 50-game model
  bench: game results are only queried after better picks and cannot rescue
  worse frozen-pack regret.

## 8. Out of scope

SFT/distillation on picks; revealing evals in the prompt; multi-chunk
scaling (follow-up decision); webapp integration of the harness as a
user-facing engine (bench-stack policy only for this task — arena.py honest
bookkeeping requires a separate design); changes to non-harness paths or the
shipped default checkpoint.
