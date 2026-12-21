# River 35B base: long thinking + CoT prompts — benchmark (2026-07-18)

## Question

The 8B verdict was stark: native `<think>` reasoning on the *untrained*
Qwen3-8B base scored **0% legal** on mid-game positions even at a 2048-token
budget (`NATIVE_THINKING_EXPERIMENT.md`). Does raw capacity change that? We
measured River's ~35B reasoning MoE (`Qwen/Qwen3.6-35B-A3B-FP8`, untrained on
our chess data) under three prompting arms. Measurement only — no training,
no serving change.

Harness: `chess_trainer/river_native_eval.py` (chunkable, one arm per run,
per-arm resume, run-status run `river35-native-eval`, disarmed launcher
workflow "River 35B Eval"). Same seeded mid-game position procedure as the 8B
experiment (`rl_env.sample_positions`, seed 123, 8 positions; note the local
SFT dataset is absent post-merge, so positions come from the deterministic
seeded random-game fallback rather than dataset FENs). 4 greedy completion
games vs Stockfish skill 0, `max_plies` capped at 60. Results JSON:
`artifacts/river35_native_eval_results.json` (gitignored; a git-tracked copy
lives next to this report as `river35_native_eval_results.json`).

Thinking controls, verified against the live SDK: River's `Session.sample`
exposes **only `max_tokens`** — there is no separate max-thinking-token
control, so the thinking budget *is* the completion budget (recorded per arm).

## Results (35B base, greedy)

| metric | terse prompt | native long thinking | custom CoT prompt |
|---|---:|---:|---:|
| token budget | 300 | **4096** | 1024 |
| move legal rate | **75%** | 62% | 50%¹ |
| avg cp loss (legal only) | 163 | 308 | 806 |
| completion rate | 0% | 0% | 0% |
| avg game plies | 6 | 6.5 | 2 |
| forfeit plies | 3,5,6,10 | 3,6,6,11 | 0,0,1,7 |
| median completion tokens | 10 | **4096** (pinned) | 657 |
| avg sec / move | 2.0 | 14.5 | 3.9 |

¹ With `RIVER_KEEP_UNCLOSED_THINK=1`. The model often opens a spontaneous
`<think>` block and commits its move *inside* it; the `</move>` stop fires
before the block closes, and the default strip discarded the whole trace
(that strict variant measured 25% legal — kept as `cot_strict` in the JSON).

8B reference (recorded, not re-run):

| metric | 8B native thinking (untrained base) | 8B terse (trained) |
|---|---:|---:|
| move legal rate | **0%** (even at 2048 tokens) | 88% |
| median forfeit ply | 2 | 20 |
| tokens / move | 1024 (pinned) | 5 |

## The key reads

1. **Yes — 35B clears the legality floor 8B could not.** Native long thinking
   goes from 0% → **62%** legal; the traces genuinely track the board most of
   the time (sample: a closed trace ending "…Therefore, Bb7 is the single best
   move.\n\nc8b7" — correct and legal). Capacity buys board grounding that 8B
   simply did not have.
2. **But the thinking is not worth its cost even at 35B.** The *terse* prompt
   on the same untrained base is **more** legal (75% vs 62%), 2× stronger by
   cp-loss, and ~400× cheaper (10 vs 4096 tokens/move, 2s vs 14.5s). Most
   native traces still pin the 4096 budget without closing `</think>` —
   long thinking remains unbounded on hard mid-game positions.
3. **The completion wall is untouched.** Every arm finished 0/4 games,
   forfeiting by ply ≤ 11. Per-move legality of 62–75% compounds to ~0
   full-game survival — exactly the established pattern; prompting cannot
   buy the completion axis.
4. **Cost/latency:** at ~14.5 s/move and 4096 tokens, a single 60-ply native
   game costs ~15 min of sampling. The whole 3-arm campaign ran ~15 min of
   wall clock; the native arm dominates it.

## Addendum: the base beats its own trained checkpoint

Apples-to-apples on the identical 20-position eval and sampling params
(`experiments/river_ckpt_eval.py`, `base` arm added 2026-07-18): the untrained
35B base scores **70% greedy legal**, while `speed100k_river_sft_final_infer` —
a 100k-row rank-32 terse-SFT LoRA **on the same base** — scores **5% greedy /
55% best-of-8**. The SFT actively destroyed greedy legality rather than adding
to it (format/LR damage at rank 32, not a capacity issue). Lesson: on River,
never assume a trained checkpoint beats its base — run the base arm first.
This further supports the no-go: the existing River SFT recipe subtracts value
at 35B, and any future lane must beat a 70–75% legality baseline it gets for
free.

## Ablation: why did SFT make the base worse? (2026-07-18)

The addendum's finding — untrained base 70% greedy legal vs its own
speed100k SFT checkpoint at 5% — demanded an explanation. Two candidate
hypotheses: **LR damage** (2e-4 on a rank-32 adapter is too hot) or
**format damage** (10-token terse targets suppress the `<think>` circuits
the base uses to pick legal moves).

Three small rank-32 arms were trained on the same base and evaluated
greedy on the same 20-position benchmark
(`experiments/river_sft_ablation.py`, results in
`artifacts/river_sft_ablation.json`, git copy alongside this doc):

| arm | LR | targets | rows / steps | greedy legal |
|---|---|---|---|---|
| (untrained base) | — | — | — | **70%** |
| (speed100k ckpt) | 2e-4 | terse | 100k / 1563 | **5%** |
| terse_hot | 2e-4 | terse | 20k / 313 | **70%** |
| terse_low | 2e-5 | terse | 20k / 313 | **75%** |
| cot_hot | 2e-4 | grounded CoT | 6.8k / 106 | **75%** (CoT prompt) |

**Both hypotheses are rejected at this scale.** The exact original recipe
(terse targets, LR 2e-4, rank 32, batch 64) run for one-fifth the steps
leaves greedy legality untouched; so do the low-LR and CoT-format
variants. The 65-point collapse is therefore a **dose effect of prolonged
training**: 313 steps of 2e-4 is harmless, ~1563 steps is catastrophic.
The adapter doesn't fail to learn chess — training loss is flat-noisy
either way — it slowly overwrites the base's own move-selection behavior
with confident imitation noise the longer it grinds on data whose signal
it has already exhausted.

Practical consequences:

- **River SFT runs on the 35B base should be short.** Cap around a few
  hundred steps at 2e-4 (or checkpoint every ~50 steps and bench-select,
  never blindly take the final checkpoint of a long run).
- The failure mode will not show in training loss; only a mid-run
  legality bench catches it. The speed100k run had no in-run bench —
  that's how a destroyed checkpoint got registered.
- This also softens the addendum's "SFT actively hurt" read: SFT at the
  right dose is neutral-to-harmless; *overtrained* SFT is what hurt.

## Suspect-legality flagging

The plausibility floor exists to catch silent generation failures on
*trained* checkpoints. These arms are untrained-base by design, so their bench
rows pre-set `suspect=false` with an explanatory note — near-0% arms report as
expected results, not flagged anomalies (`test_river_native_eval.py` covers
this).

## Verdict: qualified NO-GO on a 35B CoT SFT lane

The measured gate — "does 35B + long thinking clear the legality floor?" — is
**cleared**, so a 35B CoT SFT lane is no longer *foreclosed* the way it was at
8B. But the same measurement argues against funding it now:

- Prompting alone already gives 50–75% per-move legality; what an SFT lane
  must buy is **full-game completion**, and that axis has only ever moved with
  data scale — on River that runs into the standing economics of
  `RIVER_SCALE_DECISION.md`: LoRA rank capped at 32 (below the rank that
  moved greedy anywhere), ~16k ex/h (slowest provider), and no serving path
  for River checkpoints in the app.
- The cheapest strong signal here is the **terse** arm: capacity alone gives
  75% legal / cp-loss 163 with 10 tokens per move. If a 35B lane is ever
  funded, grounded *terse-or-short-CoT* SFT (bounded traces) is the shape the
  data supports — not long native thinking, which is dominated on every axis.

Revisit if River raises the rank cap to ≥64, becomes a serving target, or a
future base model closes `</think>` reliably within a bounded budget.

## Scale-up: 50k grounded-CoT SFT with a dose-effect guard (2026-07-19)

Follow-up directed after the ablation: scale the grounded-CoT SFT to 50k rows
(`experiments/river_cot_scale.py`, run id `river-cot-scale`), with an in-run
bench every 100 steps (20 mid-game positions, greedy, CoT prompt) so the
ablation's dose effect is caught *while it happens* instead of after 1,500
steps. Rank 32, LR 2e-4, batch 64, ~782 steps planned for one epoch.

Bench curve (greedy legal rate; untrained base reference = 0.70):

| step | greedy legal |
|------|--------------|
| 100  | 0.75 |
| 200  | **0.80** |
| 300  | 0.75 |
| 400  | 0.70 |

Stopped at step 400 per the standard degrading-trend rule (two consecutive
declines from the peak) — the run's own harder stop (two benches ≥0.15 below
best) had not yet fired, but the curve is the ablation's dose effect replaying
in slow motion: legality peaks early (~step 200, ~16% of an epoch, ~12.8k rows
seen) and decays monotonically with continued training while loss keeps
improving. The step-200 checkpoint is registered as `sft-8301e58c`; full curve
in `river_cot_scale.json`.

**Read:** more CoT data does not move the 35B legality ceiling — 12.8k rows
already buys everything the format can give (0.80 vs 0.75 at 6.8k in the
ablation, inside 20-position noise), and the marginal 37k rows only fund decay.
This matches the 8B lesson that greedy legality is bought by *data diversity
and scale in the corpus*, not by longer exposure to the same distribution. The
qualified NO-GO verdict above stands unchanged; the registered step-200
checkpoint is the best 35B artifact to date if a serving path ever appears.
