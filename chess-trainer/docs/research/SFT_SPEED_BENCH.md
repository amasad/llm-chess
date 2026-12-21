# SFT Speed Bench

Research home: `chess-trainer/docs/research/` (git-tracked). Two prior
versions of this report, written under `chess-trainer/artifacts/`, were lost
to task merges — gitignored paths don't survive them. Machine-readable raw
results still land in `artifacts/` (they are data, not the record).

## Fireworks batch-size probe (2026-07-18) — the 10M run fits in days

Question (task 102: "bigger batch → days not weeks?"): the provider bench
measured Fireworks at ~57k examples/hour with `batchSizeSamples=64`,
extrapolating a 10M-row run to ~175 h (~7.3 days). Does a larger batch
materially shorten it?

Two probes on the identical job (100k-row rebuilt slice
`speed100k_sft_dataset.jsonl`, 10.85M supervised tokens, rank 32, 1 epoch,
lr 2e-4 — only the batch size changed), run sequentially via
`chess_trainer.experiments.fw_batch_probe` (arm-file guarded workflow).
Wall time is end-to-end (convert + upload + queue + train), the same clock as
the original bench; server-side time from the job's own
createTime→completedTime is shown for comparison. Raw results:
`artifacts/fw_batch_probe_results.json`, logs `fw_batch_probe_b{256,1024}.log`.

| batch | wall | examples/hour | tokens/hour | server-side ex/h |
|---|---|---|---|---|
| 64 (baseline, 2026-07-17 bench) | ~105 min | ~57,000 | ~6.2M | — |
| **256** | **34.6 min** | **173,565** | **18.8M** | 176,453 |
| 1024 | 55.4 min | 108,370 | 11.8M | 109,076 |

Findings:

- **Batch 256 is ~3× the baseline.** Throughput is server-side real, not a
  queue artifact (wall and job-timestamp clocks agree within ~2%).
- **Bigger is not monotonic: 1024 is ~40% slower than 256.** Still ~2× the
  batch-64 baseline, but past the hardware's sweet spot the extra batch only
  adds gradient-accumulation serialization. Don't chase batch size further;
  256 is the operating point (a 512 probe could squeeze a little more but the
  ordering 256 > 1024 caps the upside).
- Overhead (convert/upload/launch) was ~30 s of the 100k probe — negligible at
  10M scale relative to train time.

**Revised 10M wall-time estimate (Fireworks, batch 256):** 10M / 173.6k ex/h ≈
**58 h (~2.4 days)** end-to-end, vs ~175 h at batch 64. Answer: **yes — days,
not weeks.** Even with a reboot/resume or two, sub-3-days is realistic.

**Quality knobs (lr) note:** these probes measured *throughput only* — no
bench games were played and Fireworks does not surface a loss curve to us.
Batch 64→256 cuts optimizer steps per epoch 4×; at fixed lr 2e-4 that risks
mild underfitting. Standard remedy is sqrt-scaling the lr (2e-4 → ~4e-4).
Recommendation for the 10M run: start at lr 4e-4 with batch 256, and treat the
first Bench Watcher points as the check — if early legality tracks the 2M-run
curve, keep it; if it stalls, fall back to 2e-4 (steps are cheap at 3×
throughput).

Probe checkpoints were registered undeployed under `fwb256_`/`fwb1024_`
prefixes (registry pointers only; no serving deployment was created).

## Tinker batch-256 probe (2026-07-18) — faster today, but volatile

`batchSizeSamples` is a Fireworks server-side knob, so the numbers above say
nothing about Tinker. To answer "what about Tinker?", the identical 100k job
(rank 32, 1 epoch, lr 2e-4, `SFT_BATCH_SIZE=256`) was run end-to-end on
Tinker's client-driven loop, in two chunks with one durable resume (the
workspace shell caps a call at ~5 min):

| provider @ batch 256 | wall (end-to-end) | examples/hour | tokens/hour |
|---|---|---|---|
| Tinker (2026-07-18, uncontended) | **7.4 min** (445 s, incl. one resume) | **~809,000** | ~87.8M |
| Fireworks | 34.6 min | 173,565 | 18.8M |

Caveats — read before picking Tinker for the 10M run:

- **Tinker throughput is account-contention-volatile (~10× swings).** The
  2026-07-17 provider bench measured Tinker at ~33k ex/h on this same slice at
  batch 64; today's uncontended run is ~24× that. The Fireworks number has
  been steady across runs; the Tinker number is a best-case snapshot.
- Steady-state in-run rate was ~1.07 steps/s (~980k ex/h); the wall number
  includes startup, one resume restart, and final checkpoint saves.
- Batch 256 helps Tinker too (fewer round-trips in the pipelined
  forward_backward loop), but the dominant factor today is the uncontended
  account, not the batch.

**Implication for the 10M run:** at today's Tinker rate it would finish in
~12–15 h; at the contended rate from the provider bench, ~2 weeks. Fireworks
at batch 256 is the *predictable* ~58 h. Decision rule: if the run must feed
Tinker RL afterwards, start it on Tinker and check throughput after the first
30 min (status CLI ETA); if it extrapolates past ~4 days, stop and switch to
Fireworks. Probe checkpoint registered under the `tkb256_` prefix.

---

# River arm audit (2026-07-17)

The original speed-bench report (which lived at
`chess-trainer/artifacts/SFT_SPEED_BENCH.md`) was lost to a task merge —
gitignored `artifacts/` files don't survive merges. The numbers that matter
for the River caveat are re-stated and resolved here.

## The caveat, resolved

The River speed-bench arm (`spdrv_sft`, 100k rows, 1,563 steps) completed but
its trainer emitted no per-step loss, so "loss went down" could not be checked.

**Finding (2026-07-17): the checkpoint did learn.** A 16-position greedy
move-quality probe (`chess_trainer.experiments.river_ckpt_eval`, results in
`artifacts/river_ckpt_eval.json`):

| arm | legal rate | avg cp loss (legal moves) |
|---|---|---|
| untrained River base (Qwen/Qwen3.6-35B-A3B-FP8) | 0.00% | n/a |
| `spdrv_sft` checkpoint | 12.50% | 272 |

Base emits zero legal moves; the trained checkpoint plays legal moves on
1-in-8 positions greedily after only 100k rows. River training is real.

## Why 12.5% is lower than comparable Tinker/Fireworks runs — diagnostic

**Short answer: the 12.5% is largely a measurement artifact, not a model
weakness.** Two bugs in how River's reasoning models were sampled suppressed
the apparent legality rate; fixing them should raise it substantially.
See **`docs/research/RIVER_DIAGNOSTIC.md`** for the full root cause analysis.

Summary of causes:

1. **Token budget (most likely):** `max_move_tokens = 8` was exhausted inside
   the `<think>…</think>` prefix that River models always emit before the bare
   move. Generation stopped mid-thought; `_strip_thinking` returned empty
   string. **Fixed:** `river_io.make_sampling_params` now uses
   `RIVER_MAX_MOVE_TOKENS = 300` (env-overridable) and no stop sequences for
   the terse path.

2. **Stop sequence fires mid-thought:** `stop=["\n"]` fired on the first
   newline *inside* the thinking trace, same outcome as (1). **Fixed** by the
   same change above (empty stop list for the terse River path).

3. **Metric mismatch:** The 12.5% is per-position greedy legality; Tinker's
   numbers are full-game completion rates (requires every move to be legal).
   These are not directly comparable — early Tinker at 80k rows (ab_rank) also
   showed 0% greedy *game completion*, which is consistent with ~12% per-move
   legality.

4. **Base model difference (structural):** River has no Qwen3-8B; it uses
   Qwen3.6-35B-A3B-FP8, a reasoning MoE that spends LoRA capacity overriding
   its chain-of-thought prior alongside learning chess. Not a blocker for scale
   runs, just means more data is needed.

## Auditability fix

`river_io.run_sft` now logs the server-reported `loss` (and normalized
`loss_per_token`) from each `forward_backward` `ForwardResult` into the run
doc via `RunStatus.update(metrics=...)`, plus a console line every 25 steps.
Future River runs show their loss curve in `python -m chess_trainer.status`.

## Re-running the probe

```bash
CHESS_PROVIDER=river RIVER_EVAL_ARMS=base,ckpt RIVER_EVAL_POSITIONS=16 \
  PYTHONPATH=chess-trainer python -m chess_trainer.experiments.river_ckpt_eval
```

Arms can be run separately (`RIVER_EVAL_ARMS=ckpt`) — results merge into the
JSON. First checkpoint-loaded sample takes ~25s (warm-up); budget accordingly.
