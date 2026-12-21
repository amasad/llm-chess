# Fireworks AI Feasibility Report

**Date**: 2026-07-16  
**Task**: Port chess-trainer training and serving from Tinker to Fireworks AI  
**Author**: Agent (Task #78)  
**Status**: Provider abstraction implemented; inference blocked pending account activation; SFT ready; RL documented fallback

---

## Executive Summary

| Capability | Verdict | Notes |
|---|---|---|
| Qwen3-8B in Fireworks catalog | ✅ CONFIRMED | `accounts/fireworks/models/qwen3-8b`, state=READY |
| Supervised LoRA fine-tuning | ✅ CONFIRMED | `supervisedLoraTunable: true` |
| RFT (RL fine-tuning) | ✅ MODEL-LEVEL | `rlLoraTunable: true`, but chess environment doesn't map cleanly (see §5) |
| Logprobs on completions | ✅ API-LEVEL | `/inference/v1/completions` with `logprobs=1` returns per-token logprobs |
| Serverless inference | ❌ NOT SUPPORTED | `supportsServerless: false` for qwen3-8b; dedicated deployment required |
| Live inference test | ⚠️ BLOCKED | Fresh account (created 2026-07-16); billing activation + dedicated deployment required before testing |
| Tinker→Fireworks checkpoint import | ⚠️ NOT YET DONE | Tinker saves HF-format adapters; upload path implemented but not tested (blocked by inference access) |

---

## 1. Model Availability

**Qwen3-8B is in the Fireworks model catalog** and fully supports LoRA fine-tuning:

```
Model name : accounts/fireworks/models/qwen3-8b
Display    : Qwen3 8B
State      : READY
Model type : qwen3
Parameters : 8.19B
Context    : (check model spec)
supervisedLoraTunable : true
supervisedFullParameterTunable : true
rlLoraTunable : true
rlFullParameterTunable : true
rlTunable : true
supportsServerless : false   ← dedicated deployment required
supportsLora : true
```

The Fireworks catalog also has Qwen3 in sizes 0.6B, 1.7B, 4B, 14B, 30B, 32B, and 235B, giving us a clear upgrade path without changing model family.

---

## 2. Inference

### 2a. Serverless vs Dedicated

Qwen3-8B has `supportsServerless: false`, meaning it cannot be hit directly on Fireworks' shared "serverless" inference tier the way e.g. Llama 3.1 can.  A **dedicated deployment** must be created through the Fireworks console or API before the model can serve requests.

Once deployed, the endpoint is the standard OpenAI-compatible completions API:
```
POST https://api.fireworks.ai/inference/v1/completions
{
  "model": "accounts/YOUR_ACCOUNT/deployedModels/DEPLOYMENT_ID",
  "prompt": "<position text>",
  "max_tokens": 8,
  "temperature": 0.5,
  "logprobs": 1,
  "stop": ["\n"]
}
```

The response includes `choices[i].logprobs.token_logprobs` — per-token log-probabilities in the same format used by the chess-trainer's importance-sampling RL.

### 2b. Inference Implementation Status

`chess_trainer/fireworks_io.py` implements:
- `sample_moves()` and `batch_sample_moves()` — call the completions REST API, return the shared `Sample` dataclass with `text`, `token_ids`, and `logprobs`
- `make_sampling_params()` — builds Fireworks sampling params with the same stop-sequence / token-budget logic as `tinker_io.make_sampling_params()`
- Thread-pool concurrency for batched multi-prompt sampling (replaces Tinker's future-based concurrency)

`chess_trainer/provider_io.py` routes `sample_moves`, `batch_sample_moves`, and `make_sampling_params` to either backend based on `CHESS_PROVIDER`:
- `CHESS_PROVIDER=fireworks` → `fireworks_io`
- `CHESS_PROVIDER=tinker` (default) → `tinker_io`

`chess_trainer/webapp/server.py` and `chess_trainer/evaluate.py` now import from `provider_io` instead of `tinker_io`.

### 2c. To activate Fireworks inference

1. **Add billing** to the Fireworks account at https://app.fireworks.ai  
2. **Deploy qwen3-8b** (or a fine-tuned adapter) as a dedicated deployment  
3. Set `FIREWORKS_MODEL=accounts/YOUR_ACCOUNT/deployedModels/YOUR_DEPLOYMENT` in Replit Secrets  
4. Set `CHESS_PROVIDER=fireworks` in the workflow environment  

The play server and eval commands will then route through Fireworks automatically.

### 2d. Live verification (2026-07-16, dedicated deployment)

A dedicated deployment of base qwen3-8b was created
(`accounts/example-account/deployments/acywz7ok`, state READY) and the full
`provider_io → fireworks_io` path was exercised end-to-end with
`CHESS_PROVIDER=fireworks FIREWORKS_MODEL=<deployment>`:

| Call | Latency | Result |
| --- | --- | --- |
| greedy `sample_moves` (n=1) | **0.46 s** | 200 OK, per-token logprobs returned |
| sampled `sample_moves` (n=8, T=0.5) | **0.40 s** | 8 choices in one request |
| `batch_sample_moves` (2 prompts × 4) | **0.41 s** | thread-pool fan-out works |

For comparison, Tinker sampling for the same call shape typically takes
multiple seconds per request — Fireworks is roughly **an order of magnitude
faster** per move, which is the latency claim the parity benchmark (§6) needs
to confirm at game scale.

Notes:
- The deployment serves the **untrained base model**, so move quality is junk
  by construction; strength parity requires uploading the fine-tuned LoRA
  adapter and deploying it (§3, and the activation checklist in §8).
- `logprobs=1` and `n>1` both confirmed live on `/inference/v1/completions`.
- The `model` field accepts the deployment resource name
  (`accounts/.../deployments/<id>`) directly.

---

## 3. Checkpoint Format (Tinker → Fireworks Import)

### Tinker checkpoint format

Tinker saves adapters as `tinker://run-id/.../sampler_weights/...` URIs.  When fetched, they are HuggingFace PEFT adapter format (`adapter_config.json` + `adapter_model.safetensors`).  This is the universal LoRA checkpoint format that all fine-tuning platforms can import.

### Fireworks import path

Fireworks supports importing HF-format adapters via file upload.  The `fireworks_io.upload_training_file()` function handles the multipart upload.  The SFT job then uses the uploaded file as a training dataset, not as a starting adapter.

**A full checkpoint import** (using an existing Tinker adapter as the Fireworks starting weights) would require:
1. Downloading the Tinker adapter weights to disk
2. Uploading them to Fireworks as a base model (via `POST /v1/{account}/models`)
3. Launching SFT or RFT from that uploaded adapter

This is **not yet implemented** — it would only matter if we want to continue fine-tuning an existing Tinker checkpoint on Fireworks rather than training from the Qwen3-8B base.  The default path is to retrain from the Qwen3-8B base on Fireworks with the current SFT dataset.

### Checkpoint registry

The checkpoint registry (`checkpoints.json`) now supports `fireworks://` pointers alongside `tinker://` ones.  The pointer format is:
```
fireworks://accounts/YOUR_ACCOUNT/models/YOUR_FINE_TUNED_MODEL
```
or for a deployed model:
```
fireworks://accounts/YOUR_ACCOUNT/deployedModels/YOUR_DEPLOYMENT
```

The server and evaluate code check the pointer scheme via `provider_io.is_fireworks_path()` to select the right sampling backend.

---

## 4. SFT Port

### Live verification (2026-07-16, 80k endgame run)

The full SFT launch path was exercised live against the API. Two schema
corrections were required and are now in `fireworks_io.py`:

- **Dataset upload is a two-step datasets API**, not a files API:
  `POST /v1/{account}/datasets` (create record with `datasetId`,
  `displayName`, `userUploaded: {}`, `exampleCount`), then
  `POST /v1/{account}/datasets/{id}:upload` (multipart), then poll until
  `state: READY`.
- **SFT job body uses flat Training-V2 fields**: `epochs`, `learningRate`,
  `loraRank`, `batchSizeSamples` (a `hyperparameters` object and `batchSize`
  are both rejected). Job states come back as `JOB_STATE_RUNNING` /
  `JOB_STATE_COMPLETED` / `JOB_STATE_FAILED`, and the fine-tuned model is in
  `outputModel`.

With those fixes, an 80,000-row endgame dataset uploaded and a LoRA rank-32,
1-epoch job launched successfully (run id `fw_endgame80k`). The launcher also
supports `FW_SFT_ATTACH_JOB=<job resource name>` to re-attach to an in-flight
job after a crash instead of relaunching.


### Dataset format conversion

Fireworks SFT expects JSONL in chat format:
```json
{"messages": [
  {"role": "system", "content": "You are a chess engine. ..."},
  {"role": "user",   "content": "<position text>"},
  {"role": "assistant", "content": "e2e4"}
]}
```

The chess-trainer produces `{"prompt": ..., "completion": ...}` rows.  `fireworks_io.convert_dataset_to_fireworks_format()` handles the conversion.

**What is lost vs Tinker**: The Tinker `cross_entropy` loss takes a `weights` vector with per-token masking (0.0 on prompt, 1.0 on completion).  Fireworks SFT uses the standard causal LM convention where only the final assistant turn is trained — which achieves the same masking effect (prompt tokens are not graded), but loses the ability to set fractional weights (e.g. the `weight=0.5` rehearsal anchor trick in RL).  For standard SFT this is not a problem.

### Job launch

`fireworks_io.launch_sft_job()` submits a job to `/v1/{account}/supervisedFineTuningJobs`.

`chess_trainer/fireworks_sft.py` is the arm-file guarded workflow launcher (mirrors the `scale_run.py` pattern):
```bash
# Arm and launch:
touch chess-trainer/artifacts/.arm-fw-sft
CHESS_PROVIDER=fireworks python -m chess_trainer.fireworks_sft
```

The launcher:
1. Converts the dataset to Fireworks chat format
2. Uploads it to Fireworks
3. Submits the SFT job with config hyperparameters (lora_rank, sft_epochs, sft_lr, sft_batch_size)
4. Polls until completion, reporting progress via RunStatus
5. Registers the result in the checkpoint registry as a `fireworks://` pointer
6. Optionally deploys the fine-tuned model (set `FIREWORKS_DEPLOY=1`)

### Run-status reporting

All progress goes through the standard `RunStatus` contract — `chess_trainer/status.py` shows it, `bench_watcher.py` picks it up on the same cadence.

### Registry contract preserved

The SFT launcher appends a new checkpoint entry but **never touches `default`** — the live app keeps playing the pinned checkpoint.  Promoting to default is still a separate explicit action.

---

## 5. RL Port — Gap Analysis and Decision

### What Fireworks RFT offers

Fireworks RFT (`rlLoraTunable: true` on qwen3-8b) is a batch RL fine-tuning service.  From the Fireworks docs on the parameter-tuning RL loss method:
- The job takes a fixed prompt file + a **reward function URL** (an HTTP endpoint the Fireworks service calls for each completion)
- It runs GRPO or PPO internally, with the caller providing rewards
- The reward endpoint receives `{"prompt": ..., "completion": ...}` and returns `{"reward": float}`

### Pieces that don't map

The chess environment's RL loop has properties that don't fit the Fireworks RFT interface:

| Chess RL requirement | Fireworks RFT interface | Gap |
|---|---|---|
| Multi-ply rollouts (model plays N plies against Stockfish to harvest positions) | Fixed prompt file, no in-loop model calls | **Hard gap**: Fireworks can't call the model mid-game during reward evaluation |
| On-policy position harvesting (rl_env collects positions from the model's own games) | Prompt file is static, set before the job starts | **Hard gap**: position distribution can't adapt to the current policy |
| Per-token advantages (GRPO needs action logprobs from the sampling policy) | Fireworks returns logprobs; GRPO internals are managed by Fireworks | Fireworks manages the GRPO update; we can't inject per-token advantages |
| Stockfish centipawn-loss reward | Reward function URL (HTTP) | **Solvable**: expose the chess reward evaluator as an HTTP endpoint |
| rl_entropy_coef, rl_boundary_gate, outcome reward blending | Fireworks manages the RL update | **Not configurable**: Fireworks' RL is a black box with fixed reward shaping |

### Decision

**RL training stays on Tinker**.  The hard gap is the multi-ply on-policy rollout: the chess environment plays the model against Stockfish mid-step to collect positions, which requires calling the model inside the reward loop.  Fireworks RFT's architecture separates position collection (static prompt file) from reward (HTTP callback) and doesn't support model calls inside the reward function.

The Fireworks RFT interface *could* replace RL if we switch to a static position pool (the original non-on-policy RL mode), but the on-policy harvesting has been the key lever for completion improvement (see memory note: rl-onpolicy-positions.md).  Giving it up for Fireworks RFT compatibility would regress training quality.

### Future path to Fireworks RFT

If Fireworks adds support for multi-turn rollouts in their reward interface (or if we accept the static-pool trade-off), the implementation would be:
1. Build a static position JSONL file from Stockfish games (already available: the SFT dataset)
2. Expose `rl_env.score_move()` as an HTTP endpoint (a simple FastAPI route)
3. Submit an RFT job pointing at that endpoint
4. Handle the lack of on-policy position adaptation

---

## 6. Parity Benchmark

Live benchmarking against a Fireworks-served checkpoint is not yet possible because:
1. The Fireworks account needs billing activation before dedicated deployments can be created
2. No fine-tuned model has been trained on Fireworks yet (SFT job not run due to same blocker)

**Expected improvements** once inference is activated, based on Fireworks' documented latency:
- Tinker sampling latency: ~2-4 seconds per move (8 samples at temperature 0.5)
- Fireworks dedicated GPU latency: <500ms per move (much faster TTFT on GPU inference)
- This would make the chess game feel significantly more responsive for players

### How to run the benchmark

Once `CHESS_PROVIDER=fireworks` and `FIREWORKS_MODEL` are set:
```bash
# Standard bench (greedy + sampled, 20 games each)
CHESS_PROVIDER=fireworks python -m chess_trainer.evaluate

# Full completion benchmark
CHESS_PROVIDER=fireworks python -m chess_trainer.completion_benchmark
```

The results should be compared to the Tinker baseline from the most recent benchmark run (recorded in the run status docs for the `scale2m_sft` run).

---

## 7. What Was Built

### New files
- `chess_trainer/fireworks_io.py` — Fireworks REST backend (inference + SFT job launch + format conversion)
- `chess_trainer/provider_io.py` — provider router; callers import from here instead of `tinker_io`
- `chess_trainer/fireworks_sft.py` — arm-file guarded SFT launcher CLI

### Modified files
- `chess_trainer/webapp/server.py` — imports `sample_moves`, `make_sampling_params` from `provider_io` (not `tinker_io`)
- `chess_trainer/evaluate.py` — same

### Unchanged (Tinker default is preserved)
- `chess_trainer/tinker_io.py` — untouched; still the default backend
- `chess_trainer/sft_train.py` — still imports from `tinker_io`; Fireworks SFT is a separate launcher
- `chess_trainer/rl_train.py` — still imports from `tinker_io`; RL stays on Tinker
- `chess_trainer/checkpoints.py` — untouched; `fireworks://` pointers are stored as plain strings in the existing JSON structure
- All existing `tinker://` checkpoints still resolve correctly

---

## 8. Activation Checklist

To put Fireworks inference into production:

- [ ] Add billing to the Fireworks account at https://app.fireworks.ai
- [ ] Train a SFT model on Fireworks (run `fireworks_sft.py` after arming)
- [ ] Deploy the fine-tuned model as a dedicated deployment via the Fireworks console
- [ ] Set `FIREWORKS_MODEL=<deployed-model-resource-name>` in Replit Secrets
- [ ] Set `CHESS_PROVIDER=fireworks` in the Chess Engine workflow environment
- [ ] Restart the Chess Engine workflow
- [ ] Run the parity benchmark and compare completion rate + forfeit ply vs Tinker baseline
- [ ] If parity is confirmed, update `checkpoints.json` `default` to the Fireworks checkpoint

Tinker remains the default and all existing `tinker://` checkpoints keep working at every step.

---

## 9. Action-value distillation lane (harness-assisted policy class)

A second, **separate** policy class trained and served on Fireworks, after
"Grandmaster-Level Chess Without Search" (arXiv 2402.04494):

- **Training**: the model learns to answer *(position, candidate move) → win%
  bucket* — 26 buckets, single letters A–Z, one token — on data decoded from
  DeepMind's ChessBench action-value shards (`value_data_pipeline.py`;
  Stockfish multipv self-labeling is an opt-in coverage fallback via
  `VALUE_SOURCE=stockfish`). Slices are cached and mirrored to Object Storage
  under the standard dataset-pointer convention.
- **Inference**: `evaluate.value_argmax_policy` — the *rules engine*
  enumerates every legal move, the model scores each candidate via the chat
  endpoint's first-token logprobs over the bucket letters (probability-
  weighted expected win%), and the harness plays the argmax.

**Reporting rule (do not break this):** games under value-argmax complete
legally **by construction** — the model never has to emit a legal move. Its
completion rate says nothing about raw legality and must never be merged with
the greedy / majority-vote numbers. Every bench row, registry entry, and
status line for this lane carries the tag `value-argmax (harness-assisted)`.

Operational pieces:

- `fireworks_value_sft.py` — arm-file-guarded launcher (`.arm-fw-value-sft`),
  run-status reporting, job re-attach on poller death (`FW_SFT_ATTACH_JOB` or
  the one-shot `.fw-value-sft-attach-job` file), trains through the chat
  template with `VALUE_SYSTEM_PROMPT` (inference uses chat completions with the
  same system prompt — train/inference format must match). Registers
  `fireworks://<model>#<deployment>` under the `value_` checkpoint prefix;
  never touches the pinned `default`. Reuses a warm READY deployment when one
  exists (`ensure_deployment`).
- `value_benchmark.py` — arm-file-guarded (`.arm-value-bench`) ≥20-game bench:
  Stockfish ladder, argmax-move cp-loss, and the shipped policy's latest bench
  point quoted alongside (from bench history — replaying the Tinker default
  is not this lane's job). Appends `policy_class`-tagged rows to the run's
  bench jsonl.
- Both stages share the **Value Lane** workflow (the platform's 10-workflow cap
  forced consolidation; the old one-shot `Fireworks SFT` workflow for the
  finished `fw_endgame80k` run was retired — its command lives in
  `fireworks_sft.py`'s docstring).

Out of scope by design: promoting this checkpoint to the app default, RL on
this lane, paper-scale data, and re-ranking the move-prediction model's
candidates with the value model.
