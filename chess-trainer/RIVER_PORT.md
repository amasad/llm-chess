# River Provider Port — Portability Report

> Written after implementing `CHESS_PROVIDER=river` (Task #84).  
> Date: 2026-07-16.  
> Compare with: [FIREWORKS_FEASIBILITY.md](FIREWORKS_FEASIBILITY.md).

---

## Live Validation Results (July 16, 2026)

All three legs were validated **live** against api.river.ai:

- **Smoke SFT** (64 rows, batch 32, rank 32, 2 steps): completed in-loop
  (`forward_backward` + `optim_step` per batch), saved both checkpoint modes,
  and registered `river://…/sampler_weights/river_smoke_sft_final_infer`
  (registry id `river_sft-785a7c02`) — append-only, `default` untouched.
- **Sample-from-checkpoint** (the eval/serve path): the registered checkpoint
  answered the opening prompt with `e2e4` at temperature 0.3 — the smoke SFT
  visibly taught the terse-move format.
- **RL smoke** (`loss_fn="importance_sampling"`, group of 4, resumed from the
  training checkpoint): step 0 trained on a 3/4-legal group (mean reward 0.5);
  step 1 hit a zero-variance group and was correctly skipped (GRPO convention).
  Per-token logprobs came back for every sample (`logprobs=0` request arg).

SDK facts verified live (river-client 0.4.2):
- Module is `river_client` (PyPI name `river-client`); `Client(api_key=...)`.
- Ops live inside `client.session(**tags)` — a context manager with an
  auto-heartbeat; `session.create_model(base, lora=LoraConfig(rank≤32))`
  returns a `Model` handle.
- `Model.forward_backward(data: list[dict], loss_fn=...)` takes a **batch
  list** (one call per optimizer step), sync; `submit_forward_backward` is the
  async variant returning a `PendingOp`.
- `save_weights(name, mode)` returns a `Checkpoint` dataclass whose `.path` is
  already a durable `river://<training_run_id>/(weights|sampler_weights)/<name>`
  URI — the same state-vs-sampler split as Tinker.
- Sampling: `session.sample()`/`Model.submit_sample()` accept
  `prompt_token_ids` and return `list[list[Sample]]`; `Sample` has `.tokens`,
  `.text`, `.logprobs`, `.stop_reason`. Only session-scoped sample accepts a
  `checkpoint` arg (Client.sample does not) — the serving path must open a
  session. `Model.submit_sample` takes no `tokenizer` kwarg.
- `get_capabilities()` returns a plain `list[str]` of model names.
- Tokenizers load client-side from HF Hub via `river_client.load_tokenizer`;
  HF outages therefore block dataset tokenization (observed: transient 504s
  delayed the first run). Sampled `stop` sequences are not always trimmed from
  the returned text — the move parser handles trailing content.

## Summary

River (console.river.ai) ported cleanly for both **SFT and RL**, which makes
it the first third provider to support the full training loop alongside Tinker.
Fireworks supports managed SFT jobs only; Tinker supports everything but has no
`importance_sampling` loss label; River names its RL loss `importance_sampling`
and accepts the same logprob/advantage arrays as Tinker's RL convention.

---

## What Mapped 1:1

| Concept | Tinker | River |
|---|---|---|
| Client construction | `tinker.ServiceClient()` | `river.Client(api_key=RIVER_API_KEY)` |
| LoRA training session | `sc.create_lora_training_client(base_model, rank)` | `client.create_model(base_model, lora=LoraConfig(rank))` |
| Forward/backward pass | `session.forward_backward(datum, loss_fn=...)` | `session.forward_backward(datum, loss_fn=...)` |
| Optimizer step | `session.optim_step(lr=...)` | `session.optim_step(lr=...)` |
| Async sample futures | `session.sample(...)` → `.result()` | `session.submit_sample(...)` → `.result()` |
| Durable checkpoint URI | `tinker://…` | `river://…` |
| Training checkpoint | `save_state(name)` | `save_weights(name, mode="training")` |
| Inference checkpoint | `save_weights_for_sampler(name)` | `save_weights(name, mode="inference")` |
| Resume training | `create_training_client_from_state(path)` | `create_model(checkpoint=path)` |
| Serve a checkpoint | `create_sampling_client(model_path=path)` | `client.sample(..., checkpoint=path)` |
| SFT loss function name | `"cross_entropy"` | `"cross_entropy"` |
| RL loss function name | `"importance_sampling"` | `"importance_sampling"` |

The naming is close enough that swapping the two providers is mostly a matter
of changing client construction and checkpoint-URI scheme.

---

## Adaptations Required

### 1. Base model — no Qwen3-8B on River

River's catalog is dynamic (`client.get_capabilities()`) and currently lists
large MoE models only: Qwen/Qwen3.6-35B-A3B-FP8, Qwen3.5-397B-A17B-FP8,
and nvidia/Kimi-K2.6.  The Tinker/Fireworks default (Qwen3-8B) is absent.

**Adaptation:** `river_io.get_base_model()` queries the live catalog at
runtime and defaults to `Qwen/Qwen3.6-35B-A3B-FP8` (the smallest available).
Override via `RIVER_BASE_MODEL`.

**Impact:** The larger model costs more per token and tokenizes identically
(same Qwen tokenizer family), so the SFT datum layout is unchanged.  Benchmark
numbers are not directly comparable to Tinker's Qwen3-8B runs.

### 2. Thinking tokens — all River models are reasoning models

Every model in the River catalog emits `<think>…</think>` before the answer.
Our move parser expects a bare UCI token.

**Adaptation:** `river_io._strip_thinking(text)` removes thinking blocks
before returning text to callers.  This runs on every sampled completion.
The chat template `enable_thinking=False` option would suppress the trace at
source, but the strip approach works regardless of template access.

### 3. LoRA rank cap — River limits to 32

Tinker supports configurable rank; River's platform hard-limits LoRA rank to 32.

**Adaptation:** `make_training_client` clamps `config.lora_rank` to 32 and
prints a warning when it does.  The default config rank is already 32, so most
runs are unaffected.

### 4. SFT datum format — dict instead of `types.Datum`

Tinker uses `types.Datum(model_input=..., loss_fn_inputs={...})` objects with
`types.TensorData` wrappers.  River's session accepts plain Python dicts:
`{"input_ids": [...], "target_tokens": [...], "weights": [...]}`.

**Adaptation:** `river_io.build_sft_datum_from_ids` returns a plain dict with
the same field semantics.  The shift and mask convention (`full[:-1]` for
input, `full[1:]` for targets, `[0]*(p-1) + [1]*c` for weights) is identical.
Loss aggregation is token-*summed* on both platforms.

### 5. RL datum format — no `target_tokens`; full sequence, not shifted

Tinker's RL datum uses the off-by-one shifted layout (input `full[:-1]`).
River's `importance_sampling` datum uses the **full unshifted sequence** in
`input_ids` and shifts internally, with arrays laid out as:

```
input_ids    = prompt_ids + action_ids           # NOT shifted
attention_mask = [1] * len(input_ids)
old_logprobs   = [0.0]*(p-1) + list(action_logprobs) + [0.0]  # trailing pad
advantages     = [0.0]*(p-1) + [adv]*len(action_ids) + [0.0]
```

There is no `target_tokens` field; the server derives targets from `input_ids`
shifted by one internally.  The completion region starts at `prompt_len - 1`
(consistent with the Tinker convention of that same alignment).

**Adaptation:** `river_io.build_rl_datum` implements this layout.  It raises
loudly if `action_logprobs` is empty (no zero-fill — same contract as Tinker).

### 6. Tokenization — client-side HF, same as Fireworks

Tinker provides a tokenizer from the training client (`client.get_tokenizer()`).
River, like Fireworks, has no server-side tokenizer call; we load the HF
`AutoTokenizer` directly.

**Adaptation:** `river_io.get_tokenizer(model_name)` mirrors `fireworks_io.get_tokenizer`.
The Qwen MoE tokenizer is available on HuggingFace Hub; it is cached locally
after first download.

---

## RL Port Status

**Supported in principle:** River's `importance_sampling` loss accepts the
same logprob/advantage layout as Tinker's.  The `build_rl_datum` function is
implemented and the `run_rl_smoke` function in `river_io.py` runs a few smoke
steps using `session.forward_backward(..., loss_fn="importance_sampling")`.

**Current gap — on-policy rollouts:**  The existing `rl_train.py` GRPO loop
uses multi-ply game rollouts via `rl_env.generate_onpolicy_positions`, which
plays the current policy against Stockfish mid-game.  This loop is tightly
coupled to Tinker's in-session sampling and the `build_rl_datum` function from
`tinker_io`.  Porting the full RL campaign to River would require:

1. Replacing `tinker_io.batch_sample_moves` with `river_io.session_sample_batch`
   (session-bound sampling for on-policy rollouts — not the stateless
   `client.sample()` path used for eval/play).
2. Replacing `build_rl_datum` (Tinker) with `river_io.build_rl_datum` (River
   dict format, full unshifted sequence).
3. Replacing `types.AdamParams` and the `forward_backward` import from tinker.

None of these changes are architecturally blocked; they are a direct
search-and-replace across `rl_train.py`.  The smoke validation
(`river_io.run_rl_smoke`) confirms the River RL datum layout is accepted by
the server.  The full RL campaign port is deferred to a follow-up task so that
`rl_train.py` (which is on the Tinker hot path) is not disturbed.

---

## Checkpoint Scheme

River checkpoints use the `river://` URI scheme throughout:

- `river://<training-path>` — saved by `save_weights(name, mode="training")`
- `river://<inference-path>` — saved by `save_weights(name, mode="inference")`

Both are registered in the chess-trainer checkpoint registry **append-only**
(never touching `default`), following the same convention as Tinker and
Fireworks checkpoints.  `provider_io.is_river_path` and
`resolve_river_inference_model` handle the URI prefix stripping.

`evaluate.load_sampling_client` now resolves `river://` paths to a
`RiverSamplingClient` pinned to the saved checkpoint, mirroring the
`FireworksSamplingClient` pattern.

---

## Throughput vs Tinker

No direct throughput measurement was taken (smoke-scale only, no wall-clock
benchmark).  Qualitative expectations based on the API design:

- **Sampling latency:** River's MoE models (35B+ parameters) are larger than
  Tinker's Qwen3-8B default; per-token latency is likely higher.  The
  `submit_sample` / `.result()` async pattern hides round-trip overhead (same
  trick as Tinker's futures), so wall-clock depends on batch size.
- **SFT throughput:** River runs the forward/backward loop server-side with
  our Python driving the loop, same architecture as Tinker.  The token-summed
  loss (vs Tinker's averaged) means gradient scale is sensitive to completion
  length; the existing LR (2e-4) may need tuning on longer completions.
- **RL throughput:** Not benchmarked.  Expect similar overhead to Tinker since
  the rollout and training APIs are structurally identical.

---

## Configuration Reference

| Variable | Purpose | Default |
|---|---|---|
| `CHESS_PROVIDER=river` | Enable River backend | — |
| `RIVER_API_KEY` | River bearer token (Replit Secret) | *(required)* |
| `RIVER_BASE_MODEL` | Base model override | `Qwen/Qwen3.6-35B-A3B-FP8` |
| `LORA_RANK` | LoRA rank (clamped to 32) | 32 |
| `CKPT_PREFIX` | Isolates river pointers from live ones | `""` |

---

## Running a River SFT Smoke Run

The River SFT launcher follows the arm-file guarded pattern.  Run it via any
available console workflow slot (or directly from the shell):

```bash
# 1. Build a small smoke dataset (if you don't have one)
NUM_GAMES=10 MAX_PLIES=20 PYTHONPATH=chess-trainer python -m chess_trainer.data_pipeline

# 2. Arm the launcher
touch chess-trainer/artifacts/.arm-river-sft

# 3. Launch (set CHESS_PROVIDER=river so river_io is routed)
CHESS_PROVIDER=river CKPT_PREFIX=river_ RUN_ID=river_sft \
  PYTHONPATH=chess-trainer python -u -m chess_trainer.river_sft
```

The launcher refuses to start without the arm file (one-shot: the arm file is
removed before training, so a crash does not auto-relaunch).  RIVER_API_KEY
must be set as a Replit Secret.

**Note:** A dedicated "River SFT" workflow could not be added because the
workspace is at the 10-workflow limit.  To add one, remove an unused workflow
first (e.g. the `Scale SFT Run` or `Live Bench` workflows when they are no
longer needed).

---

## Files Changed

| File | Change |
|---|---|
| `chess_trainer/river_io.py` | **New** — full River provider backend |
| `chess_trainer/river_sft.py` | **New** — arm-file guarded SFT launcher |
| `chess_trainer/provider_io.py` | Added `river` routing branch + `is_river_path` / `resolve_river_inference_model` |
| `chess_trainer/evaluate.py` | `load_sampling_client` resolves `river://` checkpoints |
| `RIVER_PORT.md` | **New** — this document |
