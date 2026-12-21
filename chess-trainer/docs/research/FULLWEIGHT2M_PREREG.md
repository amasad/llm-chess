# Pre-Registration: `fullweight2m`

**Status: FROZEN BEFORE PAID SMOKE — no paid work authorized yet**

This document freezes the single-arm product bet before any Lambda instance,
model upload, or paid evaluation. The controller hashes this file. The user's
approval receipt must bind that exact SHA-256.

## 1. Decision

Train exactly one fresh `Qwen/Qwen3-8B` model with full-parameter SFT on the
sealed two-million-row chess corpus below. The only product question is whether
the final eligible model beats the shipped engine under the shipped policy.

- No LoRA control.
- No prose pre-stage, web text, repeated commentary, forced endgame mixture, or
  second arm.
- No serving promotion.
- No continuation beyond 2M rows. A 5M continuation requires a separate task
  and new explicit spend approval.

## 2. Frozen model and corpus

### Model

- Hugging Face model: `Qwen/Qwen3-8B`
- Revision: `b968826d9c46dd6066d109eabc6255188de91218`
- Initialization: fresh base at that exact revision; no parent checkpoint

### Corpus identity and composition

- Dataset registry key:
  `fullweight2m_dataset_s2000000_sha0c8dc9c5f48f4604`
- SHA-256:
  `0c8dc9c5f48f46045bf5bb4da2bd4a8a30d010e7c8c892cc6661f3e849649b7d`
- Rows: exactly `2,000,000`
- Mirrored corpus object:
  `chess-trainer/datasets/fullweight2m_dataset_s2000000_sha0c8dc9c5f48f4604.jsonl`
- Mirrored metadata object:
  `chess-trainer/datasets/fullweight2m_dataset_s2000000_sha0c8dc9c5f48f4604.meta.json`
- Interleave: deterministic 92/8 counter-based blend

| Slice | Rows | Provenance |
|---|---:|---|
| Fresh terse move rows | 1,840,000 | General cache interval `[62,760,000, 64,600,000)` |
| Structured reasoning | 160,000 | Sealed canonical-position-unique slice below |

The terse interval starts at the prior scanner high-water mark of 62,760,000.
The live freshness guard scanned 80 evidence files, found no overlap, and
declared the interval only after successful materialization.

Structured key:
`fullweight2m_structured_s160000_sha470bcb16d18643a6`

Structured SHA-256:
`470bcb16d18643a67688ef80096b1cf818900bec1c16d12d32d800565591a2fa`

The structured slice has 160,000 unique canonical positions and zero
duplicates: 156,708 agreement-filtered traces plus 3,292 legal
human-commentary backfills. It is not claimed unseen; only the terse interval
is declared fresh.

### Frozen conversion exclusion

Both slices were filtered against all four frozen conversion identities:
`game_id`, canonical position, exact game, and opponent line.

- Terse exclusions: 0 in every category
- Structured exclusions: 0 in every category
- Frozen pack SHA-256:
  `2140429ef4cce98c00b12be52cfe13a704b5b0f0400c669c1f68b85e1a90fbb1`
- Frozen baseline SHA-256:
  `34c80d0859b142f53d0872dbbce7c23750517747e208b532a71a9ee39e5827d5`

### Exact tokenizer totals

Tokenizer: `Qwen/Qwen3-8B` at the pinned model revision, vocabulary size
151,643, vocabulary fingerprint `3ec3c124e02b7ace`, max sequence length 2,048.
Counts include prompt, completion, and EOS exactly as the trainer sees them.
No row is truncated.

| Slice | Prompt | Completion | Total | Truncated |
|---|---:|---:|---:|---:|
| Terse | 192,484,583 | 11,048,240 | 203,532,823 | 0 |
| Structured | 35,740,037 | 5,802,002 | 41,542,039 | 0 |
| **All** | **228,224,620** | **16,850,242** | **245,074,862** | **0** |

## 3. Frozen optimization recipe

| Setting | Value |
|---|---|
| Full-parameter updates | yes (`lora_rank=0`) |
| Precision | FSDP BF16 parameters, FP32 reductions |
| Global batch | 128 rows |
| Micro-batch | 8 per rank on eight GPUs |
| Gradient accumulation | 2 |
| Learning rate | `2e-5` |
| Optimizer | AdamW, betas `(0.9, 0.95)`, weight decay `0.0` |
| LR schedule | constant `LambdaLR` |
| Gradient clipping | FSDP global norm `1.0` |
| Max sequence length | 2,048 |
| Epochs | 1 |
| Maximum optimizer steps | 15,625 |
| Maximum rows | 2,000,000 |
| Checkpoint interval | 250 optimizer steps |
| Final export | BF16 Hugging Face safetensors at the final completed step |

Runtime pins are in `gpu_box/requirements-fullweight2m.txt`; bootstrap and
resume require an exact runtime fingerprint. The trainer command writes to
`~/out/one_arm_full_param` and includes `--export-final-hf`.

## 4. Exact-resume prerequisite

Before the long run, a paid smoke must produce
`artifacts/fullweight2m_smoke.json` and pass the checked evidence schema.

Required evidence:

- Two different provider instance IDs.
- Box A termination confirmed by provider listing absence.
- DCP checkpoint relayed to durable object storage with pointer and manifest
  hashes.
- Box B restores the relayed checkpoint.
- Uninterrupted and restored trajectories compare bit-for-bit.
- Runtime fingerprint includes Python, PyTorch, CUDA, cuDNN, Transformers,
  Tokenizers, Safetensors, and Hugging Face Hub.
- A production-shape `Qwen/Qwen3-8B` full-parameter probe records rows/hour.
- The production-shape probe measures `final_export_seconds` from final BF16
  gather start through durable relay completion.
- Every dollar spent by both smoke boxes is recorded.

The full checkpoint includes model, optimizer, scheduler, per-rank RNG,
corpus cursor and SHA, exact config, tokenizer/config assets, recursive file
manifest, and `DONE` written last. Missing or mismatched state fails closed.

## 5. Budget and stop rules

Hard all-in external-spend cap: **$2,000.00**.

This replaces the original $500 cap following the user's explicit 2026-08-23
authorization to spend up to $2,000. The data, optimizer, checkpoint,
evaluation, single-arm, and no-promotion contracts are unchanged.

| Bucket | Limit |
|---|---:|
| Smoke and Lambda training cash stop | $1,900.00 |
| Upload and gated evaluation reserve | $75.00 |
| Contingency reserve | $25.00 |

Budget fields are non-overlapping:

1. reconciled provider spend to date;
2. live accrued but not yet invoiced instance burn;
3. committed burn to the next safe checkpoint/export/relay/termination point;
4. fixed upload/evaluation reserve;
5. fixed contingency.

Preflight uses the actual inventory price and smoke measurements:

```
worst_train_hours =
    (15,625 / smoke_steps_per_hour) * 1.20
  + (measured_final_export_and_relay_seconds / 3,600) * 1.50

training_cash = prior_spend + price_per_hour * worst_train_hours
all_in = training_cash + 75 + 25
```

It must prove `training_cash < 1900` and `all_in <= 2000`; otherwise no long-run
arm may be consumed. The live launch repeats this proof at the provider's
current price. The monitor terminates before the next committed interval can
reach $1,900 cash or the $2,000 outer cap.

Provider-confirmed termination is mandatory. A guest shutdown is not
termination and does not prove billing stopped.

## 6. Training stop conditions

The single arm stops at the first of:

1. 15,625 optimizer steps / 2,000,000 rows;
2. projected spend stop;
3. provider TTL;
4. failed checkpoint, stale relay, missing heartbeat, deadlock, or trainer
   failure;
5. non-finite training loss;
6. degradation: at three successive newly relayed checkpoints, loss EMA is
   more than 20% above the best checkpoint loss EMA observed in this run.

The final export/relay phase has a separate deadline of 1.5 times its measured
smoke duration. Training completion is not accepted until the final checkpoint,
including `hf_export/`, is fully relayed. The model selected for evaluation is
the last completed, relay-verified eligible checkpoint under this rule; there
is no retrospective best-checkpoint search.

## 7. Upload and serving isolation

After Lambda termination is provider-confirmed:

1. restore the declared final checkpoint from object storage;
2. revalidate its recursive manifest, corpus cursor, exact base revision, BF16
   export inventory, and export provenance;
3. upload only `hf_export/` as a new Fireworks custom base;
4. create or reuse only a deployment whose base model is that exact upload,
   with maximum replicas fixed at one;
5. patch minimum replicas to zero and record provider-confirmed quiescence;
6. append the sampler URI to the checkpoint registry.

The serving default must be identical before and after registration. No
promotion occurs in this task.

## 8. Ordered evaluation gates

Evaluation requires a provider-backed pre-evaluation spend receipt that reserves
the entire remaining $75 evaluation bucket and $25 contingency.

### Gate 1 — frozen live conversion

Run the frozen conversion pack against the uploaded checkpoint. Pass only when
all three deltas versus the frozen shipped baseline are non-negative:

- advantage held rate;
- mean advantage retention;
- severe blunder avoidance rate.

Failure blocks every later gate and closes the bet.

### Gate 2 — shipped-policy wide bench

Run 150 games using the shipped always-score policy. Pass only when the
candidate's match score clears the pre-existing
`ab_stats.cross_arm_threshold(150)` comparison versus the frozen shipped
default. Failure blocks Elo and closes the bet.

### Gate 3 — Elo

Only if gates 1 and 2 pass, run 50 games per ladder rung with the frozen ladder
instrument. Elo does not authorize promotion.

## 9. Verdict

- `RECOMMEND_SEPARATE_5M_TASK` only if conversion and wide bench pass, Elo runs,
  and candidate Elo is at least 50 points above the shipped default.
- `CLOSE` for any failed or blocked gate, an Elo delta below 50, or an
  interrupted campaign without an eligible export.

Finalization requires a provider-backed post-evaluation spend receipt, verified
Lambda listing absence, Fireworks minimum replicas at zero, unchanged serving
default, and total external spend no greater than $2,000.

## 10. Approval contract

No paid smoke, Lambda launch, upload, deployment, or evaluation may occur until
the user explicitly authorizes up to $2,000 in total external spend. The receipt
at `artifacts/fullweight2m_approval.json` must contain:

```json
{
  "approved": true,
  "approved_by": "user",
  "approved_at": "<ISO-8601>",
  "campaign": "fullweight2m",
  "budget_cap_usd": 2000.0,
  "external_spend_usd": 0.0,
  "prereg_sha256": "<exact SHA-256 of this frozen file>",
  "note": "Explicit approval for the full capped campaign"
}
```

The exact preregistration SHA is computed externally and stored in the approval
receipt and sealed run plan; it is not embedded in this self-hashed document.