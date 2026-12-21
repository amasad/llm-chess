# Is the capacity wall adapter rank, or model size?

*Task #438 -- generated 2026-08-04.*

## Verdict

**Non-monotone -- the gain does not track rank.** Rank 64 beats the rank-32 control on the shipped policy by +0.070 match score (threshold +0.019), but the sweep is not ordered by rank: rank 64 peaks at 0.240 while the top rank 128 scores 0.150, *below* the rank-32 control (0.170). If a rank-32 adapter were the binding constraint, spending 4x that adapter budget could not have produced a *worse* model. A single interior arm clearing the bar is therefore much better explained by run-to-run variation -- each arm is one draw: one initialisation, one data order, one bench -- than by adaptation capacity. Read practically: at this row budget the variance *between runs* is larger than the within-run noise bar the arms are judged against, so no single-seed rank comparison at this size can carry the conclusion. The independent ladder rating says the same thing: the ladder disagrees -- rank 64 rates 860 Elo, below rank 128's 936, and below the rank-32 control's 918 -- the two measurements do not even agree on which arm is strongest.

For the **capacity pilot**, this lands much closer to the flat result than to the positive one: nothing here demonstrates adapter capacity binding at 250,000 rows, so the pilot's premise -- that **base** capacity is the wall -- is still the surviving explanation. It survives on weaker evidence than a clean flat sweep would have given. And the pilot must still design around the confound this campaign *did* establish firmly: the provider's LoRA-rank ceiling falls as the base grows, so a bigger-base arm is forced onto a smaller adapter. Rate the pilot against this campaign's rank-64 arm, which subtracts that difference out, rather than against the rank-128 lineage leader.

**Does rank become a standing knob for future runs?** **No -- not on this evidence.** A win that does not order by rank is not a capacity finding, so rank does not become a standing knob. Keep the existing rank-128 default: it is the provider ceiling for this base, so it is also the safe choice, and it costs nothing extra (training is billed per token). The one durable practice this campaign does justify is recording a base's rank cap before costing it, because that cap moves with base size. Settling rank itself needs several seeds per rank so between-run variance can be separated from the rank axis; at one seed per arm it cannot be.

## What was run

Three arms, **fresh from `Qwen/Qwen3-8B`** (a rank change cannot be a continuation -- the adapter shape differs), on the **same 250,000-row corpus** (`egmix_dataset_s2000000`: the settled production recipe -- 30% pre-blend Syzygy endgame, the standard ~8% CoT blend, general rows past every prior lineage default), with an identical recipe (batch 128, 1 epoch, same LR, same shuffle seed). **Rank is the only variable.**

Primary axis is the **shipped policy** -- always-score argmax-legal on every ply, which is what the app plays -- over 50 games vs Stockfish skill 0. Match score and blunder rate are per-*move* averages over 2,656 scored moves, so their noise threshold is +0.019; completion rate is per-game, threshold +0.141.

## Results

| arm | shipped match | vs control | shipped completion | blunder | severe | greedy match | greedy completion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 32 (control) | 0.170 | +0.000 | 100% | 27% | 10% | 0.000 | 0% |
| rank 64 | 0.240 | +0.070 | 100% | 29% | 10% | 0.000 | 0% |
| rank 128 | 0.150 | -0.020 | 100% | 27% | 9% | 0.000 | 0% |

### In-run strength trajectory -- sampled completion (8+4-game points; read the shape, not the dots)

| arm | sampled completion by bench point | demonstrably plateaued? |
|---:|:---|:---|
| rank 32 | 25% -> 25% -> 25% -> 25% | **no** -- flat series, no signal |
| rank 64 | 25% -> 0% -> 25% -> 25% -> 25% | **no** -- still at its high-water mark |
| rank 128 | 25% -> 0% -> 0% -> 25% | **no** -- still at its high-water mark |

### Ladder (shipped policy, mate + draw guards)

| arm | Elo | vs control |
|---:|---:|---:|
| rank 32 (control) | 918 (95% CI 853-980; below the 962 calibration floor) | -- |
| rank 64 | 860 (95% CI 789-926; below the 962 calibration floor) | -58 |
| rank 128 | 936 (95% CI 873-996; below the 962 calibration floor) | +18 |

Every arm here is a 250k-row from-scratch run, so these are weak-engine ratings well below the lineage leader; what matters is the *spread between them*. Overlapping confidence intervals mean the ladder cannot separate the arms either.

Context (not an arm): the lineage leader `commscale5_sft-3e25da17` is a rank-128 checkpoint trained by *continuation* over many more rows than any arm here, so it is not comparable to these from-scratch arms and is listed only for orientation.

## Capability and price (step 1, recorded before spending)

### Observed throughput per rank (from the arms themselves, not the probe)

| arm | train wall clock | examples/hour |
|---:|---:|---:|
| rank 32 | 3.0 h | 82,059 |
| rank 64 | 0.8 h | 325,509 |
| rank 128 | 0.8 h | 317,080 |

These are measured on the same corpus at the trainer's real pipeline depth, under whatever contention the account actually saw. **They are not a clean per-rank throughput measurement.** The spread here is far wider than the probe's (below), and the campaign was interrupted and resumed several times, so any arm that straddled a restart carries that dead time in its wall clock. Rank does not plausibly change throughput by this much. Budget from the probe's per-rank figures and read these only as an upper bound on real elapsed time.

### Throughput and price per rank (Qwen/Qwen3-8B)

| rank | s/step | examples/h | tokens/h | h per 250k-row arm | $ per arm |
|---:|---:|---:|---:|---:|---:|
| 32 | 3.37 | 136,759 | 18,145,141 | 1.83 | $15 |
| 64 | 4.25 | 108,384 | 14,380,320 | 2.31 | $15 |
| 128 | 3.21 | 143,493 | 19,038,637 | 1.74 | $15 |

Price basis: $0.44 per 1M training tokens (Tinker published training price list (USD per 1M training tokens)).

### Provider LoRA-rank ceiling, whole catalog

| max LoRA rank | model |
|---:|:---|
| 128 | `Qwen/Qwen3-8B` |
| 128 | `Qwen/Qwen3.5-397B-A17B:peft:262144` |
| 128 | `Qwen/Qwen3.5-4B` |
| 128 | `Qwen/Qwen3.5-9B` |
| 128 | `Qwen/Qwen3.5-9B-Base` |
| 128 | `Qwen/Qwen3.6-27B` |
| 128 | `meta-llama/Llama-3.2-3B` |
| 64 | `Qwen/Qwen3-235B-A22B-Instruct-2507` |
| 64 | `Qwen/Qwen3-30B-A3B` |
| 64 | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| 64 | `Qwen/Qwen3.5-35B-A3B-Base` |
| 64 | `Qwen/Qwen3.5-397B-A17B` |
| 64 | `Qwen/Qwen3.6-35B-A3B` |
| 64 | `deepseek-ai/DeepSeek-V3.1` |
| 64 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` |
| 64 | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` |
| 64 | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16:peft:262144` |
| 64 | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16:peft:262144` |
| 64 | `thinkingmachines/Inkling` |
| 64 | `thinkingmachines/Inkling-Small` |
| 64 | `thinkingmachines/Inkling-Small:peft:262144` |
| 64 | `thinkingmachines/Inkling:peft:262144` |
| 32 | `moonshotai/Kimi-K2.6` |
| 32 | `moonshotai/Kimi-K2.6:peft:131072` |
| 32 | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` |
| 32 | `openai/gpt-oss-120b` |
| 32 | `openai/gpt-oss-120b:peft:131072` |
| 32 | `openai/gpt-oss-20b` |

Two things to read off that table. **Rank is free in dollars** -- training is billed per token and token count does not depend on rank, so the arms cost the same and differ only in wall clock. And **the rank ceiling falls as the base grows**: the 8B allows 128, every large base allows 64 or 32. Buying a bigger base on this provider means buying a smaller adapter.

## Scope

* No arm is promoted to serving default; promotion stays an explicit step gated on the ladder.
* Full-parameter training is out of scope (that lane produces non-tunable outputs and lives elsewhere).
* The base model, the corpus and every recipe knob other than rank were held fixed.
