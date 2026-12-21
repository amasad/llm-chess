# Adapter-rank capability and price check

*Task #438, step 1 -- generated 2026-08-04T02:24:52Z. Recorded before any budget was committed.*

> **Outcome of the experiment this priced:** see [`RANK_AB_VERDICT.md`](RANK_AB_VERDICT.md). The three arms did not order by rank and the ladder reversed the bench's pick, so rank did **not** become a standing knob. The two findings below stand regardless -- they are properties of the provider, not of the run.

## The two findings that matter

**1. `Qwen/Qwen3-8B` caps LoRA rank at 128, and this project already trains there.** The `lora_rank` default in `config.py` is 32, but no production campaign has ever used it -- every one of them sets 128 explicitly (rank 32 survives only in River-provider lanes, where the *provider* caps at 32). So there is no higher rank left to buy on this base, and the rank experiment has to run *downward* from the ceiling: if 32, 64 and 128 land together at matched data, adapter capacity is not what the added data has been running into.

**2. The rank ceiling falls as the base model grows.** Every large base in the catalog caps *below* the 8B: 64 for the Inkling family, Nemotron Super/Nano, the Qwen3 MoEs and DeepSeek-V3.1; 32 for Kimi-K2.6, gpt-oss and Nemotron-Ultra-550B. A bigger-base arm is therefore forced onto a **smaller adapter** than the 8B lineage already uses, so 'bigger base' and 'half the rank' move together. A flat or negative bigger-base result cannot be attributed without a matched rank-64 point on the current base to subtract the rank penalty out.

**Implication for the bigger-base pilot (task #425):** either re-scope it onto a base that still allows rank 128 -- the catalog offers `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-9B-Base` and `Qwen/Qwen3.6-27B` -- or read its result against this campaign's rank-64 arm rather than against the rank-128 lineage leader.

## Price

Tinker bills per **training token**, and token count does not depend on adapter rank, so arms at different ranks cost the *same money* and differ only in wall clock. There is no pricing endpoint on the SDK, so the list price below is hardcoded with its source and can be overridden with `RANK_PROBE_PRICE`.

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


### Method

Ceilings are read out of the provider's own rejection: a training client is requested at an absurd rank and the 400 states that model's maximum. Throughput is timed on real corpus rows at the campaign's batch size and at the **trainer's own pipeline depth** -- an unpipelined probe measures round-trip latency instead of throughput, which inflates the forecast several-fold and can even invert the rank ordering. Each rank is swept several times and the **best** round is reported, because this service's throughput swings with account contention and the fastest observation is the closest thing to an uncontended measurement.

These forecasts still ran ahead of reality: the live campaign settled well below the probe's best-of-N figures. Budget with the observed per-arm throughput recorded in `RANK_AB_VERDICT.md`, not with this table.
