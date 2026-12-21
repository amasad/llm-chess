# R1-Zero campaign: pure RL from the untrained GLM-5.2 base (River)

Base: `nvidia/GLM-5.2-NVFP4` (untrained; audit 20+20: greedy 0% / sampled 10%, 75% legal, ~109 tok/move). No SFT, no distillation. CoT rollouts (reason + one UCI move), reward = 0.5*cp-loss + 0.5*outcome (legal end > survive > early forfeit), legality-gated reason bonus 0.1, entropy 0.03, explore T=1.0, LR 4e-05, LoRA rank 32, on-policy positions, NO rehearsal anchor / boundary gate (nothing to anchor to; nothing solved). Chunks of 4 steps, **50+50 wide bench after every chunk** (20-game numbers are never verdicts), stop on flat/degrading. Budget boxed: max 4 chunks / 100,000,000 sampled completion tokens. Comparison anchors: vote8 (Tinker 8B SFT-then-RL: greedy 40% / sampled 76%) and the untrained base itself.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 0% | 0.00 | 12 | 20% | 0.03 | 29 | untrained base (50+50 wide bench) |
| 1 | 4 | 0% | 0.00 | 6 | 20% | 0.07 | 28 | flat/degrading -- stop |

**Stop:** stopped: trend rule after chunk 1: flat/degrading -- stop; best=base (no chunk improved); completion tokens spent=785,114

**Attempt 1 stopped (config bug, not the experiment's answer):** chunk 1 degraded greedy (median forfeit ply 12 -> 6.5) with trace inflation (avg reasoning 578 -> 1866 chars in 4 steps) because the entropy bonus used rl_train's *sequence-sum* surprisal -- at ~1000-token CoT length, `0.03 * sum(-logp)` (~60 reward units) swamped the +-2 task reward, so GRPO mostly learned "write longer, rarer traces". Attempt 2 normalizes the entropy bonus per token (`-mean logp`), keeping the anti-collapse tie-break at reward scale. Base anchor bench and cumulative token spend carry over.

| 1 | 4 | 0% | 0.00 | 12 | 26% | 0.08 | 33 | improved -- continue |
| 2 | 8 | 0% | 0.00 | 13 | 20% | 0.04 | 30 | flat/degrading -- stop |

**Stop:** stopped: trend rule after chunk 2: flat/degrading -- stop; best=r1z_rl-975a6c7f; completion tokens spent=2,476,417

## Verdict (attempt 2, final)

**Pure RL from a big untrained base does not beat SFT-then-RL — but it does move, briefly.** One 4-step chunk of outcome-blended GRPO lifted sampled completion 20% → 26% (score 0.03 → 0.08, median forfeit 29 → 33) and produced the base's first-ever greedy full-game finishes (2% in one 50-game bench, 0% in a repeat — i.e. at the noise floor). Chunk 2 gave it all back (sampled 20%, score 0.04): the trend gate stopped the campaign after 8 total steps.

Comparison at the anchors:

| | greedy comp | sampled comp |
|---|---|---|
| untrained GLM-5.2 base | 0% | 20% |
| **R1-Zero best (chunk 1, `r1z_rl-975a6c7f`)** | **0%** | **26%** |
| vote8 (8B SFT-then-RL, Tinker) | 40% | 76% |

Spend: ~2.5M completion tokens (~4.7M total) across both attempts — under 3% of the 100M budget cap; the trend rule, not the budget, ended the run.

Lessons:
- **The R1-Zero regime is real but shallow here.** GRPO had gradient from step one (reward spread ~0.4, legality 63% → 80–87% during training, zero collapse), and the base's native CoT stayed board-grounded throughout — the legality-gated reason bonus + per-token entropy did their job. But one chunk exhausted the easily-reachable gains; chunk 2 regressed, echoing vote9's pattern despite the "fresh headroom" hypothesis.
- **Entropy bonuses must be per-token for CoT rollouts.** Attempt 1's sequence-sum surprisal (~60 reward units on 1000-token traces vs ±2 task reward) made GRPO optimize trace length, not chess.
- **Training legality gains don't transfer to full games.** 87% per-move legality at step 5 still meant 0% greedy completion at ply 60 — the compounding wall that SFT data buys through (ChessLLM) and RL alone does not.

Registry: `r1z_rl-975a6c7f` (chunk 1, best) and `r1z_rl-8911a9c2` (chunk 2) carry their 50+50 bench metrics; the app default was never touched.

## Attempt 3 (salvage -- reward autopsy fixes)

Resumed from the best chunk's training weights. Diagnosis of the chunk-2 giveback: (1) the 8-ply outcome window saturated once per-move legality cleared ~85% (survive prob 0.87^4 = 0.57 and rising) -- the completion half of the reward went nearly constant, leaving groups reward-flat; (2) the 1e-6 collapse floor let those flat groups train anyway, GRPO's 1/std normalization amplifying entropy-bonus trace-rarity into full-scale noise updates; (3) the forfeit ramp could exceed the legal-loss value (0.6*7/8 = 0.525 > 0.5), inverting the documented ordering exactly where a maturing policy's continuations live. Fixes: window 24 plies + adaptive (x2 when >60% of continuations survive, cap 48; floor 8); raw-reward collapse floor 0.05; forfeit capped below every legal end; entropy 0.03 -> 0.01; LR 4e-5 -> 2e-5; flat verdicts now trigger a confirmation re-bench (verdict on the pooled 100+100 average).

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| 3 | 12 | 0% | 0.00 | 13 | 28% | 0.07 | 34 | improved -- continue |
| 4 | 16 | 0% | 0.00 | 14 | 34% | 0.12 | 26 | improved -- continue |

**Stop:** stopped: chunk cap reached (4); best=r1z_rl-f2ccf372; completion tokens spent=3,924,506

## Verdict (attempt 3, final)

**The reward autopsy was right, and it bought two more improving chunks — but the answer to the campaign question is unchanged: pure RL from a big untrained base does not beat SFT-then-RL.**

Attempt 3 resumed from chunk 1's training weights with the fixes above. Both new chunks improved sampled completion — 26% → 28% (chunk 3) → **34%** (chunk 4, score 0.12, median forfeit 26) — and the campaign ended at the 4-chunk cap with the trend still *improving*, not on the trend rule. Greedy completion never moved off 0% (median forfeit ply 12 → 14.5 across the whole campaign).

| | greedy comp | sampled comp | sampled score |
|---|---|---|---|
| untrained GLM-5.2 base | 0% | 20% | 0.03 |
| attempt-2 best (chunk 1) | 0% | 26% | 0.08 |
| **attempt-3 best (chunk 4, `r1z_rl-f2ccf372`)** | **0%** | **34%** | **0.12** |
| vote8 (8B SFT-then-RL, Tinker) | 40% | 76% | — |

Spend: 3.92M completion + 3.50M prompt tokens (~7.4M total, 16,795 requests) — ~7% of the 100M budget cap.

Lessons (attempt 3):
- **The chunk-2 giveback was a reward pathology, not a headroom ceiling.** With the outcome window widened + adaptive (it fired 24 → 12 after chunk 3's >60% survive rate), forfeit capped below every legal end, the 0.05 raw-reward std floor, per-token entropy 0.01, and LR 2e-5, GRPO improved for two consecutive chunks where attempt 2 regressed immediately. Reward saturation diagnostics (survive-fraction, spread per group) are cheap and should run from step one.
- **The greedy axis is untouchable by pure RL here.** +14 points of sampled completion over the campaign, zero greedy games finished, ever. Same wall as every prior lane: sampling diversity can be bought, deterministic legality compounding cannot — that's SFT data's job (ChessLLM).
- **The trend was still rising at the cap.** A follow-up could extend the campaign from `r1z-train-s15`, but each sampled point costs ~1M completion tokens/chunk and the target axis (greedy) shows no life — extension is a sampled-only bet.
- **Ops:** the River transport wedge (session pinned to a dead gRPC channel; SDK heartbeat tolerates 30 min; `timeout=` never fires) cost two multi-hour bench stalls until `river_io` got a wall-clock watchdog + generation-guarded session reset. Also: a workflow-restart wave can orphan a running campaign that keeps writing state — harmless here, but console output is lost; trust the run doc and bench jsonl.

Registry: `r1z_rl-096a92c5` (shakedown), `r1z_rl-975a6c7f` (chunk 1), `r1z_rl-8911a9c2` (chunk 2), `r1z_rl-5db6530b` (chunk 3), `r1z_rl-f2ccf372` (chunk 4, best). The app default was never touched.

Per-component reward decomposition of each chunk checkpoint: see `R1ZERO_REWARD_DECOMP.md`.
