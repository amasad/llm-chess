# Verifiable-reward RL on the dense enumerate-and-score engine — NO-GO (closed for good)

**Verdict: not run.** The planned RL campaign (verifiable rewards: list
correctness vs python-chess, chosen-move-in-own-list consistency, and
score-ranking agreement with Stockfish, blended with cp-loss) was explicitly
gated on the upstream dense enumerate-and-score SFT clearing its phase-2 gate.
It did not, so no RL was started and no checkpoints were produced.

## The upstream gate result

Gate (`dense_benchmark.gate_verdict`, spec in `chess-trainer/DENSE_COT_FORMAT.md`):
GO iff enumeration recall ≥ 0.25 **AND** greedy completion ≥ the terse 2M
baseline (10%, 20 games, `scale2m_sft-addce69c`).

Dense SFT checkpoint (120k rows, LoRA rank 64, batch 256, 1 epoch, Fireworks,
from the Qwen3-8B base):

| axis                     | dense SFT     | terse 2M baseline | gate bar        |
|--------------------------|---------------|-------------------|-----------------|
| enumeration recall       | 0.43          | n/a               | ≥ 0.25 ✅       |
| enumeration precision    | 0.42 (7% exact set) | n/a         | (informational) |
| greedy completion        | **0%** (median forfeit ply 10) | 10% | ≥ 10% ❌  |
| sampled completion       | 15%           | 70%               | (informational) |
| tokens/move (median)     | 193           | 5                 | (informational) |

The gate failed on the axis that matters: at this scale the dense trace
*costs* legality/completion relative to the terse recipe, it does not buy it.

## Why RL on top would be wasted spend

- RL cannot exceed what the SFT data encoded (see
  `.agents/memory/rl-diversity-literature.md`); a checkpoint at 0% greedy
  completion has nothing for a completion-aware or verifiable reward to
  amplify.
- Prior CoT RL runs actively eroded the trace format; the anti-erosion
  machinery exists to *preserve* an ability, not to create one. There is no
  well-formed enumeration ability here to preserve (7% exact-set rate).
- The verifiable-reward components presume the model reliably emits a
  parseable scored list; at recall/precision ~0.4 most groups would be graded
  almost entirely by the list-correctness penalty, collapsing the reward back
  to "stop enumerating" — the exact erosion failure the task was designed to
  avoid.

## The curriculum retry (2026-07-20) — gate failed again; lane closed for good

The lane's own reopening lever was tried: dense SFT **warm-started from the
best terse checkpoint** (`scale10m_sft-057113c7`, greedy 30% / sampled 75%),
so legality was already in the weights before the trace format was taught.
Mechanics: the Tinker LoRA was merged to full bf16 weights and uploaded to
Fireworks as custom base `scale10m-best-full`
(`scripts/prep_scale10m_fw_base.py`); custom bases are not LoRA-tunable on
Fireworks, so the dense SFT ran **full-parameter** (`loraRank: 0`, LR 2e-5,
batch 256, 1 epoch, same 120k-row corpus). Run `dense_curr`, checkpoint
`dense_sft-d1bbcc77`.

| axis                  | dense from base (120k) | dense curriculum (this run) | terse 2M baseline | gate bar |
|-----------------------|------------------------|-----------------------------|-------------------|----------|
| enumeration recall    | 0.43                   | **0.70** (precision 0.93)   | n/a               | ≥ 0.25 ✅ |
| greedy completion     | 0%                     | **5%** (mfp 34)             | 10%               | ≥ 10% ❌ |
| sampled completion    | 15%                    | **65%** (mfp 44)            | 70%               | (info)   |
| tokens/move (median)  | 193                    | 195                         | 5                 | (info)   |

The curriculum moved every axis exactly as hypothesized — enumeration got
much cleaner and the warm start carried most of the terse sampled strength —
but the format itself still *costs* greedy completion relative to the same
weights playing terse (5% vs the donor checkpoint's 30%). The dense trace tax
is not a knowledge problem the curriculum can fix: emitting a ~195-token
scored list before every move multiplies the per-game chance that one
malformed/illegal line ends the game (final_legal_rate 0.95/move ≈ ~13% legal
over 60 plies played greedily). With both reopening levers now spent (larger
corpus economics unchanged, curriculum tried), the lane is **closed for
good**; the task-121 RL recipe stays unrun.

*No app defaults were changed by this closure (the concurrent promotion of
`scale10m_sft-057113c7` to registry default was a separate, explicit task).
The registry gained `dense_sft-d1bbcc77` (never promoted); its benchmark
deployment was deleted, and the "Dense CoT Lane" launcher workflow was
removed since the lane is closed. The `scale10m-best-full` Fireworks base
remains available as a warm-start/serving asset. To rerun the curriculum
recipe anyway: relaunch `chess_trainer.dense_sft` with
`FIREWORKS_BASE_MODEL=<custom base>` and note custom bases require a
full-parameter job (`loraRank: 0`, LR ~2e-5) launched via the
`.fw-sft-attach-job` path — see `.agents/memory/fw-custom-base-finetune.md`.*

# Verifiable-reward RL on the dense enumerate-and-score engine — NO-GO (closed for good)

**Verdict: not run.** The planned RL campaign (verifiable rewards: list
correctness vs python-chess, chosen-move-in-own-list consistency, and
score-ranking agreement with Stockfish, blended with cp-loss) was explicitly
gated on the upstream dense enumerate-and-score SFT clearing its phase-2 gate.
It did not, so no RL was started and no checkpoints were produced.


## Follow-on lane: harness-enumerated "pick" (2026-07-20)

The dense wall was the *trace tax* of writing the list. The `pick_` lane
removed the tax entirely — the harness enumerates the legal moves into the
prompt and the model only picks one (`<move>uci</move>`). Result
(`PICK_RL_RESULT.md`): the format works as a **completion crutch** (match
score ~0.05 terse → ~0.20 pick, purely by never forfeiting) but the moves stay
mediocre (avg cp-loss ~205) and **one bounded verifiable-reward RL chunk buys
nothing** (Δscore +0.025, Δcp +4.7 on 40 games — noise; reward saturates at
~0.85 from step 0). RL on this base is closed for the pick lane too; the
strength lever remains SFT data/scale.
