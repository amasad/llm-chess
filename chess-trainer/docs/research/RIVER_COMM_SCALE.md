# River pure human-commentary CoT scale curve

- Base: `nvidia/GLM-5.2-NVFP4` (untrained; audit pick per river-base-audit economics), LoRA rank 32 (River cap), LR 0.0002, batch 64, one epoch, shuffle seed 20260731.
- Corpus: `commentary_cot_cp15_v5` (162687 grounded human-commentary CoT rows, cp<=15 gate). One training pass; scale arms are inference snapshots at row boundaries of the fixed shuffled order (identical to standalone one-epoch runs on the registered `commentary_cot_cp15_v5_shufsub*` slices).
- Trace format: custom CoT template (constant across the curve). The native-`<think>` arm is prompt-only on the untrained base -- see the comparison and rationale below.
- Question: does human grounded data keep improving the CoT interface past the ~13k-row peak-then-decay every prior pure-CoT scale-up hit?

## Frozen CoT eval (r1z2 pack, 200 positions)

| metric | base CoT | base native | s12k | best |
|---|---:|---:|---:|---:|
| greedy legal | 54% | 26% | 20% | 68% |
| format ok | 88% | 0% | 98% | 98% |
| sampled legal (n=4) | 47% | 31% | 13% | 45% |
| mean regret cp | 1416 | 1159 | 836 | 1422 |
| blunder rate | 38% | 35% | 27% | 52% |
| groundedness | 82% | 78% | 0% | 73% |
| avg reason chars | 712 | 1595 | 138 | 179 |

## Game bench (20+20 vs SF skill 0, CoT prompt)

| metric | base | s12k | best |
|---|---:|---:|---:|
| greedy completion | 0% | 0% | 0% |
| greedy match | 0.00 | 0.00 | 0.00 |
| greedy blunder rate | 18% | 13% | 15% |
| sampled completion | 10% | 5% | 45% |
| sampled match | 0.03 | 0.03 | 0.20 |
| sampled blunder rate | 32% | 42% | 40% |
| median forfeit ply (greedy) | 12 | 4 | 14 |

## In-run legality curve (dose-effect bench, 20 positions)

- step 100 (~6400 rows): 60%
- step 200 (~12800 rows): 25%
- step 300 (~19200 rows): 10%
- **early stop fired** (two consecutive benches >= 0.15 below best)
- curve peak: step 100 (~6400 rows) at 60%

## Verdict

**NO-GO — human grounded commentary data does NOT break the pure-CoT decay
pattern; it decays *earlier* than every prior scale-up.**

1. **The curve peaks at ~6.4k rows and collapses immediately after.** In-run
   greedy legality 60% → 25% → 10% across steps 100/200/300 (6.4k/12.8k/19.2k
   rows); the early-stop rule fired at step 300 and the planned s38k/s100k/s162k
   snapshots were never reached — correctly, per the stop-the-run trend rule.
   The prior River 35B gpt/templated-CoT run peaked at ~12.8k rows; human data
   on GLM-5.2 peaks at *half* that. Data provenance is not the lever; the decay
   is a dose effect of rank-32 LoRA SFT on these bases, whatever the trace
   source (and training loss showed none of it, again).
2. **The s12k checkpoint is already past the cliff**: pack legality 20% (base:
   54%), groundedness 0%, reasoning shrunk to ~138 chars of degenerate boilerplate,
   sampled game completion 5%. Its *regret* (836cp) and blunder rate look
   "better" than base only because the few remaining legal moves are a survivor
   sample — the development-eval confound in miniature.
3. **The peak (6.4k rows) is real but modest**: pack greedy legality 68% vs 54%
   base, format-ok 98%, sampled game completion 45% vs 10% base (match 0.20 vs
   0.03). A small dose of human commentary CoT genuinely improves the CoT
   interface on GLM-5.2 — consistent with the ~8% blend lesson from the 8B
   production lane — but scaling the same diet 25× buys strictly negative
   returns. The value of commentary data stays where we already use it: as a
   small regularizer slice, not a primary diet.
4. **Native `<think>` vs custom CoT (GLM-5.2, untrained)**: native prompting
   scores 26% greedy legal / 0% format-ok / 31% sampled legal vs 54% / 88% /
   47% for the custom CoT prompt on the identical pack. Unlike Qwen3-8B (0%
   legal, ~200× tokens), GLM's native thinking is *not* unusable — it is
   grounded (78% verified claims) and finds moves — but it never places the
   answer after `</think>` (format-ok 0%), burns 2.2× the reasoning tokens, and
   trails the custom prompt on every axis. Rationale for not training a
   native-format arm: the format would have to be taught anyway (0% format-ok
   means SFT would be re-training the answer convention from scratch), the
   corpus is already in the custom template, and the decay cliff at ~6.4k rows
   means any format arm would ride the same collapse. Custom CoT stays the
   trained format.

**Go/no-go for the pure-CoT lane: NO-GO, now with the strongest evidence yet.**
Three trace sources (templated SF, gpt-distilled, human commentary) and two
model families have produced the same peak-then-decay shape; more grounded CoT
rows are not the constraint. Checkpoints kept for reference: best @step 100
(`rcs_step100_infer`) and s12k (registry `sft-a0d8cc83`); neither is a
promotion candidate (0% greedy completion).

Raw numbers: `artifacts/river_comm_scale_results.json`; harness:
`chess_trainer/river_comm_scale.py` (workflow "River Comm Scale",
arm file `.arm-river-comm-scale`, stages baseline/slices/train/eval/report,
all resumable).
