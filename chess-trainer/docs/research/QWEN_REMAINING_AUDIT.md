# Remaining Qwen levers: evidence before another run

**2026-09-07 · Decision: no training yet; no paid pilot selected.**

Improving the **general-purpose Qwen chess engine remains the primary goal**.
Chess-specialized architectures are fallback/reference work, not a substitute
objective. This audit neither changes nor reopens the active native-reference
ladder, any experiment, or the production default.

## Executive answer

The project has **not exhausted credible Qwen mechanisms**. In particular, the
successful recipe has no recorded matched optimizer/learning-rate-schedule
comparison. But “not fairly tested” is not the same as “worth buying now.”
The archive does not yet identify a scoring-bias or broad teacher-label problem
that warrants a corrective training campaign.

Two recommendations in the earlier strategic audit are now **completed**:

- [Cross-model correction](CROSS_MODEL_CORRECTION_VERDICT.md): **NO-GO**.
  The full-weight model helped on deliberately selected incumbent failures but
  was weaker on representative splits; the safe selector kept the incumbent.
  The zero-width interval describes identical selected decisions, not evidence
  of precise population equivalence. No selector or model inference was retried.
- [Qwen3.8 supported-interface diagnostic](QWEN38_NATIVE_DIAGNOSTIC.md):
  **STOP after the three-position smoke**. Its bounded native protocol failed
  the frozen quality/cost gate. The 120-position batch, games, and fine-tuning
  did not run. This is not a population estimate or a general fine-tunability
  verdict. The smoke was not repeated.

## Evidence map

| Deliverable | What it establishes |
|---|---|
| [Coverage matrix](QWEN_REMAINING_COVERAGE.md) | Executed successes/failures, inconclusive measurements, outstanding proposals and genuinely untested mechanisms; parents, objectives, doses, policies, uncertainty and final citations. |
| [Scoring audit](QWEN_REMAINING_SCORING.md) | Current total-logprob semantics, candidate boundaries, provider differences, archive admissibility and missing tokenizer/context evidence. |
| [Frozen scoring diagnostic](QWEN_REMAINING_SCORING_PREREG.md) | One alternative only: exact completion-token mean versus total, with changed-decision and whole-game-cluster estimands fixed before held-out source-game access. |
| [Training-source audit](QWEN_REMAINING_SOURCES.md) | Bounded retained-source sample, local exact-tablebase checks, finite Stockfish adjudication, exposure/mix observations and explicit raw-provenance limitations. |
| [Optimizer review](QWEN_REMAINING_OPTIMIZATION.md) | Historical successful-campaign code and execution receipts, not inference from unrelated pretraining plans; the missing matched comparison and the controls it would require. |

All conclusions refer to the **experiment that actually ran**, not superseded
preregistrations or an old task title. A closed product bet can still leave its
scientific components unisolated. Conversely, a small noisy “MATCH” does not
prove equivalence, and an unresolved effect does not oblige another purchase.

## Offline findings and their limits

### Scoring is a real unanswered extraction question, not a demonstrated bug

The current single-model scorer sums the logprobs of the trained completion
`" {uci}\n"`. The picker does not divide by token count. Promotions differ in
character length; other UCI strings can differ in tokenization. Neither fact
proves a damaging length bias: sequence probability is a legitimate objective,
and token normalization changes that objective rather than automatically
“correcting” it.

Tinker concatenates separately encoded prompt/completion IDs. Fireworks selects
the completion span from offsets in concatenated text. A correct replay needs
the *actual historical tokenizer and boundary*, not the tokenizer currently
cached under the same model name. Score-array length is a candidate count, not
a completion-token count.

The [archive report](QWEN_REMAINING_SCORING.md) states which records are
compatible and which fields cannot be recovered. No incompatible model,
truncated candidate set, guessed token count, or FEN-only history was substituted.
The requested comparative better/worse/tied counts, median/mean regret,
severe-harm tails and whole-game confidence bands are **unavailable where the
admissibility gate fails**, not fabricated zeros. No static finding here is
evidence of Elo.

### Retained targets permit a narrow quality check, not a general label verdict

The preregistered endgame diagnostic selected 48 rows by stable hash from a
bounded 20,000-row window. All 48 targets preserved the best Syzygy WDL outcome;
45/48 positions had alternative outcome-equivalent moves. Finite Stockfish
MultiPV gave median target regret of 1 cp **in the retained single-run receipt**.
Three mate-sentinel cases distorted that run's mean while preserving the exact
tablebase outcome. These time-limited scores are not deterministic; a review
rerun changed ranks and mean regret. Only sample selection and aggregation of
the original observations are exactly reproducible. No finite-search aggregate
is treated as a stable label-error estimate.

That says **no WDL-bad targets in this small synthetic endgame sample**. It does
not validate all general-source labels, DTZ optimality, teaching value, or
conversion difficulty. The general-source transformation discards the original
depth distribution, competing PVs, margins and source-game identity; a known
depth floor is not the observed depth distribution. Compact rehearsal supplies
show repeated FEN exposure but are not a representative substitute for the
incumbent's actual corpus.

The local analysis was capped in advance at 110 seconds, single-worker;
48 roots completed in about 78 seconds. No teacher-model inference, corpus
regeneration, training, or GPU rental was used. Source hashes, selected records,
achieved finite-search depth and limitations are retained in the linked report.

### The successful Qwen schedule has not been isolated

The executed `commscale5_sft-3e25da17` continuation used Qwen3-8B, rank 128,
batch 128, 2M rows, an 8% commentary slice, and restored its parent's full
training state. The historical trainer specifies Adam, LR `2e-4`, betas
0.9/0.95 and epsilon `1e-8`, with constant LR and no warmup or decay.
Provider-side weight decay is not authenticated by the retained receipt.
The review distinguishes code/config reconstruction from values explicitly
recorded at runtime.

It consumed the epoch and evaluated the final checkpoint; it did not select a
“best loss” checkpoint. Later promotion was based on game evidence. Other
campaigns varied data, order, rank, models or objectives, and a small LR ablation
on River/GLM is not a Qwen control. The verified conclusion is **no located
matched schedule trial on the successful recipe**, not literal exhaustion of
all historical settings or a claim that constant LR caused the plateau.

## Ranked remaining hypotheses

Rank orders **expected information**, not predicted Elo. Cost is intentionally
marked unknown where no exact matched preflight exists; historical throughput
or unrelated rental receipts are not a current all-in budget.

| Rank / distinct hypothesis | Expected information | Feasibility and cost uncertainty | Cheap falsifier / prerequisite | Decision now |
|---|---|---|---|---|
| **1. Optimizer trajectory at fixed exposure**: does the update schedule, rather than more rows, limit this continuation? | High discrimination: a matched schedule contrast could isolate optimization from parent/data/dose. No positive effect has been measured. | Existing trainer can express constant LR, but a fair schedule contrast must freeze schedule clock, inherited moments, order, masks and endpoints. All-in cost **unmeasured**, including both controls and game confirmation. | Offline identity/control audit: if exact parent state and identical fresh corpus/order/token masks cannot be bound, no isolated test is possible. Loss alone cannot screen it into a win. | Scientifically open; **not a selected pilot**. |
| **2. Completion-token length treatment**: does total likelihood versus per-token mean change useful legal choices? | High information at low marginal compute **only with compatible archived vectors**; could expose extraction rather than training limitations. | Current archives have identity/context gaps; additional model scoring is not authorized. With recorded counts, the arithmetic is cheap. | Prove exact candidate counts/token spans and that normalization changes decisions. Then demand median, better/worse split and tail-safe clustered regret improvement—not just a favorable mean. | Offline admissibility stop; no serving change. |
| **3. Teacher uncertainty / source-window quality**: are high-regret or ambiguous targets concentrated in identifiable training sources? | Moderate: distinguishes poor labels from equally good alternatives or distribution drift. Existing endgame sample does not support broad label corruption. | Small local samples feasible; raw multi-analysis provenance largely discarded. Original general-window reconstruction and wider adjudication costs are **unknown**. | Retained-label comparison followed by bounded adjudication of actual source windows. Reject the “bad label” claim if disagreements are low-margin/WDL-equivalent or the source cannot be identified. | Missing general-window evidence; no relabeling or consensus-filter pilot. |
| **4. Dense game-sequence supervision at matched good-move targets** | Could isolate sequence context/representation, not new credit assignment. No measured transfer signal yet. | Long histories multiply tokens; source quality and game-disjointness must be established. Cost **unmeasured**; simple concatenation is not enough. | Offline legality/history replay, equal target quality and loss-bearing-token accounting. If treatment changes teacher or supervision density too, it does not isolate context. | Conditional research question only. |
| **5. Color-swap/rank-reflection extraction** | Tests orientation dependence conditionally, not a new trained chess architecture. | Doubles scoring for a two-view rule before latency/guard costs; transformed histories may be out of distribution. No justified paid design yet. | Exact legal-set bijection and replay of colors, castling, en passant and clocks. The transformed standard root is **Black to move**. If these fail, stop before any scoring; no ordinary-root shortcut. | No spend; no inference or transform campaign selected. |
| **6. Matched adapter/full-parameter representation access** | Existing full-weight product loss does not isolate parameterization. A different readout alone is not evidence of a new mechanism. | Expensive, optimizer/exposure/parent matching difficult, all-in budget **unmeasured**. | First identify an affordable, exact matched control and a representation-specific prediction that differs from old text-value/soft-policy distillation. If not, reject the proposal. | Not justified now; no reopening of cancelled full-weight work. |

**Not new levers:** relabeled anti-blunder/on-policy SFT, another dose of the
closed text-value or soft legal-policy objective, policy-only search depth,
the completed correction-selector, and another run of the supported-interface
smoke. A hidden-state value head would need to isolate a genuinely different
representation/readout claim at matched supervision; its existence alone does
not erase the 60k/1M value-distillation and hybrid-reranking results. DeepMind
results do not identify which change would improve Qwen.

## Spending decision and what would change it

**Zero paid pilots are specified or requested. Recommend no training yet.**
This meets the “at most one” requirement deliberately: neither a positive
archived extraction signal nor a demonstrated teacher defect was established,
and no exact all-in budget exists for the scientifically open optimizer contrast.
Ranking that question first is not approval to launch it.

If later evidence warrants choosing **one** pilot, its approval packet must
close all of these gates before any paid operation:

1. **Matched control:** exact parent checkpoint and optimizer-state policy,
   corpus bytes/order, loss-bearing masks/token budget, batch/rank, provider and
   policy. Change one declared mechanism, not several convenient settings.
2. **Frozen evidence:** whole-file hashes for train/eval inputs, explicit
   position and source-game disjointness, tokenizer/boundary identity, policy
   guards and common openings/colors. Missing provenance blocks the claim;
   evaluation FENs or new filenames do not establish independent source games.
3. **Measured all-in budget:** cost for **both arms**, setup, tokenization,
   training, checkpoint relay/storage, static/CoT checks, paired games,
   teardown and safety margin, including prior/unresolved spending. Reuse valid
   receipts if applicable; any new paid throughput preflight itself needs
   separate spending approval. No invented dollar cap based on another model.
4. **Fixed selection/stopping:** identical endpoint or predeclared checkpoint
   selection for both arms; a frozen inspection schedule and sample size;
   hard budget/deadline and protocol-failure stops. Honor the existing
   degradation rule at scheduled game checks. No automatic extension after
   noisy results and no promotion on decreasing loss.
5. **Interface preservation:** run the existing `cot_guard` on frozen,
   disjoint prompts where applicable; missing child metrics fail the gate.
   Preserve terse and explanation behavior, not just the trained interface.
6. **Broad-game confirmation:** static gains can only screen a candidate.
   Require common-opening/color game evidence with independent-unit
   uncertainty, severe-harm reporting, acceptable latency/cost, and the
   existing ladder before a separate explicit adoption decision. A small
   rejection screen is not proof of modest Elo improvement.

This is an approval checklist, **not an unfunded sweep or runnable pilot**.
No arm files, endpoints, infrastructure campaign, production settings, or active
native-reference measurements were modified.