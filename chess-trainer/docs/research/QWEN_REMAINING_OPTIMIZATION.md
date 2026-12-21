# Qwen incumbent: remaining optimizer / learning-rate question

## Finding

**No controlled learning-rate or learning-rate-schedule comparison is recorded
for the successful `commscale5_sft-3e25da17` Qwen recipe.** The incumbent was
actually trained with one fixed Adam configuration. Later campaigns reused that
configuration or varied other axes; none holds the incumbent parent, exact
corpus bytes and order, token exposure, and optimizer-state policy fixed while
changing only LR/schedule.

This is an evidence audit, not a request to launch a pilot or sweep. It does not
use the raw-literature or full-weight documents to infer absence.

## What actually ran

The immutable execution snapshot is commit `e3379e6` (the commit that added the
completed campaign artifacts).

| Item | Executed value | Evidence |
|---|---|---|
| Base / adapter | `Qwen/Qwen3-8B`, LoRA rank 128 | At `e3379e6`, `chess_trainer/config.py:57-66` gives the Qwen default; `.replit:128` launches commscale5 without a `MODEL_NAME` override; `prodmix_run.py:71-82` pins rank 128. The archived registry label also records rank 128 (`artifacts/checkpoints.json:6549-6552`). |
| Parent | state pointer `commscale_sft`, not sampler weights | Launch command: `e3379e6:.replit:128`. The campaign resolves that pointer, explicitly rejects `/sampler_weights/`, and copies it to `commscale5_sft` (`e3379e6:chess_trainer/prodmix_run.py:175-193`). It then launches the trainer with `SFT_RESUME=1` (`:320-340`). |
| Optimizer-state policy | **carry the parent's full training state**, including optimizer state; on process interruption, carry the last durable commscale5 state | The trainer calls `create_training_client_from_state` for both campaign resume and durable resume (`e3379e6:chess_trainer/sft_train.py:452-471`). Its checkpoint comment identifies `save_state` as “full training state (adapter + optimizer)” (`:624-644`). Thus this was not a weights-only warm start and not a fresh-Adam restart. |
| Optimizer | Adam | `e3379e6:chess_trainer/sft_train.py:497-499`. |
| LR | **`2e-4`** | The launch command has no `SFT_LR` override (`e3379e6:.replit:128`), so the executed config resolves to the `2e-4` default (`e3379e6:chess_trainer/config.py:93-96`). The campaign prints that resolved value but did not archive it separately (`e3379e6:chess_trainer/prodmix_run.py:469-484`). |
| Adam beta 1 / beta 2 / epsilon | **0.9 / 0.95 / `1e-8`** | Explicit construction at `e3379e6:chess_trainer/sft_train.py:497-499`. |
| Weight decay | **unknown** | The executed `AdamParams` call specifies only LR, beta1, beta2, and epsilon (`e3379e6:chess_trainer/sft_train.py:497-499`). Neither the archived run status nor registry entry records provider-side weight decay. It is therefore not defensible to report either zero or a library default as an observed run value. |
| LR schedule | **constant LR; no warmup and no decay** | Every optimization step receives the same single `AdamParams` object (`e3379e6:chess_trainer/sft_train.py:497-499,605-616`); there is no scheduler construction or step in the executed trainer. A later matched-order continuation using this trainer explicitly documents “constant learning rate -- no warmup, no decay” (`docs/research/COTORDER_VERDICT.md:5-7`). Warmup steps/ratio = 0 and LR decay = none in recipe terms; no separate scheduler state was saved. |
| Corpus / exposure | 2,000,000 rows at offset 36,920,000; 160,000 (8%) `commentary_cot_cp15_v5` rows; batch 128; one epoch; 15,625 steps | Archived result: `docs/research/commscale5_results.json:2-15`. Recipe summary: `docs/research/COMMSCALE5_VERDICT.md:3-5`. Completed run status: `artifacts/runs/commscale5_sft.json:4-18`. |

The run status is positive execution evidence, not an intended plan: it records
seven sessions, `done: true`, and step 15,625/15,625
(`artifacts/runs/commscale5_sft.json:4-18`), plus the final state, sampler, and
checkpoint IDs (`:25-28`). The registry independently records the same sampler,
corpus size/offset/blend, and checkpoint identity
(`artifacts/checkpoints.json:6549-6564`).

**Provenance limit:** LR and optimizer settings above are reconstructed from
the archived launcher and trainer, not independently read back from remote
optimizer tensors. No complete runtime-environment snapshot was retained, so
an unrecorded inherited environment override cannot be categorically excluded.
The state-restoration API proves the intended full-state path; the provider's
moment values and internal implementation were not inspected in this offline
audit. These limits do not supply evidence of an alternate schedule arm.

## Checkpoint selection and stopping

There was **no validation-loss early stopping and no “load best model” step**.
The trainer traversed the one-epoch corpus, reporting training cross-entropy
loss as telemetry (`e3379e6:chess_trainer/sft_train.py:565-584`), saved resumable
full-state checkpoints every 250 steps, drained all pending updates, and then
saved `chess-sft-final` (`:618-669`). The archived terminal loss, `916.9654`, is
only the provider-reported final heartbeat (`artifacts/runs/commscale5_sft.json:19-23`);
it was not a selection criterion and is not an Elo result.

The **final epoch checkpoint** was the candidate. After training, the campaign
ran its 50+50 wide bench and compared it with the already-existing
`commscale_sft-bf6c5d9c` measurements
(`e3379e6:chess_trainer/prodmix_run.py:490-518`). That gate passed on sampled
match score 0.62 versus 0.52 (`docs/research/commscale5_results.json:30-39,41-70`).
Training itself did not alter the serving default: final registration was
explicitly non-promoting (`e3379e6:chess_trainer/sft_train.py:660-679`).
Promotion happened later, after a six-rung, 300-game shipped-policy ladder
reported 1433 versus 1375 (+58 Elo); the separate decision is recorded at
`docs/research/COMMSCALE5_VERDICT.md:22-36`. The current registry still points
the default at this checkpoint (`artifacts/checkpoints.json:49581`).

## Search for a matched optimizer / schedule trial

The repository-wide search covered campaign modules, archived run/result JSON,
the checkpoint registry, research verdicts, workflow launch definitions, and
git history for `SFT_LR`, `AdamParams`, scheduler, warmup, decay, and optimizer
state. The nearby results are not the missing control:

* **Scale5x reused, rather than compared, the incumbent LR.** Its table pins
  both champion and child to batch 128 / one epoch / LR `2e-4`, while changing
  rows from 2M to 10M and changing the parent to the champion
  (`docs/research/SCALE5X_VERDICT.md:25-39`). Its trajectory screen chose
  candidate checkpoints by game metrics (`:211-240`), not by loss and not
  across LR/schedule arms.
* **Commentary-order arms intentionally held the optimizer schedule fixed.**
  They used the same 160,000 rows but varied file order at constant LR with no
  warmup/decay (`docs/research/COTORDER_VERDICT.md:5-8,15-33`). This is an order
  experiment, not an optimizer experiment.
* **Fresh continuation reused the lineage hyperparameters.** Its frozen design
  specifies parent state, rank 128, batch 128, LR `2e-4`, one epoch, and durable
  full-state chaining (`docs/research/FRESHCONT_PREREG.md:77-90`); it has no
  alternate LR/schedule arm.
* **A genuine small LR comparison exists only on another provider/model.**
  River's rank-32 GLM ablation compares terse targets at `2e-4` and `2e-5` on
  the same 20k-row dataset (`docs/research/river_sft_ablation.json:2-8,29-38`;
  interpretation at `docs/research/RIVER35_NATIVE_EVAL.md:85-110`). It evaluates
  20-position greedy legality, not the Qwen incumbent's game strength, and it
  differs in base model, provider, rank, scale, parent policy, and optimizer
  implementation. It cannot answer this question.

Accordingly, existing evidence supports **“the fixed `2e-4`, constant-LR,
state-continuation recipe succeeded”**, not **“`2e-4` or constant LR is optimal.”**
No archived matched arm establishes the effect of a lower LR, warmup, cosine or
linear decay, or a fresh-versus-carried Adam state on this successful Qwen
recipe.

## What the absent matched trial would isolate

A valid comparison would change only the declared optimizer/LR schedule. Every
arm would need:

1. the **same exact parent state checkpoint**;
2. the same **optimizer-state policy** (all restore the parent's moments/step,
   or all deliberately reset them—never one of each);
3. the same corpus **bytes**, not merely the same dataset key or distribution;
4. the same corpus **order/shuffle permutation** and batching boundaries;
5. the same completion masks and therefore the same **token budget/exposure**;
6. the same rank, batch size, epoch/step budget, provider/model revision, and
   checkpoint/stop rule.

Only then would the result isolate LR/schedule. If optimizer state is carried,
the schedule definition must also say whether its clock continues from the
parent or restarts at child step zero; that choice is itself part of the
treatment. Candidate selection must be frozen symmetrically (for example,
endpoint for every arm, or an identical predeclared trajectory rule), followed
by the same game-strength instrument. Training loss can diagnose optimization,
but **loss is not Elo** and cannot substitute for the shipped-policy ladder.

**Final evidence status:** optimizer/LR schedule comparison on the successful
Qwen lineage remains **unexecuted / unresolved**. This audit imposes no pilot,
sweep, or active-training obligation.