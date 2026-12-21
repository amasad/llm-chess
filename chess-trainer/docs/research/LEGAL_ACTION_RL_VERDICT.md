# Legal-action RL verdict

## Question and answer

This probe asked whether one mathematically aligned RL chunk adds value beyond direct legal-action distillation when both operate on the complete legal move set.

> **Verdict: no added value beyond direct legal-action distillation.**

No second chunk is allowed, regardless of this result. The serving default was not changed.

## Objective proved before spending

- Behavior policy: temperature-1 softmax of current sequence scores over every legal UCI completion.
- Groups: eight stochastic draws with replacement; the exact sampled moves, behavior probabilities, Stockfish regrets, and advantages are persisted in the result.
- Loss: signed completion cross-entropy. Exact zero-sum group advantages cancel the complete legal-set log-normalizer, so its gradient is the one-step on-policy legal categorical policy gradient.
- Provider gate: the installed Tinker SDK's official custom-loss bridge documents backend CE as `sum(-logprobs * weights)` and itself sends `weights=-grad`; negative TensorData weights were verified before a training client was created.

## Frozen setup

- Parent `commscale_sft-bf6c5d9c` (untouched Task-297 parent, not its treatment).
- Frozen holdout `legal_policy_pack_commscale_sft_bf6c5d9c_n360_h20_d12_s297_cfg0d5cd9f83558` (72 positions).
- Exactly 4 updates; 4 positions/update; 8 sampled legal actions/position.
- Each update: 32 RL datums + 32 same-parent rehearsal datums (16 terse, 16 CoT).
- Learning rate `4e-05`; Stockfish regret depth `12`.

## Diagnostics across the four updates

- Mean unique sampled actions/group: 3.2875.
- Mean reward spread: 0.8206695720365509.
- Mean policy effective sample size: 3.0957889224829476.
- Mean clipping fraction: 0.0.
- Mean KL from frozen parent: 0.0013430881403255117.
- Mean Stockfish-ranking drift vs frozen parent: -0.0019851219845748065.

## Frozen ranking holdout

| metric | parent | legal-action RL | delta |
|---|---:|---:|---:|
| expected cp regret | 1013.220167 | 1010.654944 | -2.565222 |
| blunder probability | 0.624999 | 0.624677 | -0.000322 |
| severe blunder probability | 0.327419 | 0.327390 | -0.000030 |
| top-choice agreement | 0.125000 | 0.125000 | +0.000000 |

## 50 + 50 always-score comparison

- Frozen parent (50 games): match `0.620`, blunder `0.1729`, severe `0.0555`.
- Legal-action RL (50 games): match `0.650`, blunder `0.1670`, severe `0.0455`.
- Candidate − parent: `{'match_score': 0.030000000000000027, 'blunder_rate': -0.005864915488788119, 'severe_blunder_rate': -0.009987278031532508}`.

## Untouched CoT interface

- Parent greedy legal `0.667`; candidate `0.817`.
- Guard: `FAIL` `{'legal_rate_drop': -0.15, 'format_rate_drop': -0.166667, 'cp_regret_worse': 94.409, 'grounded_rate_drop': 0.0}`.

## Beyond direct distillation

Task 297's direct legal-action treatment `lptrt_sft-3364ba65` was classified **merely sharpened existing beliefs**. This RL verdict uses the same parent, frozen ranking holdout, CoT guard, and always-score game policy, so the comparison does not stack RL on that treatment.

Decision rule: success requires candidate match score > parent, candidate game blunder rate < parent, no match-score regression, frozen ranking expected regret and blunder probability no worse than parent, and the Task-297 CoT legal/format/regret/groundedness guard to pass.

(Auto-generated when the sealed campaign completed.)
