# Tinker vs. River: Platform Comparison for Model Training Teams

> **Audience:** teams choosing a managed training platform for supervised fine-tuning, reinforcement learning, evaluation, and deployment-adjacent iteration.
>
> **Scope:** This is a practical engineering comparison based on the interfaces and experiments in this project. It is not a product review or a claim that every behavior applies to every model, account, or current platform release. Provider limits and model catalogs can change; verify them before committing a campaign.

## Executive summary

Tinker and River solve overlapping but different problems:

- **Tinker** is the better fit when the trained model must remain close to an existing production lineage, needs teacher-forced logprob scoring, and must move quickly between training, evaluation, and serving.
- **River** is the better fit for exploring alternative base models, native reasoning models, and provider-native reinforcement learning, especially when the research question is about the base model rather than immediate product integration.
- **Neither platform should be assumed to provide full-parameter training.** A full-weight campaign generally requires a separate GPU and training stack unless the provider explicitly supports it for the selected model.

The most important decision is not simply “which provider is faster?” It is:

> Does the experiment need production-lineage compatibility, legal-set/logprob scoring, a particular base model, or a full-weight training regime?

Those requirements determine the platform before price or throughput does.

## At-a-glance matrix

| Dimension | Tinker | River |
|---|---|---|
| Primary strength | Production-adjacent LoRA training and iterative evaluation | Alternative-base research and native RL |
| Training style used here | Managed LoRA training | Managed LoRA training |
| Full-weight training | Not part of the current workflow | Not part of the current workflow |
| Adapter-rank flexibility | Higher in our production setup; ranks up to 128 have been used | Platform cap observed at rank 32 |
| Native RL | Yes | Yes |
| Teacher-forced legal-set scoring | `compute_logprobs` available on sampling clients | No equivalent exposed in the current integration |
| Base-model continuity | Strong for the current production lineage | Weak; uses a different model family |
| Checkpoint model | Separate training-state and sampler paths | Durable training/inference checkpoint URIs |
| Throughput profile | Potentially very high, but highly contention-sensitive | Slower in measured SFT runs, more predictable in the recorded probe |
| Main reliability concern | Hung futures and backend/account contention | Dead gRPC channels and session lifecycle |
| Billing visibility | Managed-provider usage model | SDK does not expose a billing endpoint in the current integration |
| Best use | Ship-compatible iteration | Research, RL porting, and model/provider diversification |

## 1. Model catalog and production continuity

### Tinker

Tinker is most valuable when it supports the same base-model lineage used by
the product. The resulting adapter can be trained, sampled, evaluated, and
promoted without changing the model family or the serving policy.

This continuity reduces several sources of ambiguity:

- training and evaluation use the same model family;
- prompts and output formats remain comparable;
- checkpoints can participate in the normal promotion process;
- improvements can reach production without a model migration;
- benchmark results retain their historical meaning.

### River

River exposes a dynamic model catalog and is useful when the research question
is explicitly about a different base model. That can be a major advantage for:

- comparing model priors;
- testing native reasoning models;
- looking for a stronger RL starting point;
- hedging against dependence on one provider;
- exploring capabilities unavailable in the production model family.

The tradeoff is that a checkpoint from a different base model is not a drop-in
replacement for the production model. A strong result may require additional
distillation, serving work, prompt migration, and a new evaluation baseline.

### General rule

Use the platform whose model lineage matches the decision you need to make:

- If the question is **“can we improve the deployed model?”**, favor the
  platform serving that lineage.
- If the question is **“does another base model offer a better starting
  point?”**, a broader catalog such as River may be more appropriate.

## 2. Fine-tuning and adapter capacity

Both platforms can expose a low-rank adaptation workflow in which the base
weights remain frozen and only an adapter is trained.

### Tinker: higher adapter capacity in this workflow

Our production experiments have used LoRA ranks as high as 128. This makes
Tinker a better fit when adapter capacity is itself an experimental variable.

Advantages of the adapter workflow include:

- lower training cost than full-weight updates;
- smaller checkpoints;
- easier iteration and rollback;
- simpler serving and promotion;
- less infrastructure owned by the team.

### River: rank ceiling is a material constraint

In this project, River rejected ranks above 32 across the tested model catalog.
That is a server-side platform limit, not merely a local configuration choice.

A rank ceiling matters when the task has a capacity-sensitive axis. More data
cannot always compensate for an adapter that cannot represent the required
change. Teams should therefore test the rank ceiling before budgeting a large
data-scale run.

### Full-weight training

Neither managed adapter workflow should be treated as equivalent to
full-parameter pretraining or continued pretraining. If the hypothesis is:

> “The model needs to update its internal representation, not merely add a
> task adapter,”

then the relevant option may be a separately managed GPU training stack. That
introduces responsibility for:

- distributed training;
- checkpointing and resume;
- optimizer and learning-rate configuration;
- memory and sequence-length management;
- export and inference compatibility;
- GPU idle-time and failure costs.

## 3. Training objectives and RL

### Supervised fine-tuning

Both platforms can express standard completion-masked SFT:

```text
input  = prompt + completion, shifted for causal prediction
mask   = 0 on prompt tokens, 1 on completion tokens
loss   = computed only on the target completion
```

The exact data representation and shifting conventions differ between SDKs,
so a shared dataset does not imply a shared training computation. A provider
port should verify:

- tokenization;
- causal shift;
- loss reduction (sum versus mean);
- completion masking;
- sequence truncation;
- batch and gradient-accumulation semantics;
- learning-rate and scheduler behavior.

### Reinforcement learning

Both platforms can support policy-gradient-style training with action
logprobs and advantages.

Tinker is the stronger choice when RL must continue directly from an existing
production lineage and use the same sampling/evaluation stack.

River is attractive when RL is being used to probe a different base model.
Its value can come from the base model's initial reward variance: a model that
occasionally succeeds may provide a more useful RL signal than a model that
never completes the task.

However, an RL result on a different base model is not automatically evidence
that the production model's RL lane will work. The base model, token budget,
reasoning behavior, sampler, and reward distribution may all differ.

## 4. Inference, sampling, and logprob scoring

This is one of the largest practical differences.

### Tinker: sampling plus teacher-forced scoring

The current integration exposes `compute_logprobs` on sampling clients. That
supports a policy such as:

1. enumerate candidate actions;
2. append each candidate to the same prompt;
3. teacher-force the candidate completion;
4. sum completion-token logprobs;
5. select the highest-scoring valid action.

This is useful for:

- constrained decoding;
- legal-set argmax;
- reranking;
- reward-model inputs;
- calibration and provider-parity checks;
- deterministic evaluation of candidate actions.

The operation is available on the sampling client, not the training client.
A training checkpoint must first be exposed through an appropriate sampler
path.

### River: generation and rollout sampling, but no equivalent in this integration

River supports text generation and batched sampling, which is sufficient for:

- ordinary inference;
- best-of-N sampling;
- majority vote;
- rollout collection for RL;
- format and completion evaluation.

The current River integration does not expose the same legal-set,
teacher-forced logprob primitive. Therefore, an evaluation based on River
generation is not automatically comparable to an evaluation based on
Tinker legal-set argmax.

### Why this matters beyond chess

Legal-move scoring is one example of a broader class of workloads that need
per-candidate likelihoods:

- constrained tool selection;
- structured output reranking;
- code candidate selection;
- sequence-level verifier loops;
- preference scoring;
- controlled decoding;
- action-space policy evaluation.

If an application needs this capability, confirm that the provider exposes
token-level scores for arbitrary candidate completions. Ordinary text
generation is not enough.

## 5. Reasoning-model behavior

Some River catalog models are reasoning models that emit an internal-looking
thinking block before the final answer. This changes the serving contract:

- output parsers must remove or preserve reasoning deliberately;
- token budgets must include the reasoning trace;
- newline stops can terminate generation before the answer;
- terse prompts may still produce long traces;
- sampled and greedy behavior can change dramatically with budget settings.

This is not inherently a disadvantage. Reasoning models may be useful for
tasks where intermediate analysis is valuable. But they require a different
prompt, parser, budget, and evaluation regime.

Teams should not compare a short-answer model and a reasoning model using only
the same `max_tokens`, stop sequences, or format checks.

## 6. Checkpoints and portability

### Tinker

Tinker uses distinct concepts for:

- training state, used to resume optimization;
- sampler weights, used for inference and evaluation.

These are remote URIs rather than ordinary local files. A robust training
system must record the relevant URI, model identity, adapter rank, data
digest, and recipe alongside each result.

Confusing a training-state URI with a sampler URI can make a checkpoint appear
healthy while leaving it unusable for evaluation.

### River

River exposes durable checkpoint URIs and supports training/inference modes.
The checkpoint can be reopened in a later session through the River client.

This is a comparatively clean model for durable provider-native checkpoints,
but the checkpoint remains tied to the River model and serving interface. A
durable checkpoint is not necessarily a portable model artifact.

### General checkpoint rule

A checkpoint is only operationally useful if the team can answer all of these:

- What base model produced it?
- What adapter or full-weight method was used?
- What tokenizer and prompt format were used?
- Is it a training checkpoint or an inference checkpoint?
- Can the target serving system load it?
- What data digest and recipe produced it?
- Can the experiment resume after a process or workspace failure?

## 7. Throughput and capacity planning

Provider throughput should be measured with the same:

- model;
- sequence lengths;
- batch size;
- number of in-flight requests;
- loss;
- checkpoint cadence;
- data format;
- account and region conditions.

### Tinker

Measured throughput ranged from roughly **33k to 809k examples/hour** on
similar probes. The difference was dominated by backend/account contention and
pipeline conditions.

Tinker therefore has a high upside but a wide planning interval. A long run
should begin with a timed probe and a stop rule:

```text
measure the first 30 minutes
update ETA
stop or migrate if the projected wall time violates the budget
```

### River

The relevant River SFT probe measured approximately **16k examples/hour**.
That was slower than the favorable Tinker result and slower than the measured
Fireworks batch-SFT path.

River may still be the right choice when its model catalog or RL interface is
the reason for the experiment. It is usually not the right choice solely for
throughput.

### General rule

Do not use a provider's best observed throughput as the budget. Use:

```text
conservative sustained throughput
× expected training volume
+ checkpoint/restart overhead
+ evaluation and export time
```

## 8. Reliability and operations

### Tinker failure pattern: indefinitely waiting futures

The main observed Tinker issue was a future that remained blocked after a
transport or backend problem. The correct mitigation is not an unbounded
retry. It is:

- wall-clock timeouts;
- labeled errors;
- generation-aware session recreation;
- bounded retries;
- incremental checkpoints;
- resumable campaign supervisors.

Never put a raw `.result()` call inside an unbounded long-running campaign.

### River failure pattern: poisoned sessions and dead channels

River sessions can retain a dead gRPC channel. Retrying through the same cached
session may repeat the failure forever. The integration therefore needs:

- one-session initialization;
- a lock around first session creation;
- heartbeat handling;
- generation-aware resets;
- channel recreation;
- bounded sampling timeouts;
- controlled retry behavior.

### Shared operational requirements

For either provider, long campaigns should have:

- a durable run-status document;
- incremental checkpoint registration;
- dataset and recipe digests;
- process ownership and resume detection;
- explicit stale-run handling;
- bounded provider calls;
- a cost and wall-time monitor;
- a final teardown check.

Managed training removes GPU administration. It does not remove experiment
operations.

## 9. Cost and billing visibility

The cost comparison is not just price per token.

### Tinker

Tinker is a managed API workflow, so the team avoids:

- GPU provisioning;
- driver setup;
- distributed-training failures;
- SSH and relay management;
- direct idle-GPU burn.

However, contention-induced delays can increase campaign duration and
complicate scheduling.

### River

The current River SDK integration does not expose a billing endpoint. For
planning, the team records:

- token usage;
- wall-clock time;
- model-specific generation length;
- rollout count;
- observed throughput.

Reasoning models can have materially different cost profiles because their
traces consume different numbers of tokens.

### General cost rule

Before a large run, establish:

1. how usage is metered;
2. whether failed or timed-out requests are billable;
3. whether checkpoints and storage cost extra;
4. whether inference and training have separate rates;
5. whether account contention changes cost or only elapsed time;
6. how to stop a run and verify that billing has stopped.

## 10. Decision framework

Choose **Tinker** when most of these are true:

- the target model is already in the Tinker lineage;
- the result must be shippable without a model migration;
- the application needs teacher-forced candidate scoring;
- the existing RL and evaluation code is Tinker-based;
- adapter rank above 32 may matter;
- rapid checkpoint-to-benchmark iteration is important.

Choose **River** when most of these are true:

- the research question is about a different base model;
- native reasoning behavior is part of the hypothesis;
- provider-native RL is the main objective;
- initial reward variance matters more than immediate shipping;
- the team accepts a different serving and evaluation contract;
- a rank-32 adapter is sufficient for the task.

Choose a **separate GPU/full-weight stack** when:

- the hypothesis specifically concerns full-parameter training;
- adapter capacity is suspected to be the bottleneck;
- the provider does not expose the required full-weight workflow;
- the team can own distributed-training and checkpoint operations;
- the budget includes idle time, failures, export, and inference validation.

## 11. Recommended evaluation protocol for cross-provider comparisons

To compare providers fairly:

1. Freeze the base-model identity where possible.
2. Freeze the tokenizer and prompt template.
3. Use the same data digest and train/validation split.
4. Match the effective batch, token budget, optimizer, and learning-rate
   schedule.
5. Match checkpoint selection rules.
6. Evaluate through the same serving policy.
7. Use the same sampling temperature, stop rules, fallback accounting, and
   token budget.
8. Test candidate logprob ranking separately from sampled generation.
9. Run enough games or examples to estimate the within-instrument error bar.
10. Record provider outages, retries, contention, and wall time.
11. Do not attribute a difference to the training method until serving and
    evaluation instruments are aligned.

This distinction is essential: a provider comparison can accidentally compare
different models, training recipes, decoders, fallback rules, and benchmarks
at the same time.

## Bottom line

Tinker and River should not be treated as interchangeable cloud versions of
the same trainer.

- **Tinker is the production-lineage platform:** stronger continuity, higher
  adapter capacity in this workflow, and the candidate-scoring primitive needed
  by constrained policies.
- **River is the alternative-model/RL platform:** broader research value when
  the base model or native RL interface is the hypothesis, but with a lower
  adapter ceiling, slower measured SFT, and a different serving contract.
- **Full-weight training is a separate category:** neither managed adapter
  workflow should be used as a proxy for a full-parameter experiment.

The right choice follows from the experiment’s decision boundary, not from a
generic provider ranking.