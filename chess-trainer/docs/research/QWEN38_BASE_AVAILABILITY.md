# Qwen 3.8-27B base audit — availability stop (2026-08-17)

## Decision

**Availability gate passed; bounded smoke is next.** This audit requires the untouched base identifier `Qwen/Qwen3.8-27B`.
At `2026-08-17T21:12:21+00:00`, the exact identifier was listed by: huggingface_lambda. This record is only the catalog stage: no tokenizer, generation, scoring, games, or paid inference has run yet.

> **Historical catalog snapshot.** The completed tokenizer, generation, scoring, position, and game audit in `QWEN38_BASE_AUDIT.md` supersedes the pending-stage language below.


This is an **untouched exact-checkpoint / no-project-training** decision record.
The upstream Hugging Face card describes this repository as post-trained; this
project did not fine-tune it. This catalog-only snapshot did not create a
deployment or session-backed inference resource, register a checkpoint, change
the shipped engine, or promote anything.

## Exact-model gate

| provider | exact `Qwen/Qwen3.8-27B` | catalog entries | nearby entries rejected |
|---|---|---:|---|
| tinker | absent | 30 | `Qwen/Qwen3.6-27B` |
| river | absent | 11 | `Qwen/Qwen3.6-27B-FP8`, `Qwen/Qwen3.8-27B-FP8` |
| fireworks | absent | 24 | `accounts/fireworks/models/qwen3p8-2p4t-a95b`, `accounts/fireworks/models/qwen3p8-max` |
| huggingface_lambda | exact match | 1 | none |

Any nearby entries in the table remain rejected context. Only the provider(s) with the byte-for-byte target ID may advance to smoke.

## Smoke and benchmark status

| stage | status | reason |
|---|---|---|
| exact catalog identity | **passed** | exact byte-for-byte match on huggingface_lambda |
| target tokenizer | pending smoke | exact provider model catalog-listed |
| target generation | pending smoke | exact provider model catalog-listed |
| target scoring | pending smoke | exact provider model catalog-listed |
| matched terse/CoT positions | not run | pending successful bounded target smoke |
| greedy/sampled games | not run | pending successful bounded target smoke |
| quality, groundedness, tokens, latency | not measured | target inference has not run |

Generic provider scoring capability was inspected, but a catalog listing is not
evidence about the target's actual tokenizer, generation, latency, or scoring
behavior. Tinker and Fireworks have teacher-forced/echo logprob paths that can
score a full legal move set. The current River adapter exposes sampled token
logprobs but no teacher-forced all-legal scoring path; the bounded smoke must
record the target-specific capability outcome before any parity claim.

## Recommendation

Run the bounded target tokenizer, generation, and scoring smoke on the listed exact provider before starting the matched terse/CoT audit. Do not infer any chess capability or serving parity from catalog availability alone.

Machine-readable evidence (including the complete returned model-ID lists):
`qwen38_base_availability.json`.

## Reproduce

```bash
cd /home/runner/workspace
PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_base_audit
```
