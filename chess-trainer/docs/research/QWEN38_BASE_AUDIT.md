# Qwen 3.8-27B exact-checkpoint chess audit (2026-08-17)

## Decision

**NO-GO for a larger-base or RL follow-up on this exact checkpoint under the
project's raw terse and custom-CoT interfaces.**

The exact Hugging Face checkpoint was available and all runtime capability
smokes passed, but the measured chess result did not clear the evidence bar:

- terse greedy and sampled generation were both **0/50 legal**;
- custom CoT reached only **6/50 legal greedy** and **11/50 legal sampled**;
- all four strict game arms completed **0/2 games**;
- teacher-forced legal-set scoring worked, but that is a separate
  harness-assisted capability smoke—not unassisted greedy behavior and not a
  shipped always-score parity result.

This is sufficient evidence for a no-go, not merely an inconclusive result.
The sampled CoT traces are interesting and often grounded, but 22% position
legality and 0% game completion are too far below a useful starting point for
funding training.

## Terminology: exact and untouched here, but upstream post-trained

Task shorthand called this a "base" audit. The model card for
`Qwen/Qwen3.8-27B` explicitly says the repository contains a **post-trained
model**. The accurate description of this run is:

> the exact, untouched upstream Hugging Face checkpoint, with no project SFT,
> RL, LoRA, adapter, quantization, checkpoint registration, or promotion.

No earlier Qwen checkpoint, FP8 variant, instruction alias, or nearby model was
substituted.

## Exact-model and capability gate

| check | result |
|---|---|
| exact repository | `Qwen/Qwen3.8-27B` |
| pinned HF revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| provider | public Hugging Face snapshot, self-hosted on a temporary Lambda Labs GH200 |
| model class | `Qwen3_5ForConditionalGeneration` |
| tokenizer | `Qwen2Tokenizer`, vocabulary 248,044 |
| weights | 27,356,728,560 parameters; BF16; 18 shards; 55,563,006,776 bytes |
| exact-file verification | all 18 weight shards plus config/index/tokenizer files matched the pinned HF revision |
| Transformers | `5.16.0.dev0`, installed from commit `2e97985096c1952ef4ab6218148e425f212eaab6` |
| raw generation smoke | **passed** (runtime path worked; the one-token terse output was not legal) |
| teacher-forced scoring smoke | **passed** on 2 positions / all 53 legal moves |

The historical availability snapshot for Tinker, River, Fireworks, and
Hugging Face is in `qwen38_base_availability.json`; its pending-stage language
is superseded by this completed report. Byte-level local-vs-HF verification is
in `qwen38_hf_provenance.json`.

## Protocol

- **Prompting:** the project's raw `chess_core.render_prompt` output, with no
  chat template and no perception block.
- **Interfaces:** terse raw UCI and custom reasoning ending in
  `<move>uci</move>`.
- **Decode arms:** unassisted greedy and sampled (`temperature=0.8`,
  `top_p=0.95`, `top_k=20`).
- **Budgets/stops:** terse 8 tokens / first newline; CoT 1,024 tokens /
  `</move>`. Stop-string matching was verified against the exact tokenizer,
  including its fused `"\n\n"` token.
- **Positions:** 50 evenly spaced deterministic rows from the same frozen
  200-row `r1z2_evalpack_v1`, SHA256
  `0a8ba2b63d3ee5add119dfd199d48a99259073360a866b8c9ee65cd31d5832e6`.
- **Move labels:** the pack's cached depth-12 values.
- **Games:** 2 per arm, alternating color, Stockfish skill 0 at depth 4,
  80-ply cap.
- **Fallback policy:** none. In the corrected game pass, even a legal move
  recovered from malformed CoT text was a forfeit. The canonical transcript
  excludes 31 records from an earlier game attempt that incorrectly allowed
  parser recovery.
- **Seed:** 380027.

## Frozen-position results

Move-quality columns are conditional on legal outputs only. This denominator
is only 6 for CoT greedy and 11 for CoT sampled, so the quality values describe
the rare usable answers—not the full arm.

| metric | terse greedy | terse sampled | CoT greedy | CoT sampled |
|---|---:|---:|---:|---:|
| legal | 0/50 (0%) | 0/50 (0%) | 6/50 (12%) | 11/50 (22%) |
| strict format | 0% | 0% | 12% | 26% |
| median regret, legal only | — | — | 34 cp | 14 cp |
| mean regret, legal only | — | — | 205 cp | 966 cp |
| best / top-3, legal only | — | — | 33% / 33% | 45% / 45% |
| blunder / severe, legal only | — | — | 17% / 17% | 18% / 18% |
| grounded claims | — | — | 607/700 (86.7%) | 573/662 (86.6%) |
| avg output tokens | 1 | 1 | 980 | 875 |
| median output tokens | 1 | 1 | 1,024 | 1,024 |
| avg latency / position | 0.35 s | 0.35 s | 87.7 s | 79.8 s |

The sampled CoT mean regret is dominated by a few huge outliers; its 14 cp
median is more descriptive, but it applies to only 11 legal outputs. Treating
the other 39 outputs as failures makes the arm unusable regardless of that
legal-only median.

## Strict game completion

| arm | completed | match score | avg survival | median forfeit ply |
|---|---:|---:|---:|---:|
| terse greedy | 0/2 | 0.0 | 0.5 plies | 1.5 |
| terse sampled | 0/2 | 0.0 | 0.5 plies | 1.5 |
| CoT greedy | 0/2 | 0.0 | 8.5 plies | 9.5 |
| CoT sampled | 0/2 | 0.0 | 6.5 plies | 7.5 |

All eight games ended in an illegal-or-unparseable forfeit. No random legal
move, parser-recovered move, or rescue move was played.

## Failure patterns

1. **Terse exits before answering.** Every one of the 100 measured terse
   position calls produced exactly the fused one-token string `"\n\n"`. The
   first-newline stop correctly ended generation, leaving no move to parse.
2. **CoT usually spends the full budget without committing.** Greedy had 43
   malformed/no-move completions and a 1,024-token median; sampled had 37
   malformed/no-move completions and the same median. Typical failures
   reconstructed the board at length, then ended mid-analysis.
3. **Grounded prose is not a playable policy.** About 86.6% of recognized
   piece-square claims were grounded, yet position legality stayed at 12–22%
   and every game forfeited.
4. **The model can occasionally use the interface.** One valid greedy example
   ended `<move>g8f6</move>`. A sampled failure ended
   `<move>e4e5</move>` even though that move was illegal in the supplied FEN.
5. **Sampling helps format, not enough to justify training.** Sampled CoT
   improved strict format from 12% to 26% and legality from 12% to 22%, but it
   still completed no game and had extreme legal-move quality outliers.

Every prompt, raw completion, token ID list, decode configuration, parse
outcome, and corrected game call is retained in
`qwen38_hf_transcripts.jsonl`.

## Teacher-forced legal-set scoring: capability only

The local Transformers path successfully scored every legal terse completion
on two frozen positions:

- 32 legal moves scored in 1.05 s; argmax `h5g4`;
- 21 legal moves scored in 0.74 s; argmax `h4g2`.

Because candidates were enumerated by the harness, the selected argmax was
legal by construction. These two calls prove the scoring interface is
available. They do **not** measure raw greedy behavior, do not establish move
quality at benchmark scale, and do not claim parity with the shipped
always-score policy.

## Tokens, latency, and cost

The canonical accounting covers the capability smoke, 200 matched position
calls, and the corrected strict game calls:

- 223 model calls;
- 26,681 prompt tokens;
- 99,600 completion tokens;
- 126,281 total tokens.

The temporary `gpu_1x_gh200` cost $2.29/hour. It was active for an estimated
3.788 hours, including setup, two discarded smoke/measurement attempts, the
final position run, and the strict game rerun: **about $8.68** (runtime
estimate, not an invoice), below the six-hour $13.74 safety ceiling.

The instance was explicitly terminated after artifact retrieval. Lambda status
then reported no instances and **$0/hour burn**. The retained provider-status
record is `qwen38_lambda_teardown.json`.

## Context from prior base audits

For context only—not an apples-to-apples comparison—the earlier River
`Qwen/Qwen3.6-35B-A3B-FP8` audit reported 75% terse and 50% custom-CoT
position legality, but still 0% completion. The older untrained Qwen3-8B
native-thinking audit reported 0% legality. This exact Qwen 3.8 checkpoint
lands between those CoT legality outcomes but uniquely fails the raw terse
interface at 0%.

Differences in model family, provider, position sample, and decoding prevent an
Elo or parity claim from those contextual numbers.

## Recommendation

**No-go. Do not fund SFT, RL, or a larger-base follow-up from this result.**

The only positive signal—grounded sampled-CoT prose—is overwhelmed by format
failure, long 1,024-token traces, 12–22% position legality, and 0% strict game
completion. Revisit only if a future exact checkpoint materially changes raw
interface behavior or if a separate task intentionally evaluates
chat-template/native-thinking behavior; neither is evidence for this task's
project prompt interfaces.

No checkpoint was created or promoted, and the shipped engine/web app were not
changed.

## Artifacts and reproduction

- `qwen38_hf_results.json` — canonical machine-readable result and decision.
- `qwen38_hf_transcripts.jsonl` — canonical raw transcripts.
- `qwen38_hf_token_usage.json` — exact tokenizer accounting by arm/phase.
- `qwen38_hf_provenance.json` — pinned-revision file verification.
- `qwen38_base_availability.json` — provider catalog snapshot.
- `qwen38_hf_position_segment_*` — retained position/smoke source result and
  transcript.
- `qwen38_hf_strict_games_segment_*` — retained corrected strict-game source
  result and transcript.
- `qwen38_lambda_teardown.json` — normalized teardown summary.
- `qwen38_lambda_teardown_raw.json` — retained Lambda-helper termination and
  post-status responses, hash-linked from the summary and canonical result.

The evaluator pins the manifest's own SHA256 in code, then streams and verifies
all 24 local snapshot files before model loading. The exact Transformers source
commit is also checked from its installed `direct_url.json`.

Inference harness:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_hf_eval \
  --model-dir ./models/Qwen3.8-27B \
  --provenance-manifest ./qwen38-work/qwen38_hf_provenance.json \
  --pack ./r1z2_evalpack_v1.jsonl \
  --output-dir ./qwen38-output \
  --stockfish /usr/games/stockfish \
  --positions 50 --games-per-arm 2 --max-plies 80 --seed 380027
```

Canonical finalization:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_finalize \
  --position-results chess-trainer/docs/research/qwen38_hf_position_segment_results.json \
  --position-transcripts chess-trainer/docs/research/qwen38_hf_position_segment_transcripts.jsonl \
  --strict-games-results chess-trainer/docs/research/qwen38_hf_strict_games_segment_results.json \
  --strict-games-transcripts chess-trainer/docs/research/qwen38_hf_strict_games_segment_transcripts.jsonl \
  --token-usage chess-trainer/docs/research/qwen38_hf_token_usage.json \
  --provenance chess-trainer/docs/research/qwen38_hf_provenance.json \
  --teardown chess-trainer/docs/research/qwen38_lambda_teardown.json \
  --output-dir chess-trainer/docs/research
```

The test suite regenerates the canonical JSON and transcript in a temporary
directory and requires byte-for-byte equality with the published artifacts.

The temporary GPU and its model directory no longer exist. Reproduction
requires a new exact-revision download using
`gpu_box/qwen38_hf_setup.sh`.