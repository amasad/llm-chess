# Qwen 3.8-27B supported-interface diagnostic

## Status: smoke complete — stop before batch

The separately approved three-position smoke ran on 2026-09-05. It stopped at
the frozen inspection gate because template-correct generation and legal-set
move quality were weak. **The 120-position batch, games, training, endpoint
activation, registration, promotion, and production changes did not run.**
This remains a new, independently named diagnostic, not a revision of the
[historical raw-interface audit](QWEN38_BASE_AUDIT.md).

The public pinned upstream revision was fetched on 2026-09-05. A read-only Lambda
inventory/status check reported GH200 capacity at **$2.29/hour**, no instances,
and **$0/hour burn**. Capacity is a snapshot, not a reservation. The old GPU and
its model files are gone; a new approximately **55.56 GB** weight download is
required. The later smoke created one temporary GH200 and then API-terminated
it. Fresh provider status after termination reported no instances and
**$0/hour burn**.

Machine-readable source and preflight: [`qwen38_native/`](qwen38_native/).

## Smoke result and verdict

The exact frozen schedule produced 21/21 records (three positions × seven
conditions). Full evidence is in
`qwen38_native/smoke/` (not bundled) and the machine verdict is
`smoke_result.json` (not bundled).

| Condition | Committed / usable | Budget behavior | Move quality |
|---|---:|---:|---:|
| Raw terse greedy | 0/3 | newline stop on all three | unscored |
| Raw custom-CoT greedy | 1/3 | 2/3 reached 1,024 tokens | sole usable move was best |
| Native direct greedy | 1/3 | **2/3 reached 128 tokens** | sole usable move was best |
| Native direct sampled | 1/3 | **2/3 reached 128 tokens** | sole usable move was best |
| Native thinking greedy | **0/3** | EOS without a committed final move | unscored |
| Native thinking sampled | **0/3** | **2/3 reached 4,096 tokens** | unscored |
| Native legal-set argmax | 3/3 constrained selections | no generation limit | mean 383cp, median 491cp regret; 2/3 severe blunders |

The one committed move in the raw-CoT and both native-direct arms was `e2e4`
from the normal starting position. On the middlegame and endgame positions,
native direct wrote analysis until its limit instead of obeying the requested
final-answer form. Native thinking never closed a valid thinking/final-answer
boundary. The pinned native EOS IDs did stop generation when emitted; this is
not a newline-stopping artifact.

**Narrow verdict:** the historical raw failure does not by itself establish a
general model-capability failure, but the supported upstream interface does not
rescue this bounded chess protocol. Native direct independently hits the
prespecified 2/3 length-limit stop, native thinking has 0/3 committed moves, and
constrained legal-set scoring is weak on two nontrivial positions. A
three-position smoke is not a population estimate, but it is enough to reject
the planned expensive diagnostic under its frozen cost/quality gates. No batch
approval is sought, and no complete-game run is justified.

The smoke used 17,577 generated completion tokens and 1,836 generated prompt
tokens. Legal scoring separately consumed 6,835 repeated prompt tokens and 841
forced candidate tokens. Model calls totaled 1,332.3 seconds. From launch
through confirmed teardown the instance existed for about 1,939 seconds, an
estimated **$1.24 compute** at $2.29/hour, below the approved $12 all-in cap;
there was no token tariff or paid judge.

Two environment checks failed before any model call (old Pillow, then old
Jinja2 on the guest image). Both failures are retained in `failures.jsonl`;
their minimum versions are now explicit in the isolated setup script.

## Exact upstream identity and the missing interface evidence

- Model: `Qwen/Qwen3.8-27B`, upstream **post-trained**, untouched by this project.
- HF revision: `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- BF16, no quantization, adapters, model substitutions, or model registration.
- Transformers source: `2e97985096c1952ef4ab6218148e425f212eaab6`.
- The old verification function still verifies the original manifest's own
  digest and all 24 files, including all 18 weight shards, before model loading.
- The new supplemental manifest verifies **README, standalone
  `chat_template.jinja`, and `generation_config.json`**. These were not part of
  the original 24-file proof. Their bytes are verified against the pinned
  revision's Git blob IDs and separately pinned SHA256 digests.
- The loaded tokenizer must be `Qwen2Tokenizer`, vocabulary 248,044, and its
  actual chat template must equal the pinned standalone template.

The pinned [upstream model card](qwen38_native/upstream/README.md) documents
thinking on by default, `enable_thinking=False` for direct answers, and
`reasoning_effort=low|medium|xhigh`. Native generation uses the documented
template and **both EOS IDs `[248046, 248044]`**, never the raw newline stop.
The direct-answer template itself supplies an empty thinking block; the
thinking template opens one. A move inside unfinished thinking is not a
committed answer.

## Frozen conditions

All conditions get the same position. Native prompts supply FEN and available
authentic move history, ask for `<move>uci</move>` as the final answer, and
supply neither Stockfish labels nor an enumerated legal list.

| Condition | Generation / extraction | Budget and stop |
|---|---|---|
| Raw terse greedy | Original project prompt, no template | 8 tokens, first newline |
| Raw custom-CoT greedy | Original project reasoning prompt, no template | 1,024 tokens, `</move>` |
| Native direct greedy | Supported non-thinking template | 128 tokens, native EOS |
| Native direct sampled | Same; T=0.7, p=0.8, k=20, additive presence penalty=1.5 | 128 tokens, native EOS |
| Native thinking greedy | Supported template, low effort | 4,096 tokens, native EOS |
| Native thinking sampled | Same; T=1.0, p=0.95, k=20, presence penalty=0 | 4,096 tokens, native EOS |
| Native legal-set argmax | Teacher-forced direct-answer suffix for **every legal move** | Sum all suffix logprobs, including final EOS; microbatches ≤2 |

Greedy controls use no presence penalty. Sampling uses repetition penalty 1
and min-p 0. No response retries, parser recovery, rescue, finishing guards,
opening variation, or fallback moves are permitted. Legal-set scoring is
**harness-assisted legality by construction**, not unassisted generation or
parity with the shipped serving policy. Full candidate vectors are retained.
Teacher-forced tokens are accounted separately from generated tokens.

The historical sampled raw arms remain archived, not overwritten or passed
off as newly matched measurements. The new raw greedy controls isolate the
template difference without paying to repeat every historical arm.

**Scope limit:** low effort and a 4,096-token ceiling intentionally bound this
diagnostic. They are not the upstream maximum reasoning configuration. If
native thinking exhausts that ceiling, the result is budget-limited—not proof
that supported native thinking or the model in general cannot play chess.

## Pack, metrics, and decision schedule

The frozen target is **120 positions: 20 of each color × opening, middlegame,
endgame**. Source hashes, legal-set CP labels, phase boundaries, authentic
history where available, and source limitations live in `pack.json` and
`pack_manifest.json`. The whole files and inference source files are bound by
`bundle.json`; an approval binds that bundle's SHA256. This is a phase/color
balanced diagnostic, not an unbiased sample of human games or an Elo instrument.

The realized pack is exactly balanced and carries **3,428 complete depth-12
legal-move CP labels**. Its source is the original 200-row `r1z2_evalpack_v1`,
retrieved from Object Storage and verified against SHA256
`0a8ba2b63d3ee5add119dfd199d48a99259073360a866b8c9ee65cd31d5832e6`.
No new Stockfish labeling was needed. That source has **no move histories or
source-game IDs**; the diagnostic therefore uses FEN-only positions rather than
fabricating history or pretending game-disjoint uncertainty is available.
The frozen pack SHA256 is
`c2674baeff9eb30c29fce105559cc12082b8d038b5a311891618b308f16d051e`.

1. **Smoke only:** three predetermined positions, one per phase with both colors
   represented, all seven conditions. Retain and inspect every prompt, token ID,
   output, final-answer boundary, stopping reason, legal candidate vector,
   token count, and latency. No automatic batch continuation.
2. **Interface gate:** confirm native template and EOS fidelity, correct
   thinking/final separation, candidate suffix/prefix alignment, and honest
   length-limit accounting. If at least two of three completions in a native
   arm hit its length limit, stop that design as budget-limited. Do not optimize
   the prompt on this pack and quietly reuse its results.
3. **Cost gate:** use measured smoke timing to reforecast the full screen,
   including download, setup, verification, scoring, evidence export, teardown,
   earlier spend, and a safety margin. Obtain separate batch approval. An
   infeasible bound is a cost stop, not a capability verdict.
4. **Static screen:** run all frozen positions per condition. Report committed
   moves, unassisted legal rate or constrained-selection rate (never merged),
   quality denominator and excluded failures, mean/median CP regret, best-move,
   ≥100cp blunder and ≥300cp severe-blunder rates, token totals, length-limit
   frequency, mean/p95 latency, and color/phase counts. Include transcripts and
   full candidate scores; no numeric result for an unrun arm.
5. **Conditional games:** not currently authorized or run. Only a complete arm
   with ≥114/120 usable moves, mean regret ≤150cp, median ≤50cp, severe blunders
   ≤10%, length limits ≤10%, and p95 latency ≤30s can be considered. Freeze a
   separate small paired-opening/color, strict-no-fallback game protocol and
   its all-in cost before execution. Reuse the existing game/bench instrument,
   but do not call its shipped-policy results equivalent to these conditions.
   Such a small confirmation can reject a poor policy, not establish Elo.

Better formatting alone never authorizes games, SFT, RL, or a larger campaign.
All frozen quantitative thresholds are pragmatic rejection screens, not
confidence intervals or statistically demonstrated superiority.

## Resource and cost preflight

The reproducible calculation is `qwen38_native_prepare.estimate`. It deliberately
does not assume that every new native answer will be as short as the raw ones.

- The **smoke-only approval was $12 all-in**, with a four-hour absolute guest TTL.
  At the observed price, four hours costs at most **$9.16 compute**, with **$2**
  reserved for non-compute overhead. This is a cap, not a claim that all four
  hours will be used.
- Smoke maximum: **18 generation calls plus three legal-set scoring positions**,
  at most **28,440 generated tokens**. It includes a fresh model download,
  setup/load/hash verification, scoring, transcript export, and termination.
- Provisional full static ceiling: **1,166,040 generated tokens**, before
  counting repeated prompts in legal-set scoring. Assuming 10 decoded tokens/s,
  0.5 seconds per candidate, setup/export allowances and a 25% margin gives
  approximately **48 hours / $111 all-in**. These are conservative assumptions,
  not measured native performance. This does **not** fit one 24-hour maximum
  Lambda lifetime and is **not approved or launchable**.
- Legal-set accounting includes each repeated prompt plus the forced suffix,
  not just one short UCI string per position. Label cost is zero incremental:
  prepared local/cached Stockfish labels, not a paid LLM judge.
- Games and a second rental/download were excluded and did not run.
- If price, availability, download time, or ancillary charges make the approved
  all-in bound infeasible, do not launch; report the changed estimate first.

## Run ownership and teardown requirements

The offline runner cannot create cloud resources. The ephemeral approval and
resource receipts were supplied only to the owned guest after human approval;
they are not shipped as reusable authorization.

The smoke followed these controls:

1. Recheck the exact revision and current GH200 quote. Rent through the existing
   `lambda_lab` single-instance, no-launch-retry path with mandatory TTL; no
   fleet override. Preserve the launch response, instance ID, start time, and
   original absolute deadline.
2. Use one unique `qwen38-native-<run>` root for the model, HF cache, runtime,
   transcripts, status, and receipts. Do **not** run the historical setup with
   its shared default directories/cache. Install the pinned Transformers source
   only on the owned guest, never alter the workspace's environment to load
   this model.
3. Verify the on-box self-termination service is actually armed and retain its
   evidence. Lambda's TTL helper is guest-side; it is not a control-plane
   guarantee. A separate controller must remain available to terminate by API
   if the guest wedges. Failure to establish these controls blocks inference.
4. The runner requires approval, bundle, and resource receipts, takes an
   exclusive lease, and preserves completed call records for resume. A
   restarted process must inherit the same original deadline and accounting;
   it may not create a fresh lifetime or overwrite an earlier transcript.
   Approval JSON is a **trusted operator's recorded handoff**, not independent
   authentication of a chat approval or a signed cloud receipt. The operator
   must first match an explicit human approval to this exact stage/cap and
   verify live provider/TTL evidence. The runner cannot grant that permission.
   Its `conservative_projection_hours` describes the remaining inference and
   export time after setup (see `conservative_inference_export_hours` in the
   preflight), not an opportunity to restart the original lifetime.
5. Stop on budget/deadline, weak complete-screen quality, repeated truncation,
   or any identity/protocol failure. Export evidence while reserving time to
   terminate. Do not leave a guest billing while waiting for a user response.
6. API-terminate the **owned instance ID** and retain a fresh provider status
   response proving it is gone. Never use OS shutdown as teardown evidence.
   Publish actual elapsed compute estimate, token accounting, any failures or
   omitted phases, and teardown proof. If teardown is not verified, report it
   as unresolved—never reuse the historical zero-burn receipt as fresh proof.

## Reproduce the offline preparation (no model calls)

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_native_prepare
PYTHONPATH=chess-trainer python -m pytest \
  chess-trainer/tests/test_qwen38_native*.py
```

The paid runner's `--help` documents the receipt/approval inputs. Supplying them
remains an operator action **only after matching human spending approval**.
`preflight.json` retains its initial `AWAITING_SEPARATE_SPENDING_APPROVAL`
status because it is the immutable pre-execution object bound by the approval;
the post-execution state is recorded separately in `smoke_result.json`.