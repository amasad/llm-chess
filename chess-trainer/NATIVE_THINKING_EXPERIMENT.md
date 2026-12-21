# Native Qwen3 thinking vs. our custom reasoning

**Question.** The base model, `Qwen/Qwen3-8B`, is a *hybrid reasoning* model:
driven through its instruct chat template it can emit a native
`<think>…</think>` trace before answering. Our whole pipeline ignores that — it
drives Qwen3 as a raw base-completion model (plain-text prompts, no chat
template, no special tokens), and the CoT experiments hand-rolled their own
reason-then-`<move>` format. Before investing more in the custom CoT, is the
model's *native* thinking mode simply better? If so, adopting it would let us
stop maintaining the bespoke reasoning format.

**Answer (short): no. Chess reasoning must be taught, not borrowed.** Native
thinking on the untrained base reasons fluently but is completely ungrounded —
it misreads the board and, on real positions, never even commits a legal move —
at ~200× the token cost. Keep the custom pipeline.

---

## How it was measured

A three-arm head-to-head on **identical, seeded positions** and one greedy
(temperature 0) budget (`chess_trainer/native_eval.py`):

- **terse baseline** — the trained terse checkpoint (`v2_rl_sampler`), the way
  the app plays: read position → one UCI move.
- **native thinking** — the *untrained base model* driven through Qwen3's chat
  template with `enable_thinking=True` (new `config.native_thinking` path:
  correct `<|im_start|>`/`<|im_end|>` special tokens, `<|im_end|>` stop, final
  move extracted from the post-`</think>` answer). This is reasoning *borrowed*
  from Qwen3's general training — never taught chess.
- **custom CoT** — our reason-then-`<move>` checkpoint (`cot_rl_sampler`),
  reasoning we *taught* with grounded SFT + a reason-aware RL reward.

Metrics: the trustworthy strength signal (greedy full-game **completion rate +
forfeit ply** vs Stockfish skill 0), move **centipawn loss**, **illegal-move
rate**, and **tokens/latency per move**. Run was 4 completion games + 8 move-quality positions per arm — small (native is slow), enough to separate the arms by an order of magnitude.

## Results

A fourth arm was added later to answer a follow-up question -- the custom CoT
lineage distilled from a **frontier model (gpt-5.6)** rather than from Stockfish
(`cotf_rl_sampler`; see `cot_frontier_pipeline.py`). The two trained CoT arms were
re-measured at 20 move-quality positions to de-noise their legality gap; the
extreme terse/native arms stayed at 8 (their 88% / 0% are stable at any n).

| metric | terse baseline | native thinking (base) | custom CoT (SF-distilled) | custom CoT (gpt-5.6-distilled) |
|---|---:|---:|---:|---:|
| completion rate | 0% | 0% | 0% | 0% |
| avg game plies | 24 | **2** | 20 | 6 |
| median forfeit ply | 20 | **2** | 20 | 6 |
| move legal rate | 88% | **0%** | 80% | 35% |
| illegal-move rate | 12% | **100%** | 20% | 65% |
| avg cp loss, legal moves (lower=better) | 234 | n/a¹ | 513 | 507 |
| avg completion tokens | 5.0 | **1024.0**² | 14.7 | 227.1 |
| avg sec / move | 1.15 | **7.93** | 1.18 | 3.05 |
| move-quality positions (n) | 8 | 8 | 20 | 20 |

¹ No legal moves to score. ² Hit the 1024-token budget on **every** call.

## The key read

Native thinking **reasons fluently while playing illegal moves** — the failure
mode we predicted. The traces are articulate but *ungrounded*: they spend the
whole budget re-parsing the FEN, arguing about which piece sits on which square,
and never converge. Sample (start of a mid-game completion):

> `<think>` Okay, let's try to figure out the best move here… The FEN is
> `rn1qkb1r/…` So it's White's turn… Fourth rank: `3p3p`… Wait, let me parse
> `3p3p`… *(continues until truncated)*

Consequences:

- **0% legal on mid-game positions.** Every native completion hit the token
  budget without emitting a clean answer; recovered tokens were board-misreads
  (illegal).
- **Forfeits almost immediately** in real games (median forfeit ply **2** vs 20
  for terse) — it can play the book opening move from the start position but
  falls apart the moment it must read an actual mid-game board.
- **~200× the token cost** (1024 vs 5 tokens/move) and ~7× the latency — exactly
  the cost the app and training were tuned to remove.

### It is not a token-budget artifact

Because avg tokens pinned at exactly 1024 (every trace truncated), I re-ran the
8 move-quality positions at a **2048**-token budget. Result: **0% legal, 0% of
traces even closed `</think>`**. Doubling the budget only burns more tokens; the
base model is fundamentally unbounded and ungrounded on real positions. This
matches the earlier CoT finding that the base Qwen3 *reasons but misreads the
board and loops without committing a move* — grounding is the thing that had to
be trained in.

For contrast, our taught arms stay on the board: the terse baseline is 88% legal
and survives ~24 plies for 5 tokens/move; the custom CoT is 75% legal for ~15
tokens/move (it has partially collapsed its reasoning to a bare move+tag under
RL — a known, separate issue). Neither *completes* full games yet against skill
0 (completion rate 0% across the board — the standing "finish whole games"
problem), but both are an order of magnitude closer than borrowed reasoning.

## Distillation source: reasoning quality vs. legality

The two trained CoT arms make a second point clear. The **gpt-5.6-distilled** arm
produces genuinely *causal, strong* chess prose -- real variation trees with
evaluations, e.g. *"5.d4! drives the g4-knight back and gains central space; the
tempting 5.e5? fails to 5...dxe5 6.dxe5 Qxg4"* -- whereas the **Stockfish-distilled**
arm has collapsed under RL to a bare move + `<move>` tag (~15 tokens, almost no
prose). So distillation source clearly drives *reasoning quality*.

But it does **not** buy legality -- the metric that actually gates play. The
gpt-5.6 arm is only **35% legal** (vs 80% for the Stockfish arm and 88% terse) and
forfeits at median ply **6** (vs 20), at ~15× the tokens. Its rich reasoning
explores lines correctly, yet the move it finally commits is often illegal for the
*actual* board: at inference it is not handed the legal-move list it had during
frontier data generation, and RL did not fully close that grounding gap. The
reason-aware reward succeeded at its narrow job -- it preserved the reasoning
instead of erasing it -- but preserved reasoning ≠ legal play.

Takeaway: **reasoning quality and move legality are separate axes.** Borrowing a
smarter teacher raises the first and not the second; legality has to be trained in
directly, and remains the binding constraint for all reasoning arms.

## Recommendation

**Keep the custom pipeline; do not migrate to native thinking.** The cost
tradeoff is not close:

- **Strength/legality:** native 0% legal and forfeits at ply 2, vs 88% (terse) /
  75% (custom CoT) and survival to ply ~20+. Borrowed general reasoning does not
  track a chessboard.
- **Cost:** native is ~200× the tokens and ~7× the latency per move — the
  opposite of what the app/training were optimized for.
- **A "hybrid" (native template + our training) is not worth it now.** Native
  thinking's value would be its *reasoning*, but that reasoning is only useful
  once grounded, and grounding is exactly what our SFT already provides. Adopting
  the chat template would mean re-teaching board tracking *and* paying the long-trace
  tax, for no demonstrated gain over the custom format. If a future effort wants
  Qwen3's thinking style, the prerequisite is grounded SFT through the chat
  template (bounded trace length, board-accurate) — a full-pipeline migration
  that this experiment does **not** justify starting.

The verifiable claim stands: **chess reasoning must be taught, not borrowed.**

## What shipped (all config-gated, default off, reversible)

- `config.native_thinking` / `config.native_thinking_max_tokens` — off by default.
- `chess_core.render_native_prompt` / `render_native_user_content` /
  `parse_native_move` / `NATIVE_STOP_SEQUENCES` — the chat-template render + the
  post-`</think>` move extractor.
- `tinker_io.make_sampling_params(..., native=…)` — native token budget + stop.
- `evaluate.model_move` — dispatches to the native path when the flag is on, so
  every benchmark/eval reuses one move policy.
- `native_eval.py` — the chunkable three-arm harness (one arm per run, results in
  `artifacts/native_eval_results.json`, `NATIVE_EVAL_ARM=report` to print).
- `tests/test_native_thinking.py` — offline coverage of gating, params, render,
  and extraction.

The terse raw-completion path, the CoT path, and the deployed engine are
byte-for-byte unchanged unless `NATIVE_THINKING=1` is set. Full migration of
SFT/RL onto the chat template was explicitly out of scope.

---

## Follow-up (July 2026): can the *big SFT base* reason when prompted? No.

**Question.** The 30M-row terse SFT checkpoint (`scale30m_sft_sampler`) holds
far more chess knowledge than anything above (100% greedy legality on the eval
positions, survives to ply ~55). Does that knowledge ground *prompted*
reasoning — either native Qwen3 `<think>` or a few-shot version of our grounded
CoT trace format? If yes, future reasoning lanes could skip the separate
grounded-SFT warm-start. Pure evaluation; no training.

Three new harness arms (`sft_terse`, `sft_native`, `sft_fewshot`) plus a re-run
of the untrained-base `native` arm, all on the same seeded positions: 6 greedy
completion games vs Stockfish skill 0 + 20 move-quality positions, now with
best-of-8 sampled legality (T=0.5), a scripted piece-on-square groundedness
check on the reasoning span, and reasoning length. The few-shot arm prepends 3
in-context examples (opening/middlegame/endgame) built at runtime in the exact
grounded-CoT format (`build_fewshot_prefix`, Stockfish-labeled, board-accurate
by construction).

| metric | native thinking (base) | big SFT, terse (baseline) | big SFT, native `<think>` | big SFT, few-shot CoT |
|---|---:|---:|---:|---:|
| completion rate | 0% | **17%** | 0% | 0% |
| avg game plies | 2 | **55** | 0 | 9 |
| median forfeit ply | 2 | **53** | 0 | 6 |
| move legal rate (greedy) | 5% | **100%** | 0% | 95%¹ |
| legal rate (sampled, 8@0.5) | 1% | **99%** | 3% | 93%¹ |
| vote-legal rate (best-of-8) | 10% | **100%** | 15% | 100%¹ |
| avg cp loss, legal moves | 672 | **178** | n/a² | 467 |
| avg completion tokens | 1024 | **5** | 1024 | 1024 |
| avg sec / move | 8.3 | **1.5** | 14.5 | 10.2 |
| grounded piece-claims in traces | 72% (43 claims) | — | 0 claims³ | 0 claims³ |

¹ Inflated by the parser's last-legal-UCI fallback — see below. ² No legal
moves to score. ³ The "reasoning" spans contain no piece-on-square prose at
all — there is nothing to ground.

**What actually happened, per arm:**

- **`sft_native`** — worse than the untrained base. Terse SFT didn't just fail
  to ground native thinking; it *destroyed* it. Every trace is a degenerate
  token loop (`feee1f1ef1e1efee…` for 1024 tokens), 0% greedy legal, forfeits
  at ply 0–1. The untrained base at least produced fluent (if board-blind)
  prose with 72% locally-true piece claims; after 30M rows of ` uci\n`
  completions the model has no prose distribution left near these prompts.
- **`sft_fewshot`** — the model ignores the reasoning format entirely and
  reverts to its SFT prior: completions are endless UCI move spam
  (`d5d4\nf4\ne4e3\nd4d5\nd4d5…` to the token cap), never a sentence, never a
  `<move>` tag. The 95–100% "legal" numbers are an artifact of the CoT
  parser's fallback (scan for the last legal-looking UCI token — with hundreds
  of emitted moves one usually parses); real strength collapses (cp loss 467
  vs 178, median forfeit ply 6 vs 53, completion 0% vs 17%).
- **`sft_terse`** — the knowledge is real (100%/99% legal, cp loss 178,
  first-ever 17% greedy completion in this harness) but it is *format-locked*:
  it expresses only through the trained ` uci\n` interface.

**Verdict: SFT knowledge does NOT transfer to prompted reasoning — at all,
not even partially.** Terse SFT narrows the model onto its output format so
hard that both borrowed (`<think>`) and imitated (few-shot grounded-CoT)
reasoning channels are destroyed, not merely ungrounded. Implications for the
reasoning lanes:

1. The CoT lane's warm-start-from-base design is **validated by measurement**
   (previously an assumption): a grounded-SFT warm start is *mandatory*;
   prompting a terse checkpoint can never substitute for it.
2. Reasoning must be in the *training data* of any checkpoint expected to
   reason. There is no cheap prompt-side path from a terse checkpoint to
   grounded reasoning — retire the idea.
3. Corollary for future big-SFT runs: if a reasoning-capable large checkpoint
   is ever wanted, reasoning traces must be mixed into that SFT corpus itself;
   post-hoc prompting of a terse artifact recovers nothing.

## Follow-up (July 2026): mixed-format SFT — reasoning traces IN the corpus. Yes.

Task #191's corollary — "reasoning must be in the training data itself" — was
tested directly. The 30M-row terse checkpoint (`scale30m_sft`) was *continued*
for one more 500k-row stage whose corpus blends both formats
(`mixed_sft_run.py`, milestone `mix_sft-35d76d5f`):

- **460,000 terse rows** — the general Lichess-eval cache tail past offset
  23.7M, disjoint from every prior scale run by the cache's append-only
  dedup-by-FEN construction (no endgame-lineage exclusion pass; this is a
  format experiment, not a scale point).
- **40,000 grounded CoT traces (8%)** — fresh `cot_data_pipeline`-format
  reason-then-`<move>` traces (explore-game lineage, seeds 5000+,
  FEN-deduped), built in ~21 min with 6 parallel workers.

One shard, batch 128, LR 2e-4, rank 128 — 3,907 steps in ~1.2 h at a
record ~439k ex/h on Tinker. Benched with the same `native_eval` harness
(new `mix_terse` / `mix_cot` arms) plus a 20+20-game terse bench:

| metric | mix, terse prompt | mix, CoT prompt |
|---|---:|---:|
| greedy legal rate | 100% | 90% |
| completion rate (6 games) | 83% | 0% |
| avg cp loss | 91 | 46 |
| avg reasoning chars | 0 | 276 |
| grounded-claim rate | — | 92% |
| avg completion tokens/move | 5.0 | 95.3 |

Terse 20+20 bench: greedy completion 55%, sampled 85% — the terse interface
is fully intact (resume-check on the unmodified 30M base scored greedy 62% on
8 games; within noise at these sample sizes).

**What the mix bought, per arm:**

- **`mix_terse`** — indistinguishable from a pure-terse checkpoint: 5-token
  ` uci\n` completions, 100% greedy legal, 83% completion. 8% CoT did not
  bleed prose into the terse interface.
- **`mix_cot`** — night-and-day vs task #191's `sft_fewshot` disaster. The
  same few-shot grounded-CoT prompt now yields real single-paragraph traces
  (276 chars avg, 92% locally-true piece claims, e.g. "The strongest try is
  h6 (the pawn goes from h7 to h6)… I commit to it. `<move>h7h6</move>`"),
  90% greedy legal, and the *best cp loss of any arm ever measured in this
  harness* (46 vs terse's 91–178). Caveats: cp loss is position-sampled, and
  full CoT *games* still forfeit early (0% completion, forfeit plies 6–41) —
  reasoning degrades deeper into self-played games, the same wall the
  dedicated CoT lane hit. The parser's last-legal-UCI fallback can inflate
  CoT legal rates, but the trace text itself is genuine here (unlike #191's
  move-spam).

**Verdict: YES — mixed-format SFT keeps terse legality while making one
checkpoint promptable for grounded reasoning.** ~8% CoT is enough; the two
formats coexist without interference at this dose. The terse interface stays
the shipping interface (CoT games still can't finish), but a
reasoning-capable big checkpoint no longer requires a separate lineage — mix
the traces into the corpus and both interfaces come out of one run.

Artifacts: `docs/research/MIXED_SFT_VERDICT.md`,
`docs/research/mixed_sft_results.json`, corpus report
`artifacts/mixed_sft_corpus_report.json`, campaign doc
`artifacts/mixed_sft_campaign.json`. Pointers `mix_sft` / `mix_sft_sampler`;
registry default untouched.

## Follow-up: R1-Zero-style RL on the mixed checkpoint (task #215)

GRPO from `mix_sft-35d76d5f` under the CoT prompt: v2 regret reward + legality-gated reason bonus (0.1) + outcome/completion term (w=0.5, 8-ply). Isolated `mixrl_` pointers; default untouched. Arms are the native_eval mix arms (6 games / 20 positions -- small and noisy; trends, not verdicts). CoT legal rate includes the parser fallback (task #213 pending) -- judge by completion, forfeit plies, reason chars, groundedness.

| chunk | steps | CoT comp | CoT med forfeit | CoT cp loss | reason chars | grounded | terse comp | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 0% | 17 | 46 | 276 | 92% | 83% | mix_sft warm start |
| 1 | 4 | 0% | 19 | 46 | 275 | 92% | 17% | TERSE DAMAGE -- stop |

**Verdict:** NEGATIVE RESULT -- reasoning-mode completion never left 0% (preservation checks: see table). Best chunk 1 (4 steps): Mixed-RL (task #215, 4 steps from mix_sft-35d76d5f): CoT completion 0% (base 0%), reason chars 275, grounded 92%, terse completion 17% -- negative result: completion never left 0%. Registered as `mixrl_rl-11277454`; default untouched. Full numbers: `docs/research/mixed_rl_results.json`.

**Comparison.** Vs the SFT-only mixed baseline: every reasoning metric is
unchanged (reason chars 275 vs 276, grounded 92% vs 92%, CoT cp loss 46 vs
46, forfeits still in the opening) -- the reward machinery (v2 regret +
reason bonus 0.1 + outcome term) successfully protected the reasoning, but
bought nothing on the target axis. Vs the old R1-Zero campaigns (raw GLM
base: sampled legality 20->34% over 4 chunks, greedy never left 0%): the
knowledge-rich start did NOT change the R1-Zero verdict -- RL still cannot
move an axis the SFT data never encoded (here: *finishing* reasoning-mode
games; the CoT traces are per-move, never deep-game). What IS new: 4 steps
of CoT-prompt-only GRPO damaged the OTHER interface of the dual-format
checkpoint (terse completion 83%->17%, terse cp loss 91->112 -- the policy
shifted under a prompt it was never trained on this run). Mixed SFT showed
zero interference between interfaces; mixed RL on one interface leaks into
the other. Any future RL on a dual-format checkpoint must either train both
prompt formats in the batch mix or accept losing the untouched one. The
completion lever for reasoning mode remains data-side (task #212's deep-game
CoT traces), exactly as the terse lineage's history predicts (completion was
only ever bought with SFT data composition).

**Follow-up (frontier-mix lineage):** one 4-step GRPO chunk from `mixf_sft-b6b6e54f` (frontier-distilled mix, gate-failed) also went nowhere: CoT completion 0%, cp loss 101->113 (RL did not recover the frontier slice's weak move labels), reason chars 451, grounded 88%, terse held at 67%. Registered as `mixrl_rl-0c8b0f72`; default untouched. Details: `docs/research/MIX_FRONTIER_VERDICT.md` addendum.
