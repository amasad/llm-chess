# Appendix A — Chain-of-thought: a good idea that hasn't won (yet)

> Code: [`chess_trainer/cot_frontier_pipeline.py`](../chess_trainer/cot_frontier_pipeline.py),
> [`chess_trainer/cot_data_pipeline.py`](../chess_trainer/cot_data_pipeline.py),
> [`chess_trainer/cot_eval.py`](../chess_trainer/cot_eval.py),
> [`chess_trainer/native_eval.py`](../chess_trainer/native_eval.py)

Most chapters so far describe things that worked. This one describes an idea we
*tried* — repeatedly — that still hasn't paid off. We're keeping it in the book on
purpose, because it is the most honest picture of what machine-learning research
actually is: you brainstorm a plausible idea, build the smallest version that can
be measured, look at the result without flinching, and let what you learn point you
at the next attempt. "It didn't win" is a normal, useful outcome — not a reason to
hide the work.

## The idea

Our engine emits a move and nothing else — a single UCI token like `e2e4`. Strong
human players don't do that; they *think first* ("this pawn is hanging, but if I
take it my king is exposed…") and then move. Large models are also known to answer
harder questions better when they reason out loud first. So the hypothesis is
simple and appealing:

> If we let the engine write a short chain-of-thought *before* committing to a
> move, will its moves get better?

The appeal is real, but so is the cost: reasoning means many more tokens per move
(slower, more expensive), and it only helps if the reasoning is *grounded* (about
the real position) and actually *changes* the move for the better. That tension —
promise on one side, cost on the other — is exactly what makes it worth measuring
rather than assuming.

Everything below was built behind flags (`RL_COT=1`, an isolated `CKPT_PREFIX`),
so the terse engine you play against in the app was never touched by any of it.

## Attempt 1 — the cheap version, straight from the terse engine

The cheapest thing to try: take our existing terse checkpoint, give it a prompt
that asks for reasoning ending in a delimited `<move>e2e4</move>`, and run the
*same* verifiable RL reward on the final move. If reasoning helps, RL should
discover it for free.

It didn't. The model learned the **format** without the **thought**:

```
' d7d5\n<move>d7d5</move>'
' h2h3\n<move>h2h3</move>'
```

It emits its terse move first, then dutifully wraps that same move in the tag.
There is no analysis — the "extra" tokens are punctuation, not reasoning. Strength
was unchanged to slightly worse, at ~3× the tokens per move. Reasoning theater,
minus the theater.

**Why**, and this is the useful part: a direct probe showed the terse checkpoint
*cannot* reason for this prompt at all — our earlier SFT+RL had trained the
behaviour out of it. The raw base model (no fine-tuning) *does* write fluent
analysis — but it is **ungrounded** (it confidently puts pieces on the wrong
squares, because it's narrating a plausible game rather than reading the board) and
often **loops forever** without ever producing a move. So reasoning is a capability
the base model *has* and our fine-tuning *destroyed* — which tells us exactly where
attempt 2 has to start.

## Attempt 2 — warm-start from the base model, teach it to reason

If the terse adapter has reasoning trained out and the base model reasons but can't
read the board, the fix is to **warm-start from the base model** and use supervised
fine-tuning to make its reasoning board-accurate. We built a dataset
([`cot_data_pipeline.py`](../chess_trainer/cot_data_pipeline.py)) where every
reasoning trace is synthesised from a real Stockfish `MultiPV` search — real
side-to-move, real pieces and squares, the real evaluation, a real principal
variation — always ending in `<move>uci</move>`. Because every fact is read from
the true board, the traces are board-accurate *by construction*.

It fixed the grounding — and revealed two new problems:

| metric (greedy) | terse baseline | CoT after SFT |
|---|---:|---:|
| move legal rate | 79% | **46%** |
| avg cp loss (↓ better) | 362 | **249** |
| median forfeit ply | 14 | **8** |

That lower centipawn loss (249 vs 362) *looks* like a win, and it is a trap we've
hit before. The reasoning model's legality collapses to 46%, so it **forfeits by
around move 8** — meaning its cp-loss is measured almost entirely over easy opening
moves. It's the same **survival confound** from [Chapter 4](04-eval.md):
a model that dies early gets graded only on the easy part. Its opening ideas are
genuinely good; it was *not* shown to outplay the terse engine over a whole game.

And then the second problem: when we ran RL to fix the legality, the reward
**trained the reasoning right back out** — straight back to `d7d5\n<move>d7d5</move>`.
A scalar reward that grades *only the final move* has no reason to keep the
reasoning around, so it takes the shortcut. That is a real, structural tension, and
naming it precisely is what made attempt 3 possible.

## Attempt 3 — causal traces + a reward that pays for reasoning

Attempt 2 left two clearly-stated obstacles, so attempt 3 attacked exactly those
two:

1. **The traces were post-hoc.** Stockfish picked the move and the template wrote
   prose to justify it — so SFT learned the *shape* of reasoning, not a search that
   *derives* a move. Fix: [`cot_frontier_pipeline.py`](../chess_trainer/cot_frontier_pipeline.py)
   hands a frontier chat model the *true* board and the full legal-move list (so it
   can't misread or play illegal) but **not** Stockfish's answer, lets it reason to
   a move, and keeps the trace only if that move is legal and within 40cp of best
   (**rejection sampling**). What survives is *causal* reasoning that genuinely led
   to a good move — with real candidate comparison and self-correction.
2. **RL erased the reasoning.** Fix: a **reasoning-aware reward** that, on a legal
   move only, adds a small bonus scaled by how much reasoning preceded the move. A
   collapsed bare move earns ~0 bonus, so among equally-legal moves GRPO now
   prefers the ones that *kept* their reasoning.

The headline result: **the reasoning survived RL.** Where attempt 2 collapsed to a
bare move every time, this run kept genuine, board-referential analysis at *every*
RL step (`collapsed=0/16`, 100% format compliance, ~225 tokens of real reasoning),
while sampled legality climbed 44% → 80%. The core unsolved problem from attempt 2
is solved.

But it is still not a clean win:

| metric (greedy) | terse baseline | CoT (frontier) |
|---|---:|---:|
| move legal rate | 81% | 25% |
| avg cp loss (↓ better) | 353 | **300** |
| CoT format compliance | — | **100%** |

At greedy decoding on hard positions, legality is still 25% vs the fully-trained
terse baseline's 81% — partly because this reasoning arm has only had ~14 RL steps
against the baseline's full campaign, and partly because even with grounded
reasoning the model still sometimes *commits to a move that's illegal in the actual
position*. The legality trend is strongly upward, which says the remaining gap is a
**longer, steadier RL campaign** — more compute — not a missing idea.

## The shortcut we had to rule out — the model's *native* thinking mode

A fair question hangs over all three attempts: Qwen3-8B **ships with its own
reasoning mode** — the instruct chat template has a native `<think>…</think>`
channel. Why build grounded datasets, a custom prompt, a move parser and a
reasoning-aware reward when the model already knows how to think out loud? If
built-in thinking were enough, the honest thing to do would be to throw away
attempts 1–3 and just switch it on.

So we tested it directly. Behind a `native_thinking` flag we routed the base
model's own chat-template thinking through the *same* evaluation seam, and put
four arms on **one shared set of positions** so the numbers are comparable to each
other ([`native_eval.py`](../chess_trainer/native_eval.py)):

| metric (greedy, shared positions) | terse baseline | native `<think>` (base) | custom CoT (Stockfish) | custom CoT (frontier / gpt-5.6) |
|---|---:|---:|---:|---:|
| move legal rate | 88% | **0%** | 80% | 35% |
| median forfeit ply | 20 | **2** | 20 | 6 |
| avg cp loss (↓ better) | 234 | n/a | 513 | 507 |
| tokens / move | 5 | **1024** | 15 | 227 |
| sec / move | 1.2 | **7.9** | 1.2 | 3.1 |

Two things fall out of this, and both matter.

**Native thinking is a non-starter here.** It is **0% legal** — it never survives
past the opening — while burning ~1024 tokens on *every* move (it hit the budget
every single time) at ~200× the cost of a terse move. The prose reads fluently, but
it's the same ungrounded narration from attempt 1: it confidently reasons about
pieces that aren't on those squares, because it's telling a plausible chess story
rather than reading *this* board. Built-in thinking is real reasoning about an
*imagined* game — which is worse than useless when the referee checks legality
against the real one. Chess reasoning has to be **taught and grounded**; it cannot
be borrowed off the shelf.

You can see the failure in a single trace. On a mid-game position the base model
opens its native `<think>` channel and then keeps re-parsing the FEN — arguing
with itself about which piece sits on which square — until it hits the 1024-token
budget without ever committing a move:

> `<think>` Okay, let's try to figure out the best move here… The FEN is
> `rn1qkb1r/…` So it's White's turn… Fourth rank: `3p3p`… Wait, let me parse
> `3p3p` again… *(continues re-reading the same rank until the token budget is
> exhausted; no move is ever emitted)*

The prose is fluent, but it is narrating an *imagined* board: it never resolves
`3p3p` into real squares, so nothing legal comes out. Doubling the budget to 2048
tokens changes nothing — 0% legal, and not one trace even closes `</think>`. The
model is reasoning; it just isn't reading *this* position.

**Reasoning quality and legality are separate axes.** The two custom arms make this
sharp. The frontier-distilled arm writes genuinely *causal, strong* analysis — real
variation trees with evaluations (*"5.d4! drives the g4-knight back … the tempting
5.e5? fails to 5…dxe5 6.dxe5 Qxg4"*) — while the Stockfish-distilled arm has
collapsed under RL to a near-silent move + tag. Distillation source clearly drives
reasoning *quality*. And yet the eloquent arm is only **35% legal** against the
terse arm's 88% and even the near-silent arm's 80%: better prose did **not** buy
better legality. A smarter teacher raises how well the model *reasons*; it does not,
on its own, raise how often it commits a *legal* move — that still has to be trained
in directly, and it stays the binding constraint.

## Frontier distillation attempts: swapping the CoT slice

The mix-format checkpoint (`mix_sft`) holds both a terse and a CoT interface in one
set of weights. Its CoT slice was seeded from templated Stockfish analysis — prose
generated *from* the engine's own MultiPV, so every word is move-predictive. Its
gate: CoT avg cp loss ≤ 50 (vs the template baseline's 46), grounded-claim rate
≥ 90%, terse completion within noise.

Three attempts tried to replace that templated slice with **frontier-distilled
traces** — prose generated by a capable frontier model reasoning over the real board
— under the hypothesis that causal reasoning would be stronger than template prose.

### Attempt 1 (mix_frontier): rich traces, 40cp rejection gate

- **Corpus:** 180k terse + 13,152 frontier CoT (6.8% CoT), acceptance rate 30%
  over 94k frontier prompts (model gpt-5.6-luna, ~168M tokens out)
- **CoT avg cp loss: 101** (gate: ≤50) — **FAIL**
- Grounded-claim rate 95% (PASS), CoT legal 95% (PASS), terse completion 50%
  (within noise — PASS on that gate only)

The frontier traces looked better subjectively — richer candidate comparisons,
real tactical analysis — but move quality was worse. CoT avg cp-loss roughly
doubled the template baseline.

### Attempt 2 (mix_frontier2): strict gate, cp ≤ 15 labels

Tightening the rejection gate to cp ≤ 15 (less than a third of attempt 1's 40cp
tolerance) filtered to only the model's strongest moves. Acceptance rate rose to
69% over 12,891 frontier prompts, but with a much stricter label.

- **CoT avg cp loss: 81** (gate: ≤50) — **FAIL**
- Grounded-claim rate 96% (PASS), CoT legal 85% (borderline FAIL vs 90%)

Better than attempt 1 (81 vs 101), still far above the template baseline's 46.
Stricter labels raised the floor; they did not close the gap.

### Attempt 3 (mix_frontier3): condensed traces, same strict gate

The remaining lever was trace length. The hypothesis: rich prose might confuse the
model; condense each trace to its 1-2 sentence causal core (~187 chars vs 451 in
attempt 1) and remove the distracting scene-setting.

- **CoT avg cp loss: 146** — **FAIL** (the worst of the three)
- Grounded-claim rate 82% (below the 90% floor — **FAIL**)

Condensation removed the scene-setting and contrast context that made the rich
traces grounded, and move strength got *worse*, not better. Neither label quality
(attempt 2) nor trace length (attempt 3) rescues the recipe.

### Why the templated baseline keeps winning

The diagnosis fell out of the attempt-3 failure. The template generates prose
*from* the engine analysis of the chosen move: every sentence is about why this
move evaluates well by Stockfish's own reckoning. Frontier prose — however eloquent
— is written *about* the move but not *derived from* the analysis. It narrates a
move the model thought of; it does not walk through a search tree. That asymmetry
is structural: the template is move-predictive *by construction*, and no amount of
rejection sampling or condensation makes the frontier traces so.

**The frontier-distillation lane for the mix CoT slice is closed for good.** Do not
spend further frontier budget, condensation passes, or slice-share sweeps on this
recipe. The templated slice wins because its prose is generated from the engine
analysis of the chosen move, so every token is move-predictive.

## The scoreboard, honestly

- Reasoning-then-move is **achievable** for this model: grounded, causal, and no
  longer trained away by RL.
- It has **not** been shown to make moves categorically stronger over a full game —
  its greedy legality still trails the terse engine, so it forfeits sooner.
- The model's **built-in** thinking mode is not a shortcut past any of this: on the
  same positions it is 0% legal at ~200× the cost, because its reasoning is
  ungrounded. Reasoning here has to be taught, not switched on.
- Frontier-distilled traces — across three attempts and one condensation —
  consistently produce worse move quality than the templated baseline. The lesson:
  prose must *derive from* engine analysis, not describe the move.
- So the terse engine remains the one you play in the app. This is a promising
  branch that needs more compute and better trace construction, not a shipped feature.

## The lesson

Four rounds of attempts, and the final answer is "not yet." That is not a failure of
the project — it's what the process looks like. Notice what each attempt actually
produced:

- Attempt 1's flop **diagnosed** that terse training erases reasoning and told us
  to warm-start from the base model.
- Attempt 2's confound **diagnosed** that the move-only reward fights reasoning and
  that cp-loss lies when a model dies early.
- Attempt 3 **turned both diagnoses into mechanisms** — causal traces and a
  reasoning-aware reward — that solved the harder of the two problems and left the
  rest as a compute question.
- The frontier distillation rounds **diagnosed** that prose quality and move
  predictiveness are orthogonal — a causal, eloquent trace is not automatically a
  better label than a formulaic but analysis-derived one.

Each negative result sharpened the question and left behind reusable machinery: the
flags, the prompt, the move parser, two dataset builders, the reasoning-aware
reward, and the [`cot_eval`](../chess_trainer/cot_eval.py) scoreboard.

Good research is a stack of well-measured attempts. Some win, some don't, and the
ones that don't are still worth writing down.
