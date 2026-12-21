# Appendix B — Value distillation and harness-assisted policies

> Code: [`chess_trainer/value_data_pipeline.py`](../chess_trainer/value_data_pipeline.py) ·
> [`chess_trainer/fireworks_value_sft.py`](../chess_trainer/fireworks_value_sft.py) ·
> [`chess_trainer/value_benchmark.py`](../chess_trainer/value_benchmark.py)

Every chapter so far has asked one question of the model: *"what is the best
move?"* This appendix asks a different one — *"if you play **this** move, how
good are your winning chances?"* — and builds an engine out of the answers.
It then extends that experiment into two further lanes that circumvent the
legality problem in different ways: a harness that enumerates legal moves
into the prompt, and a shortlist variant where a chess engine proposes the
candidates. All three are closed experiments kept here because their verdicts
are instructive.

## The reporting rule: never merge the two scoreboards

This appendix's headline claim is *not* "the LLM can emit legal moves and finish
games." A harness-assisted policy completes 100% of its games *by construction* —
quoting that number next to the raw greedy/sampled completion rates would silently
fake the headline.

So every lane here is quarantined end to end:

- every bench row, registry entry, and status line is tagged with its policy class;
- the separate benchmarks print the shipped policy's numbers alongside, but
  explicitly labeled as a *different policy class*;
- every lane trains under an isolated checkpoint prefix and never touches the
  pinned default the app serves.

Completion rate is meaningless for harness-assisted policies;
**match score and centipawn loss** are the real metrics.

---

## Part 1 — Value distillation: rating moves instead of generating them

This is a faithful, small-scale replication of DeepMind's
["Grandmaster-Level Chess Without Search"](https://arxiv.org/abs/2402.04494)
(2024), which reached ~2895 blitz Elo by doing exactly this at enormous
scale. Ours is a feasibility slice, and its honest result — **every game
completed, match score 0.00** — is the most instructive pair of numbers in
the book, because the first one is fake and the second one is real.

### Why a second policy class at all

The completion wall has been this project's recurring villain: the raw
policy forfeits games by eventually emitting an illegal move. Chapters 5
and 10 attacked it with data scale and carefully-gated RL. The paper suggests
a third route that *sidesteps legality entirely*:

1. Train the model as an **action-value function**: given a position and one
   candidate move, predict the win probability of playing it.
2. At play time, a harness (the rules engine) enumerates the legal moves,
   queries the model once per candidate, and plays the **argmax**.

The model never has to *generate* a legal move — it only has to *rate* moves
the harness hands it. Illegal output is impossible by construction.

### The format trick: 26 buckets, one letter, one token

The paper discretizes win probability into K=128 buckets and trains a
classifier. We use **K=26** for a reason peculiar to language models: each
bucket is a single uppercase letter, `A` (certain loss) through `Z` (certain
win), and each letter is a *single token* under the Qwen tokenizer.

```
You are a chess position evaluator. Given the position below and one
candidate move, rate the winning chances for the side to move if it plays
that move. Respond with a single letter from A to Z, where A means a
certain loss and Z means a certain win. Respond with only the letter.
FEN: r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3
Side to move: white
Candidate move (UCI): f1b5
Win bucket (A-Z):
```

The one-token answer buys cheap scoring (one generated token per candidate)
and logprob scoring: because the whole answer distribution lives in the *first
token*, the harness reads `top_logprobs` and computes a probability-weighted
expected win% across the letter tokens.

### The data: decoding ChessBench's bagz shards

Where earlier chapters self-labeled positions with a local Stockfish (slow
on a two-core box), this lane gets its labels free. DeepMind released
**ChessBench** — billions of `(FEN, move, win%)` records, Stockfish-labeled.
The files are in the *bagz* format (Apache-Beam-coded records with an offset
index at the tail), and the pipeline streams just the consumed prefix over
HTTP — no 20GB full download required.

Because a framing bug in a hand-rolled binary decoder produces
*plausible-looking* garbage rather than a crash, the pipeline spot-checks
every Nth decoded row against python-chess and **hard-fails** the stream on
the first miss.

### The 60k feasibility result

| metric (value-argmax, harness-assisted) | result |
|---|---|
| game completion | 100% — **by construction; says nothing about the model** |
| match score vs Stockfish skill 0–2 | **0.00** |
| avg centipawn loss of the argmax move | ~1300 |
| candidates scorable via logprobs | effectively all — the mechanism works |

The mechanism is entirely sound: every candidate gets a distinct, readable
score, games run to natural conclusions, the harness never falls back. The
*values* are just bad — the model rates quiet pawn shuffles around 0.87
win probability, so the argmax wanders while Stockfish takes the game.

That is exactly what the scale gap predicts. The paper's headline model
trained on **15 billion** action-value pairs; 60k is roughly five orders of
magnitude less. The feasibility run's job was to prove the plumbing works.

### The scaling run — and closing the lane

The larger run landed: **1 million pairs**, one epoch at LoRA rank 64,
about nineteen hours of Fireworks SFT. Sixteen times the data moved the
needle barely at all:

| metric (value-argmax, harness-assisted) | 60k pairs | 1M pairs |
|---|---|---|
| match score vs Stockfish skill 0–2 | 0.00 | **0.00** |
| avg centipawn loss of the argmax move | ~1300 | ~1230 |

A second experiment asked whether the value head could help *indirectly*:
a **hybrid re-ranker** that takes the raw engine's own sampled candidates,
keeps the legal ones, and lets the value model pick among them instead of
majority vote. Over 20 games per arm it was neutral within noise.

So the lane is **closed**, deliberately. The scaling curve at this budget
is nearly flat, and the paper says why: its headline model was effectively
*pretrained* on the task — 15 **billion** action-value pairs into a
transformer trained from scratch on nothing else. That regime is four
orders of magnitude more data and a different training mode (full-weight,
task-native) than a LoRA fine-tune on a general LLM can reach here. The
mechanism is proven and the plumbing is reusable; the capability lives at
pretraining scale.

---

## Part 2 — Harness-enumerated pick lane

Both dense-lane attempts died on the same wall: when the model must *write*
the legal-move list itself, the ~195-token trace tax compounds a ~95% per-move
legality rate into near-certain greedy forfeit. This lane flips the objective.
The **harness (python-chess) enumerates the legal moves into the prompt**
(sorted ascending UCI) and the model only has to *choose* one:

```
...Legal moves: a2a3 a2a4 b1a3 b1c3 ... g1f3 g1h3
Best move: <move>e2e4</move>
```

Illegality disappears by construction, so the entire reward budget can go at
*strength*: a short format-teaching SFT warm-up from the best terse 10M
checkpoint's training state, then one bounded RL chunk with the verifiable
centipawn-loss-vs-best reward.

**This is a different engine design, not an improvement of the shipped one.**
Its completion is ~100% by construction, so its numbers are a separate
policy class and are never merged with the raw greedy/majority-vote legality
benchmarks, never promoted, never the app default.

### Setup

- **Warm-up SFT:** 40k pick-format rows re-rendered from the same
  Stockfish-labeled Lichess-eval positions the 10M run trained on, one epoch
  from `SFT_INIT_FROM=scale10m_sft` at LR 1e-4. Format-teaching only — the
  strength lives in the warm-start weights.
- **RL:** one bounded chunk of 24 steps, run as 3×8 sub-chunks with a 20-game
  pick bench between them (stop on a degrading trend). On-policy games,
  cp-loss-vs-best reward, `RL_LR=4e-5`, opponent Stockfish skill 0.
- **Benchmark:** `pick_benchmark` — headline metrics are **avg cp-loss per
  move** and **match score** vs Stockfish skill 0 (completion is trivially
  ~100%), plus an **off-list rate** (wrong answer: the harness substitutes a
  seeded random legal move so the game finishes, and excludes that ply from
  cp-loss). Wide bench = 40 games for the verdict.

### Numbers (vs Stockfish skill 0)

| policy                    | games | match score | avg cp-loss | median cp-loss | off-list |
|---------------------------|:-----:|:-----------:|:-----------:|:--------------:|:--------:|
| pick warm-up (pre-RL)     |  40   |   0.19      |   205.6     |     36.0       |  2.9%    |
| pick RL chunk 1 (8 steps) |  20   |   0.18      |   347.0     |     36.0       |  2.1%    |
| pick RL chunk 2 (16)      |  20   |   0.15      |   223.9     |     33.0       |  2.3%    |
| pick RL chunk 3 (24)      |  20   |   0.15      |   243.9     |     40.0       |  2.7%    |
| **pick post-RL (final)**  |  40   |   0.21      |   210.3     |     41.0       |  2.9%    |

**RL delta (40-game wide bench, warm-up → post-RL): match score +0.025,
avg cp-loss +4.7.** Both are inside 40-game noise. The per-sub-chunk 20-game
probes never showed a durable gain — chunk 1 spiked cp-loss to 347, later
chunks drifted back toward the warm-up.

**Reference — same lineage playing *terse* (different policy class, shown for
context):** the 10M terse checkpoint the warm-up was seeded from scores match
**0.03–0.06** vs skill 0 on wide bench (greedy 30% / sampled 66% completion)
— because it *forfeits* most full games on an illegal move. The pick policy
scores **~0.20** on the same opponent purely because it **never forfeits**.

### The off-list mystery — and the compute_logprobs rescue

Even with every legal move printed in the prompt, the post-RL pick checkpoint
still emits an off-list UCI ~2-3% of the time. A probe of 40 games (1,858
model moves, 37 off-list events) diagnosed the cause:

- **Format is never the problem.** All 37 events are well-formed
  `<move>uci</move>` completions (100% format-ok). The SFT fully taught the
  output format.
- **32/37 (86%) off-list picks are *pseudo-legal* moves that leave the king
  in check** — a real piece, a geometrically valid motion, illegal only because
  of a pin or an unanswered check. 9 of 37 had exactly **one** legal move
  printed — and the model still picked something else.
- **The model is confident, not confused.** Median completion probability of
  the off-list pick is 0.43 (max 0.97). It computes "its" move from the FEN
  as if unconstrained and emits it.

**Conclusion:** the model does not *consult* the list at all; the list merely
biases it. More SFT rows of the same shape are unlikely to fix a sub-skill
(membership testing) the format never forces the model to exercise.

The fix: `pick_benchmark.constrained_pick` scores every legal move's exact
SFT-format completion (`  <move>{uci}</move>`) with `compute_logprobs` (teacher
forcing) and plays the model's argmax **legal** pick. Opt-in via
`PICK_CONSTRAINED=1`; the off-list tally still counts the raw miss (`rescued`
in the report), but no off-list move is ever played and no random substitution
pollutes the game.

| policy | match score | avg cp-loss | median cp-loss | off-list played |
|---|:-:|:-:|:-:|:-:|
| pick post-RL (free, wide bench) | 0.21 | 210.3 | 41.0 | 2.9% |
| pick post-RL + constrained rescue | 0.11 | 278.2 | 44.0 | **0%** |

The constrained rescue guarantees the harness-assisted engine never plays a
move the model didn't choose. Median cp-loss (41 vs 44) tells the honest story
— move quality is unchanged; the cp-loss inflation comes from the rescue
happening in the worst (pinned/checked, already-lost) positions. The value of
the rescue is the **guarantee**, not a strength gain.

### Verdict

1. **The pick format works — but only as a completion crutch, not a strength
   gain.** The entire match-score gain over terse (0.05 → 0.20) comes from
   *eliminating illegality*, exactly as the design predicted. The moves
   themselves are mediocre: avg cp-loss ~205 even though the median pick is
   a reasonable 36–41 cp.
2. **RL on top is a NO-GO.** One bounded verifiable-reward chunk moved neither
   headline metric outside noise, matching the terse-lane finding that per-move
   cp-loss RL has nothing left to surface on the 10M base. The reward is already
   near-saturated on legal picks (mean reward ~0.85–0.90 from step 0), so GRPO
   has almost no quality gradient to climb. **Do not invest further RL in this lane.**
3. **The residual ~3% off-list rate is a board-understanding failure, not a
   format gap.** The model computes "its" move from the FEN without consulting
   the list. Constrained decoding fixes it at the cost of per-candidate scoring.

---

## Part 3 — Shortlist-pick lane

If giving the model the full legal-move list doesn't help it *reason* about
the position (it just reads the list without consulting it), the natural
follow-up is to narrow the list to the moves worth reasoning about. The
**shortlist-pick lane** has a chess engine (Stockfish) propose a top-K shortlist,
the model writes chain-of-thought reasoning and picks one, and the harness
plays only a shortlist member.

Base model: GLM-5.2 (35B) on River (LoRA rank 32), isolated `slp_` namespace.
Shortlist: K=4 candidates from Stockfish MultiPV depth 12. Reward: regret
among candidates (the gap between the picked candidate's cp and the best
candidate's cp, mapped through the same logistic curve used in the main RL
lanes). Pre-filter: positions kept only if within-shortlist max regret ≥ 60cp
(a wrong pick must cost something real) — the exact failure that killed the
full-enumeration pick lane is filtered out before any sampling spend.

### What the shakedown found

Before spending any optimizer steps, the untrained GLM-5.2 base was evaluated
on the frozen pack (200 held-out positions):

| baseline (zero optimizer steps) | value |
|---|---|
| mean regret (among candidates) | ~30 cp |
| top-1 pick rate | ~65% |

**Pre-registered no-go fired immediately.** Mean regret ≤ 30cp and top-1 pick
rate ≥ 70% was the gate — the untrained base already picks near-best. GRPO has
nothing to buy: the model already selects the top Stockfish candidate most of
the time on its own. RL on top of this cannot improve what is already saturated.

### What the trained checkpoint found

The campaign ran to its one registered chunk (16 optimizer steps, 16 positions
per step, G=8 rollouts). Post-training frozen-pack gate:

- **Format health:** off-list rate did not rise above base + 2pt (PASS).
- **Pick regret:** `mean_regret_cp` lower AND `blunder_pick_rate` not worse — (INCONCLUSIVE: the change was within noise).
- **Harness game results:** 50-game bench vs SF skill 0 — match score
  improvement < +0.10 (the pre-registered inconclusive threshold).

The ordered gate stopped at step 3 (harness games): inconclusive result, stop
and review, do not auto-continue. The frozen regret worsened on the pack by
the single optimizer chunk without a compensating game-score gain.

### Why RL can't fix this

The pattern across all three lanes in this appendix is the same:

1. **Value distillation:** 1M action-value pairs couldn't move match score at
   all; the capability lives at pretraining scale (15B pairs, task-native training).
2. **Full-enumeration pick:** reward saturates from step 0 (mean reward
   ~0.85–0.90) — there's no quality gradient for GRPO to climb.
3. **Shortlist pick:** the base model already picks near-top-1 before any
   training; RL finds no room to improve.

The common thread: all three try to buy *move quality* through RL on a base
that SFT has already brought close to the reward ceiling. The literature lesson
from Chapter 10 applies here too — **RL cannot exceed what SFT encoded** —
and these lanes prove it from the opposite direction: start the model near the
reward ceiling, and RL has nothing to do.

The strength lever remains SFT data composition and scale, not prompt format
and not RL on top of near-saturated rewards. "Not prompt format" is no longer
an assumption either: a matched A/B that added a full engine-free perception
block — board diagram, attack/defence counts, hanging pieces, mobility, pins —
to one arm's prompts moved nothing beyond noise at 2.4× the token cost
([research/PERCEPTION_VERDICT.md](research/PERCEPTION_VERDICT.md)).

---

## The through-line

Three lanes, three closures. The theme that runs through all of them:

**Data buys the capability, and the scoreboard must measure the thing you
actually claim.** A 100%-completion engine that scores 0.00 is not a strong
chess player; it is a complete one. The scoreboard that counts is match score
and centipawn loss — and on both of those, harness-assisted policies in this
budget regime trail the terse engine's shipped policy on games the terse engine
actually finishes. The terse engine's weakness (forfeiting) is a data problem;
the harness sidesteps it but does not solve it. Solve it with data first, then
see if the harness adds anything on top of a genuinely strong base.
