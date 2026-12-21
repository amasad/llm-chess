# Chapter 7 — What went wrong (and how we fixed it)

Every honest project has a middle where things don't work. This chapter is that
middle, kept on purpose: the failures taught us more than the successes, and
several pieces of the codebase exist *because* of a specific bug described here.

## The symptom: a "90% legal" engine that never finished a game

Early on, our headline number — the per-move **legality rate** from Chapter 4 —
read around 90%. Encouraging. Yet when we played *full* games, the engine finished
almost none of them, and it had a bizarre tic: it would shove its **kingside pawns
straight down the board**, move after move, ignoring the rest of the position.

Two mysteries, then: why did a "90% legal" model fail to complete games, and why
the pawn-marching?

## Diagnosis 1 — the metric was lying to us

Three things made the legality rate look far healthier than the engine was:

- **Errors compound over a game.** Legality is measured *per move*, but a game is a
  *chain* of moves, and one illegal move ends it. At 90% legal per move, a 40-move
  game survives with probability 0.9^40 ≈ **1.5%**. "90% per move" and "≈0% per
  game" describe the *same* model.
- **We measured the wrong policy.** The legality number was sampled at
  temperature > 0 (with randomness), but in real play we take the model's top move
  **greedily** (temperature 0). We were grading a policy we never actually played.
- **The sample was noisy.** It was computed on a fresh batch of positions of wildly
  varying difficulty, so the number bounced around and gave false comfort.

**The fix:** a game-level metric. `completion_benchmark.py` plays full games with
the *greedy* policy and reports the fraction that reach a legal conclusion — the
honest signal we now tune against (see [Chapter 4](04-eval.md)).

## Diagnosis 2 — the model had never seen the positions where it broke

Our RL practice positions came from a static pool skewed toward openings and early
middlegames. But games *break down* deep in the middlegame and endgame — precisely
the positions the model had barely trained on. Facing an unfamiliar deep position
in real play, it fell back on its most reliable reflex.

This is a **train/eval distribution gap**: you practice one distribution and are
tested on another.

**The fix:** **on-policy** positions. Instead of a fixed pool,
[`generate_onpolicy_positions`](../chess_trainer/rl_env.py#generate_onpolicy_positions)
(in `rl_env.py`) builds each training batch by letting the *current* model play out
games and collecting the positions it actually reaches — regenerated every step. Now
the model practices exactly where it will be tested. It is on by default
(`RL_ONPOLICY=1`).

## Diagnosis 3 — why *pawns*, specifically (mode collapse)

The pawn-marching is a textbook RL artifact: **policy collapse onto a safe,
low-variance action.**

- Our reward is a **bandit** — it scores a *single move's* resulting position
  (Chapter 6). It has **no notion of progress or repetition**: an
  aimless-but-not-losing move scores about the same every time, and nothing ever
  punishes doing it ten moves in a row.
- The heaviest term is the −1 for an illegal move, so the strongest pressure is
  simply *stay legal*. A flank pawn push is about the safest legal move a model can
  emit: short, common, and it rarely gets blocked or captured, so it stays legal
  turn after turn.
- RL amplifies whatever reliably scores. "Push the edge pawn" is a reliable,
  always-legal, roughly-neutral move — a perfect local optimum to collapse onto.
  (There is even a faint positive nudge: a pawn one step closer to promotion is
  worth marginally more centipawns.)

For contrast, this is *not* how supervised fine-tuning fails. SFT imitates
Stockfish's diverse, purposeful labels, so its mistakes are scattered
"plausible-but-mediocre" moves — never an obsessive fixation. Fixation is the
fingerprint of RL collapse ([Chapter 3](03-sft.md)).

**Two of the fixes** are the levers above working together: on-policy positions give
the model real, varied situations where mindless pawn-pushing is visibly bad, and
the greedy completion metric finally *shows* the collapse instead of hiding it
behind a comfortable 90% average. But those alone didn't fully cure the habit — the
deepest cause was hiding in the reward itself, and we only caught it by playing.

## Diagnosis 4 — the reward couldn't tell a good move from a lazy one

We found this one the most direct way possible: **we sat down and played the
engine.** Even after the metric fix and on-policy positions, the bot kept doing the
same thing in real games — nudging a kingside pawn one square forward when the
position begged for a developing move or a recapture. It was legal, it wasn't quite
losing, and it clearly wasn't *trying*.

The culprit was in the reward. Our first version scored a legal move by the
**win-probability of the resulting position**. That number *saturates*: in a
balanced position almost every reasonable move leaves win-probability near 0.5, and
in a lopsided one almost every move leaves it near 0 or 1. So inside a GRPO group, a
strong move and a lazy-but-legal shuffle scored nearly the same, and the only
variance left to learn from was legal-vs-illegal — the very "stay legal" pressure
that feeds the collapse in Diagnosis 3. The model had no reason to prefer a good
legal move over a lazy one, because to the reward they looked identical.

**The fix:** grade a legal move by **how much it loses against Stockfish's best
move** (its *centipawn loss*), not by the resulting position's win-probability. The
best move scores ~1.0, a blunder ~0, and — crucially — there is now a real gap
between "good" and "lazy" in *every* position, balanced or not. That restores the
quality gradient GRPO needs (Chapter 6 has the details). Re-scoring the exact
position from the game where we caught it, the gap between the good developing move
and the lazy pawn push roughly **tripled**.

## Where it stands now

After re-scoring the reward and continuing RL for 30 steps on the centipawn-loss
signal, we compared the new checkpoint head-to-head with the old default (8 greedy
games versus Stockfish skill 0):

- **Completion rate:** 0% → **12%** — it now finishes games it used to lose to an
  illegal move.
- **Average game length:** 10 → **21 plies**.
- **Median breaking point:** the first illegal move moved from ply 10 to **ply 22** —
  the collapse migrated out of the opening and into the middlegame.

The engine still isn't *strong*, and the opening-development score barely moved —
partly because a bot that survives twice as long makes twice as many moves to count,
so raw move tallies have to be read against how long the game lasted (see the caveat
in [Chapter 4](04-eval.md)). But the direction is unambiguous: the
fixation is gone and the engine plays real chess deeper into the game than it ever
did before.

*(The numbers in this section are a snapshot from early in the project — kept as-is
because this chapter is the story of the diagnosis, not the finish line. The story
continues: chapters [8](08-mode-collapse.md) and
[9](09-diversity-at-scale.md) break the collapse for good, chapter
[5](05-scaling-sft.md) scales SFT data until the engine finishes 70%
of its games under the shipped policy, and [chapter 10](10-vote-preserving-rl.md)
sees an RL checkpoint — built on every fix described here — become the
shipped engine for a stretch, then closes with the first RL reward to
move the strongest base on both axes. The RL lane was later retired
entirely; the engine the live app plays today is a pure-SFT checkpoint —
see [chapter 11](11-where-we-are.md).)*

## The lesson

Most of the progress here came not from a cleverer algorithm but from **measuring
the right thing**, **training on the right positions**, and **making the reward
discriminate**. When a model behaves strangely, suspect your metric, your training
distribution, and the *shape* of your reward before your algorithm — and play your
own model, because some failures only show up when you sit across the board from it.

Next: [Chapter 8 — Breaking the wing-pawn mode collapse](08-mode-collapse.md).
