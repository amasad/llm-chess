# Chapter 0 — Overview: teaching a language model to play chess

Welcome. This project is a guided tour through fine-tuning a language model for a
concrete, verifiable skill: **playing chess**. It is written in a
*literate-programming* spirit — the code and the prose are meant to be read
together. These chapters are the prose; each points you at the module it explains.

## Why chess, and why this is a realistic goal

General chat models (ChatGPT, Claude, and friends) are famously *bad* at chess.
Not "slightly worse than a human" bad — they routinely:

- play **illegal moves** (moving a pinned piece, moving into check, teleporting a
  bishop across the board), and
- **lose track of the board** after a dozen moves.

That weakness is exactly what makes our goal realistic. We are **not** trying to
beat Stockfish or any real chess engine — that would be hopeless for a language
model. We are trying to beat a *general chat model*, and the single biggest lever
is simply: **always play legal, reasonable moves.** A model that reliably does
that already beats most chat models handily.

## The two-stage plan

The project mirrors how you might teach a person a new skill.

1. **Supervised fine-tuning (SFT) — imitation.** First, show the model what good
   looks like: thousands of `(position → strong move)` pairs. It learns the format
   and learns to produce legal, sensible moves by copying. This is
   [Chapter 3](03-sft.md).

2. **Reinforcement learning (RL) — practice with feedback.** Then let it *try*
   moves and reward the good ones, so it can improve beyond the demonstrations.
   We use GRPO, a simple modern RL method. This is [Chapter 6](06-rl.md).

## How this walkthrough is organised

The chapters are grouped into three parts.

**Part 1 — Foundations** (chapters 0–4) covers the concepts and tooling that
underpin every experiment: how chess is represented as text
([Chapter 1](01-representation.md)), how training data is manufactured and scored
([Chapter 2](02-data.md)), the SFT loop ([Chapter 3](03-sft.md)), and how to
measure the result ([Chapter 4](04-eval.md)).

**Part 2 — Main Thread** (chapters 5–11) is the story of what was built and why it
works. It starts with scaling supervised data until the engine finishes games
([Chapter 5](05-scaling-sft.md)), explains the RL stage ([Chapter 6](06-rl.md)),
then walks through each obstacle encountered — metric failures and mode collapse
([Chapter 7](07-what-went-wrong.md)), wing-pawn shuffling
([Chapter 8](08-mode-collapse.md)), the production-scale diversity proof
([Chapter 9](09-diversity-at-scale.md)), and the eight-attempt vote-preserving RL
campaign — which briefly produced the shipped engine before the lane was retired
in favour of pure SFT ([Chapter 10](10-vote-preserving-rl.md)).
[Chapter 11](11-where-we-are.md) is the current-state capstone: where the Elo
ladder puts the live engine, what the blunder rates look like, and what is being
scaled now.

**Appendix** covers the experiment branches that ran in parallel with the main
thread but didn't make it into the shipped product: chain-of-thought reasoning and
the three frontier-distillation attempts ([Appendix A](appendix-a-chain-of-thought.md)),
value distillation and harness-assisted policies ([Appendix B](appendix-b-value-and-harness.md)),
a note on how the experiments were organised as parallel tasks on Replit
([Appendix C](appendix-c-building-on-replit.md)), and how this site is built
([Appendix D](appendix-d-website.md)).

## The tools

- **[Tinker](https://thinkingmachines.ai/tinker/)** — a training API that reduces
  fine-tuning to four primitives (`forward_backward`, `optim_step`, `sample`,
  `save_state`) running on managed infrastructure. We never touch a GPU; we write
  ordinary Python around those calls. The bridge is [`tinker_io.py`](../chess_trainer/tinker_io.py).
- **[python-chess](https://python-chess.readthedocs.io/)** — the rules engine.
  It is our source of truth for legality; we never re-implement chess.
- **[Stockfish](https://stockfishchess.org/)** — a world-class engine used in two
  roles: a **teacher** that labels our training data, and a **referee** that
  scores positions for rewards and evaluation.

## The mental model to carry with you

Everything in this project is one of three verbs:

- **Represent** — turn a chess position into a string, and a string back into a
  move. ([`chess_core`](../chess_trainer/chess_core.py))
- **Score** — decide how good a move is, using Stockfish.
  ([`stockfish_engine`](../chess_trainer/stockfish_engine.py),
  [`rl_env`](../chess_trainer/rl_env.py))
- **Train** — nudge the model's weights toward higher-scoring behavior, using
  Tinker. ([`tinker_io`](../chess_trainer/tinker_io.py),
  [`sft_train`](../chess_trainer/sft_train.py),
  [`rl_train`](../chess_trainer/rl_train.py))

If you keep those three verbs straight, no module will surprise you.

Next: [Chapter 1 — Representation](01-representation.md).
