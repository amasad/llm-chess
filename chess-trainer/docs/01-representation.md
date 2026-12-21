# Chapter 1 — Representation: chess as text

> Code: [`chess_trainer/chess_core.py`](../chess_trainer/chess_core.py)

A language model only understands text. So before anything else we must decide:
**how do we describe a position to the model, and what do we accept back as a
move?** This is the highest-leverage decision in the whole project. Get it wrong
and even a strong model looks hopeless; get it right and a small model learns fast.

## The prompt

We hand the model three things:

1. the **move history** (context: openings, plans),
2. the **FEN** (a complete snapshot of the position, so the model never has to
   replay the game in its head), and
3. whose **turn** it is.

Then we end with `Best move (UCI):` and let the model complete a single line.

We deliberately **do not list the legal moves** in the prompt. It would make the
task easier, but our whole edge over a chat model is *learning legality on its
own*. Handing over the answer would defeat the lesson.

### We also don't draw the board — and we tested that

The FEN is a run-length-encoded string. "Which squares does that bishop see"
is something the model has to re-derive, token by token, on every prompt. So
the obvious suspicion is that our residual failures — confident moves that hang
a piece, blunders that spike when we're already winning — are *perception*
failures, and that handing the model a board diagram, attack and defence counts,
hanging-piece lists, mobility and pin flags (all computable by python-chess from
the position alone, no engine) would buy strength for free.

We measured it instead of assuming it. Two continuations from the same parent,
same 100k rows, same positions in the same order, same 8% commentary blend —
the treatment corpus is a row-by-row pure transform of the control corpus with
the block added (`chess_trainer/perception.py`), and the engine builds the
identical block at serving time for a perception checkpoint. Both arms went through the same 50-game wide bench under the shipped
policy:

| | control | perception |
|---|---:|---:|
| match score | 0.72 | 0.70 |
| blunder rate | 16.7% | 18.5% |
| prompt tokens / row | 117.7 | 281.1 |

**Nothing cleared the noise bar, and everything that moved moved the wrong way**
— for 2.4× the prompt tokens, which the always-score serving policy pays on
every legal move of every ply. The block does not ship. The claim that prompt
format is not the strength lever now has one real experiment behind it rather
than an assumption, with the honest caveat that a 100k-row continuation may be
too short for a model to learn a brand-new input channel; the pre-registered
escalation is a single from-scratch arm.
([research/PERCEPTION_VERDICT.md](research/PERCEPTION_VERDICT.md))

## Why UCI, not SAN

Moves come back in **UCI** notation (`e2e4`, `g1f3`, `e7e8q`). UCI is "from-square,
to-square, optional promotion" — unambiguous and trivial to validate. SAN (`Nf3`)
is prettier but ambiguous to generate and fiddly to parse. For a learning project,
unambiguous wins.

## Parsing is where reality bites

Models are messy: they add spaces, newlines, a trailing period, or occasionally
answer in SAN. [`parse_model_move`](../chess_trainer/chess_core.py#parse_model_move)
is forgiving about *surrounding* noise but strict about the move itself: it takes
the first token, tries UCI, falls back to SAN, and — crucially — **checks the move
against python-chess's real legal-move list.** We never trust the model's claim that
a move is legal. python-chess is the referee.

The function returns a small record
([`ParsedMove`](../chess_trainer/chess_core.py#ParsedMove)) that distinguishes
*well-formed but illegal* from *not a move at all*. That distinction matters later:
in RL we want to reward "you produced a real UCI move" separately from "and it was
legal."

Next: [Chapter 2 — Data and scoring](02-data.md).
