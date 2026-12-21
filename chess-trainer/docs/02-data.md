# Chapter 2 — Data and scoring: Stockfish as teacher and referee

> Code: [`chess_trainer/data_pipeline.py`](../chess_trainer/data_pipeline.py),
> [`chess_trainer/stockfish_engine.py`](../chess_trainer/stockfish_engine.py)

Stockfish plays two separate roles. Keep them distinct in your head:

- **Teacher** — for a position, it tells us the best move, which becomes a *label*
  the model imitates (supervised stage).
- **Referee / examiner** — it *scores* positions (who's winning, by how much) so
  we can reward good moves in RL, and it fields a weakened version as a ladder of
  opponents for evaluation.

We never poke Stockfish's process directly; python-chess's `chess.engine` wraps
the UCI protocol. The only discipline is *always close the subprocess* — we use a
context manager ([`open_engine`](../chess_trainer/stockfish_engine.py#open_engine))
so that happens even on errors.

## Scoring a position: centipawns

Before we can reward "good" moves, we need a number for *how good a position is*.
Stockfish gives us one, measured in **centipawns** — hundredths of a pawn. The
scale is anchored to material: a pawn is worth about 100 centipawns, so being up a
knight is roughly +300 (≈ 3 pawns) and up a rook about +500. **Zero means dead
level**, positive means the side to move is better, negative means worse. Think of
it as a fine-grained "who's winning, and by how much" meter.

Two things we standardize once, in
[`evaluate_cp`](../chess_trainer/stockfish_engine.py#evaluate_cp):

- **Whose perspective?** Evaluations are *signed*, and sign bugs are the classic
  footgun. Our convention everywhere is **from the side-to-move's perspective**
  (positive = the player about to move is doing well), so "a good move leaves me
  better off" scores higher no matter which color we are.
- **Forced mate** isn't a centipawn count at all (it's "mate in 3"), so we map it
  to a large finite number. Downstream math then never has to special-case
  infinity.

## Building the dataset: explore weakly, label strongly

The dataset needs two things that pull in opposite directions:

- **Diverse positions.** If we always played the best move, every game would be
  nearly identical and the model would see one narrow slice of chess.
- **Strong labels.** But the move we *teach* for each position should be genuinely
  good.

The resolution is **expert relabeling**: wander through games using a weak, fast,
slightly-random Stockfish (exploration), but label every position we visit with a
*stronger* Stockfish search (quality). This is just **distillation** — compressing
a sliver of Stockfish's skill into the language model — and it is what lets a small
dataset punch above its weight.

We dedupe positions by FEN so the model isn't drowned in the handful of opening
positions every game passes through.

The output is **JSON Lines** (one JSON object per line). Each row already holds the
exact `prompt` and `completion` strings, so the trainer never needs to know anything
about chess. For the opening position, a row looks like this (`\n` marks the
newlines inside the strings):

```json
{
  "prompt": "You are a chess engine. Given the position below, respond with the single best move in UCI notation (for example: e2e4). Respond with only the move.\nMoves so far: (none)\nFEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\nSide to move: white\nBest move (UCI):",
  "completion": " e2e4\n",
  "best_move": "e2e4",
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
}
```

The `prompt` is exactly the format from Chapter 1; the `completion` is a leading
space, the move, and a newline (which doubles as the stop token). `best_move` and
`fen` ride along for dedup and debugging.
[`render_prompt`](../chess_trainer/chess_core.py#render_prompt) and
[`render_completion`](../chess_trainer/chess_core.py#render_completion) build those
two strings. That separation — this file understands chess, the trainer understands
optimization — is deliberate.

> Alternative included:
> [`examples_from_pgn`](../chess_trainer/data_pipeline.py#examples_from_pgn) learns
> from *human* games instead (labeling each position with the move a person actually
> played). A nice contrast — engine style vs. human style — if you bring your own
> `.pgn` file.

> Standard corpus composition: production-scale terse corpora blend a **~8%
> grounded chain-of-thought slice** at build time
> ([`cot_blend`](../chess_trainer/cot_blend.py) — default-on in
> [`scale_run`](../chess_trainer/scale_run.py); `COT_FRACTION=0` is the explicit
> pure-terse opt-out). A fixed-budget A/B
> ([research/COT_AB_VERDICT.md](research/COT_AB_VERDICT.md)) showed the swap
> strengthens the terse engine itself: same row count, better completion and
> match score. Human commentary is finite (~160k unique rows), so a big enough
> corpus wants more blend rows than exist; when that happens the builder
> **repeats** the unique rows (capped at 4 passes) rather than shrinking the
> blend — shrinking measurably damages the CoT interface
> ([research/COMMREP_VERDICT.md](research/COMMREP_VERDICT.md)).

Next: [Chapter 3 — Supervised fine-tuning](03-sft.md).
