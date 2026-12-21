"""
stockfish_engine -- our teacher and our referee
===============================================

Stockfish is a world-class chess engine. In this project it plays **two**
distinct roles, and it helps to keep them separate in your head:

1. **Teacher** (supervised stage). For a given position we ask Stockfish "what is
   the best move?" and use that as the label the model imitates. This is
   *distillation*: we pour a sliver of Stockfish's skill into the language model.

2. **Referee / examiner** (RL + evaluation). We use Stockfish to *score* positions
   (who is winning, by how much?) so we can reward good moves, and we field a
   deliberately weakened Stockfish as a ladder of opponents to measure the
   model's strength on a reproducible scale.

We never talk to Stockfish's process directly; python-chess's ``chess.engine``
gives us a clean, well-tested UCI wrapper. The only discipline required is to
**always close the engine** -- it is a subprocess. We use context managers so
that happens even if something raises.

A note on "score from whose perspective?"
    Chess evaluations are signed. python-chess gives us a
    :class:`chess.engine.PovScore`; ``.pov(color)`` reads it from a chosen side's
    point of view. Throughout this project, when we say "value", we mean
    *centipawns from the perspective of the side to move* (positive = the side to
    move is doing well). Being explicit about this avoids a whole category of
    sign-flip bugs.
"""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import chess
import chess.engine

from chess_trainer.config import CONFIG


# A "mate" is worth more than any material advantage. When Stockfish reports a
# forced mate we map it to a large centipawn number so downstream math (rewards,
# comparisons) stays simple and finite.
MATE_VALUE_CP = 10_000


@contextmanager
def open_engine(path: str | None = None) -> Iterator[chess.engine.SimpleEngine]:
    """Open a Stockfish subprocess and guarantee it is closed.

    Usage::

        with open_engine() as engine:
            ...

    We isolate process management here so no other module has to remember the
    ``quit()`` call.
    """
    engine = chess.engine.SimpleEngine.popen_uci(path or CONFIG.stockfish_path)
    try:
        yield engine
    finally:
        engine.quit()


def _score_to_cp(score: chess.engine.PovScore, color: chess.Color) -> int:
    """Convert a PovScore to a plain centipawn integer from ``color``'s view.

    Forced mates become +/- MATE_VALUE_CP so the number is always usable.
    """
    pov = score.pov(color)
    return pov.score(mate_score=MATE_VALUE_CP)


def best_move(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int | None = None) -> chess.Move:
    """Ask the (full-strength) engine for the best move -- used to label data."""
    result = engine.play(board, chess.engine.Limit(depth=depth or CONFIG.teacher_depth))
    assert result.move is not None  # a legal position always has a best move
    return result.move


def good_moves_within(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    margin_cp: int,
    depth: int | None = None,
    max_moves: int = 3,
) -> list[chess.Move]:
    """Return every move within ``margin_cp`` centipawns of the best move.

    Used by the SFT *diversity* variant: instead of teaching a single best move
    per position (a sharply-peaked, low-entropy prior that RL collapses easily),
    we teach the whole set of near-best moves so the model learns a *distribution*
    over good moves. Moves come back best-first, capped at ``max_moves``, and the
    list always contains at least the best move.

    Implemented with Stockfish's ``multipv`` so a single search yields the top
    lines and their scores. A fresh ``game`` sentinel forces ``ucinewgame`` for
    reproducibility, matching :func:`evaluate_cp`.
    """
    max_moves = max(1, max_moves)
    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=depth or CONFIG.teacher_depth),
        multipv=max_moves,
        game=object(),
    )
    if not infos:
        return []
    # Scores are from the side-to-move's view; the first line is the best move.
    best_cp = _score_to_cp(infos[0]["score"], board.turn)
    moves: list[chess.Move] = []
    for info in infos:
        pv = info.get("pv")
        if not pv:
            continue
        cp = _score_to_cp(info["score"], board.turn)
        if best_cp - cp <= margin_cp:
            moves.append(pv[0])
    return moves or [infos[0]["pv"][0]]


@dataclass
class ScoredMove:
    """One candidate move as Stockfish sees it: the move, its evaluation (in
    centipawns from the *side-to-move's* view), a forced-mate distance if any, and
    the principal variation (the engine's expected best line *starting with this
    move*). This is the structured ground truth the CoT reasoning-trace synthesizer
    turns into prose -- Stockfish supplies the numbers and the line, never the
    natural language (see :mod:`cot_data_pipeline`)."""

    move: chess.Move
    cp: int
    pv: list[chess.Move] = field(default_factory=list)
    mate: int | None = None


def top_moves_with_pv(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    k: int = 3,
    depth: int | None = None,
    pv_len: int = 6,
) -> list[ScoredMove]:
    """Return the top-``k`` moves for ``board``, each with its eval and PV.

    Uses a single ``multipv`` search so one analysis yields the best lines and
    their scores (best first). Each :class:`ScoredMove` carries the centipawn score
    from the side-to-move's perspective (positive = good for the side to move),
    the mate-in-N distance when the line is a forced mate, and up to ``pv_len``
    plies of the principal variation. A fresh ``game`` sentinel forces
    ``ucinewgame`` for reproducibility, matching :func:`evaluate_cp`.
    """
    k = max(1, k)
    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=depth or CONFIG.teacher_depth),
        multipv=k,
        game=object(),
    )
    out: list[ScoredMove] = []
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        pov = info["score"].pov(board.turn)
        out.append(
            ScoredMove(
                move=pv[0],
                cp=pov.score(mate_score=MATE_VALUE_CP),
                pv=list(pv[:pv_len]),
                mate=pov.mate(),
            )
        )
    return out


def evaluate_cp(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int | None = None) -> int:
    """Return the position's value in centipawns, from the side-to-move's view.

    This is the raw signal RL turns into rewards: did the position get better for
    the side that just moved?
    """
    # A fresh ``game`` sentinel forces ``ucinewgame`` (clears the transposition
    # table) so each evaluation depends only on the position -- not on whatever
    # this engine happened to analyse before. That keeps rewards reproducible and
    # lets a pool of engines return exactly what a single engine would, regardless
    # of the order boards are handed out.
    info = engine.analyse(
        board, chess.engine.Limit(depth=depth or CONFIG.teacher_depth), game=object()
    )
    return _score_to_cp(info["score"], board.turn)


def move_cp_loss(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    move: chess.Move,
    depth: int | None = None,
) -> int:
    """Centipawn loss of ``move`` vs the engine's best line, mover's view.

    ``evaluate_cp(board)`` is what the mover gets with best play; the negated
    eval after pushing ``move`` is what the mover actually got. The difference,
    floored at 0, is the standard cp-loss used to grade model moves (the same
    convention as :func:`evaluate.measure_move_quality` and the RL reward)."""
    d = depth or CONFIG.teacher_depth
    best = evaluate_cp(engine, board, depth=d)
    after = board.copy(stack=False)
    after.push(move)
    played = -evaluate_cp(engine, after, depth=d)
    return max(0, best - played)


def skill_move(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    skill_level: int,
    think_time: float = 0.05,
) -> chess.Move:
    """Pick a move at a *reduced* strength -- our opponent ladder.

    Stockfish exposes a ``Skill Level`` option from 0 (weakest) to 20
    (strongest). By evaluating the model against several rungs of this ladder we
    get a stable, reproducible strength estimate ("beats Skill Level 3, loses to
    5"), instead of a number that drifts with our hardware.

    We reconfigure the option, ask for a quick move, and (politely) reset it.
    """
    skill_level = max(0, min(20, skill_level))
    engine.configure({"Skill Level": skill_level})
    try:
        result = engine.play(board, chess.engine.Limit(time=think_time))
        assert result.move is not None
        return result.move
    finally:
        # Reset to default so a shared engine handle isn't left weakened.
        engine.configure({"Skill Level": 20})


class EnginePool:
    """A pool of Stockfish subprocesses for scoring many positions in parallel.

    RL scoring is embarrassingly parallel: a training step evaluates hundreds of
    independent positions (one baseline per group plus one per candidate move).
    A single engine does them one at a time; this pool spreads them across ``size``
    subprocesses and CPU cores.

    Determinism is preserved: each engine is pinned to a single search thread, and
    at a fixed depth single-threaded Stockfish is deterministic, so
    ``evaluate_many`` returns exactly what a serial loop of :func:`evaluate_cp`
    would -- just faster. Always use it as a context manager so the subprocesses
    are closed.
    """

    def __init__(self, size: int = 4, path: str | None = None):
        self.size = max(1, size)
        self._engines = [
            chess.engine.SimpleEngine.popen_uci(path or CONFIG.stockfish_path)
            for _ in range(self.size)
        ]
        for eng in self._engines:
            # Pin to one search thread: multi-threaded Stockfish is
            # non-deterministic, which would break parallel==serial equivalence.
            eng.configure({"Threads": 1})
        self._free: "queue.Queue" = queue.Queue()
        for eng in self._engines:
            self._free.put(eng)
        self._executor = ThreadPoolExecutor(max_workers=self.size)

    def _evaluate_one(self, board: chess.Board, depth: int) -> int:
        # Each task borrows an engine, so no two tasks ever touch one at once
        # (chess.engine.SimpleEngine is not safe for concurrent use).
        eng = self._free.get()
        try:
            # Fresh `game` sentinel -> ucinewgame -> cleared TT, so the result is
            # position-only and matches the serial `evaluate_cp` above exactly.
            info = eng.analyse(board, chess.engine.Limit(depth=depth), game=object())
            return _score_to_cp(info["score"], board.turn)
        finally:
            self._free.put(eng)

    def evaluate_many(self, boards: list[chess.Board], depth: int) -> list[int]:
        """Evaluate a list of boards in parallel; results align with the input."""
        return list(self._executor.map(lambda b: self._evaluate_one(b, depth), boards))

    def _top_moves_one(self, board: chess.Board, depth: int, k: int,
                       pv_len: int) -> list[ScoredMove]:
        eng = self._free.get()
        try:
            return top_moves_with_pv(eng, board, k=k, depth=depth, pv_len=pv_len)
        finally:
            self._free.put(eng)

    def top_moves_many(self, boards: list[chess.Board], depth: int, k: int = 1,
                       pv_len: int = 4) -> list[list[ScoredMove]]:
        """Parallel :func:`top_moves_with_pv`; results align with the input.

        One search per board yields both its evaluation *and* the best move, so
        a whole-game post-mortem (task #387's Lichess audit) needs a single
        pass: the eval of every position plus, for free, the refutation the
        opponent had after each move. Same determinism contract as
        :meth:`evaluate_many` -- one thread per engine, fresh ``game`` sentinel.
        Boards with no legal move (checkmate/stalemate) yield an empty list."""
        return list(self._executor.map(
            lambda b: self._top_moves_one(b, depth, k, pv_len), boards))

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for eng in self._engines:
            eng.quit()

    def __enter__(self) -> "EnginePool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


if __name__ == "__main__":
    # Smoke test: open Stockfish, evaluate the start position, get its best move.
    board = chess.Board()
    with open_engine() as eng:
        print("Stockfish path:", CONFIG.stockfish_path)
        print("Start eval (cp, side to move):", evaluate_cp(eng, board, depth=10))
        print("Best opening move:", best_move(eng, board, depth=10).uci())
        print("Skill-1 move:", skill_move(eng, board, skill_level=1).uci())
