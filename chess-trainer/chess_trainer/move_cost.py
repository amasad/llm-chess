"""
move_cost -- what one engine move actually costs
================================================

Task #439. Two-ply search buys strength with inference, so a rating gain has
to be quoted next to its **price**. This is the meter: every teacher-forced
scoring call the serving policy makes is counted here (calls, tokens,
positions scored), and each completed engine move records its wall clock.

Deliberately tiny and dependency-free so both :mod:`evaluate` (which does the
scoring) and :mod:`search` (which multiplies it) can import it without a
cycle, and so a bench can snapshot it without touching either.

Thread safety: the always-score picker fans its per-move echo calls out over a
thread pool and the ladder plays several boards concurrently, so every counter
is mutated under one lock. Wall clock is recorded *per move by the thread that
played it* and summed -- with concurrent boards the sum exceeds real elapsed
time, which is the right denominator for "seconds of engine time per move" but
not for "how long did the bench take".

Usage::

    from chess_trainer import move_cost

    move_cost.reset()
    ...                                  # play some games
    print(move_cost.snapshot())
    # {'moves': 812, 'scoring_calls': 24_360, 'calls_per_move': 30.0, ...}
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

_LOCK = threading.Lock()
_STATE: dict[str, float] = {}


def reset() -> None:
    """Zero every counter (call before the window you want to measure)."""
    with _LOCK:
        _STATE.clear()


def _bump(key: str, amount: float) -> None:
    with _LOCK:
        _STATE[key] = _STATE.get(key, 0.0) + amount


def record_scoring(calls: int, tokens: int = 0, positions: int = 1) -> None:
    """One teacher-forced scoring pass: ``calls`` completions scored over
    ``positions`` position(s), ``tokens`` prompt+completion tokens in total."""
    with _LOCK:
        _STATE["scoring_calls"] = _STATE.get("scoring_calls", 0.0) + calls
        _STATE["scoring_tokens"] = _STATE.get("scoring_tokens", 0.0) + tokens
        _STATE["positions_scored"] = _STATE.get("positions_scored", 0.0) + positions


def record_move(seconds: float, *, searched: bool = False) -> None:
    """One completed engine move, with the wall clock of the thread that
    played it. ``searched`` marks moves that actually ran the search (as
    opposed to falling back to the one-ply policy)."""
    with _LOCK:
        _STATE["moves"] = _STATE.get("moves", 0.0) + 1
        _STATE["move_seconds"] = _STATE.get("move_seconds", 0.0) + seconds
        if searched:
            _STATE["searched_moves"] = _STATE.get("searched_moves", 0.0) + 1


@contextmanager
def timed_move(*, searched_flag: dict | None = None):
    """Time one engine move and record it, even if the move path raises.

    ``searched_flag`` is an optional dict the body can set
    (``flag["searched"] = True``) once it knows search actually ran -- the
    caller often only finds out after the fact (budget overrun, fallback).
    """
    flag = searched_flag if searched_flag is not None else {}
    t0 = time.monotonic()
    try:
        yield flag
    finally:
        record_move(time.monotonic() - t0, searched=bool(flag.get("searched")))


def snapshot() -> dict:
    """Current counters plus the per-move rates a verdict should quote."""
    with _LOCK:
        s = dict(_STATE)
    moves = s.get("moves", 0.0)
    out = {
        "moves": int(moves),
        "searched_moves": int(s.get("searched_moves", 0.0)),
        "scoring_calls": int(s.get("scoring_calls", 0.0)),
        "scoring_tokens": int(s.get("scoring_tokens", 0.0)),
        "positions_scored": int(s.get("positions_scored", 0.0)),
        "move_seconds": round(s.get("move_seconds", 0.0), 2),
    }
    if moves:
        out["calls_per_move"] = round(s.get("scoring_calls", 0.0) / moves, 2)
        out["tokens_per_move"] = round(s.get("scoring_tokens", 0.0) / moves, 1)
        out["seconds_per_move"] = round(s.get("move_seconds", 0.0) / moves, 3)
        out["positions_per_move"] = round(
            s.get("positions_scored", 0.0) / moves, 2
        )
    return out
