"""The production replay audit for the adjudication fix (task #543).

``draw_audit`` replays recorded live games and classifies every draw, so
"zero thrown wins by lookahead claim since the deploy" is a one-command
check. These tests pin the classifier on the known production cases and the
gate semantics of ``--since``.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import draw_audit, run_status

# The production game drawn 2026-08-07 at +14 material by the lookahead
# claim -- the positive control (same moves as test_settled_outcome).
_THROWN_GAME = (
    "b1c3 d7d5 c3d5 d8d5 c2c3 e7e5 d2d3 c7c5 c1g5 b8c6 g5d8 e8d8 a1c1 g8f6 "
    "d1a4 c8d7 a4h4 d5a2 h4f6 g7f6 h2h4 a2b2 c1d1 b2c3 d1d2 c3a1 d2d1 a1c3 "
    "d1d2 c3a1 d2d1"
).split()


def _row(**over):
    row = {
        "event": "game_finished",
        "moves": list(_THROWN_GAME),
        "result": "draw",
        "termination": "threefold_repetition",
        "our_color": "black",
        "outcome": "draw",
        "ts": "2026-08-07T01:47:55Z",
        "checkpoint": "x",
        "run": "webapp_games",
    }
    row.update(over)
    return row


def test_prod_thrown_win_is_flagged():
    info = draw_audit.classify_draw(_row())
    assert info["classification"] == draw_audit.THROWN
    assert info["mover_is_engine"] is True
    assert info["winning"] and "material" in info["winning_reason"]
    assert info["non_drawing_moves"] == 41


def test_actual_third_occurrence_is_settled_not_thrown():
    # One more repeating move: the draw genuinely happened on the board.
    info = draw_audit.classify_draw(_row(moves=_THROWN_GAME + ["a1c3"]))
    assert info["classification"] == "settled_draw_guard_bypassed"
    assert info["final_move"] == "a1c3"


def test_stalemate_is_out_of_scope():
    info = draw_audit.classify_draw(_row(termination="stalemate"))
    assert info["classification"] == "other_draw"


def test_corrupt_moves_fail_loud():
    with pytest.raises(ValueError):
        draw_audit.classify_draw(_row(moves=["e2e4", "e2e4"]))


def test_since_gate_passes_when_thrown_wins_predate_cutoff(tmp_path, monkeypatch):
    log = tmp_path / "webapp_games.bench.jsonl"
    log.write_text(json.dumps(_row()) + "\n")
    monkeypatch.setattr(run_status, "bench_log_path", lambda run: str(log))

    ungated = draw_audit.audit("webapp_games")
    assert ungated["verdict"] == "FAIL"
    assert ungated["thrown_wins_by_lookahead_claim"] == 1

    gated = draw_audit.audit("webapp_games", since="2026-08-09T04:24:21Z")
    assert gated["verdict"] == "PASS"
    assert gated["gated_draws"] == 0
    # The pre-cutoff record is still classified and reported.
    assert gated["draws"] == 1
