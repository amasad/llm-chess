"""Tests for the dense enumerate-and-score CoT format, parser, validator,
and enumeration-accuracy metric."""

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer.chess_core import (
    dense_argmax,
    parse_dense_trace,
    render_dense_completion,
    render_dense_prompt,
)
from chess_trainer.dense_data_pipeline import DenseRowError, build_example
from chess_trainer.dense_eval import EnumerationReport


def _scored_for(board: chess.Board) -> list[tuple[str, int]]:
    """Deterministic fake buckets covering exactly the legal set."""
    ucis = sorted(m.uci() for m in board.legal_moves)
    return [(u, i % 26) for i, u in enumerate(ucis)]


def test_round_trip_startpos():
    board = chess.Board()
    scored = _scored_for(board)
    completion = render_dense_completion(scored)
    trace = parse_dense_trace(completion)
    legal = {m.uci() for m in board.legal_moves}
    assert trace.listed_ucis == legal
    assert len(trace.moves) == len(legal)
    assert trace.malformed_lines == 0
    assert trace.final_uci == dense_argmax(sorted(scored))
    # Lines are in ascending UCI order.
    assert [u for u, _ in trace.moves] == sorted(u for u, _ in trace.moves)


def test_render_sorts_any_input_order():
    board = chess.Board()
    scored = list(reversed(_scored_for(board)))
    trace = parse_dense_trace(render_dense_completion(scored))
    assert [u for u, _ in trace.moves] == sorted(u for u, _ in trace.moves)


def test_argmax_tiebreak_is_first_in_order():
    scored = [("a2a3", 5), ("b2b3", 9), ("c2c3", 9)]
    assert dense_argmax(scored) == "b2b3"


def test_argmax_empty_raises():
    with pytest.raises(ValueError):
        dense_argmax([])


def test_parser_strict_on_malformed_lines():
    text = "\ne2e4:S\nnot a move line\ng1f3:9\ne7e5:s\n<move>e2e4</move>"
    trace = parse_dense_trace(text)
    assert trace.moves == [("e2e4", chess_core.letter_to_bucket("S"))]
    assert trace.malformed_lines == 3  # junk line, digit score, lowercase score
    assert trace.final_uci == "e2e4"


def test_parser_missing_tag():
    trace = parse_dense_trace("\ne2e4:S\ng1f3:R\n")
    assert trace.final_uci is None
    assert len(trace.moves) == 2


def test_parser_handles_stop_stripped_closing_tag():
    trace = parse_dense_trace("\ne2e4:S\n<move>e2e4")
    assert trace.final_uci == "e2e4"


def test_prompt_contains_fen_and_side():
    board = chess.Board()
    board.push_uci("e2e4")
    p = render_dense_prompt(board)
    assert board.fen() in p
    assert "Side to move: black" in p
    assert "Moves so far: e2e4" in p


class _FakeEngine:
    """analyse() stub returning multipv infos for exactly the legal set,
    optionally dropping moves to trigger the coverage hard-fail."""

    def __init__(self, drop: int = 0):
        self.drop = drop

    def analyse(self, board, limit, multipv=None, game=None):
        import chess.engine as ce

        infos = []
        moves = list(board.legal_moves)[: len(list(board.legal_moves)) - self.drop]
        for i, m in enumerate(moves):
            score = ce.PovScore(ce.Cp(100 - i), board.turn)
            infos.append({"pv": [m], "score": score})
        return infos


def test_build_example_validates_and_is_argmax_consistent():
    fen = chess.Board().fen()
    ex = build_example(_FakeEngine(), fen, depth=1)
    board = chess.Board(fen)
    trace = parse_dense_trace(ex.completion)
    assert trace.listed_ucis == {m.uci() for m in board.legal_moves}
    assert ex.best_move == trace.final_uci == dense_argmax(trace.moves)
    assert ex.prompt == render_dense_prompt(board)


def test_build_example_hard_fails_on_missing_coverage():
    with pytest.raises(DenseRowError):
        build_example(_FakeEngine(drop=3), chess.Board().fen(), depth=1)


def test_enumeration_metrics_math():
    rep = EnumerationReport(
        positions=2,
        precisions=[1.0, 0.5],
        recalls=[1.0, 0.25],
        exact_sets=1,
        parseable_finals=2,
        legal_finals=1,
        argmax_consistent=1,
        malformed_line_total=1,
        line_total=10,
        completion_tokens=[100, 300],
    )
    m = rep.as_metrics()
    assert m["list_precision"] == 0.75
    assert m["list_recall"] == 0.625
    assert m["exact_set_rate"] == 0.5
    assert m["final_legal_rate"] == 0.5
    assert m["malformed_line_rate"] == 0.1
    assert m["median_completion_tokens"] == 200


def test_gate_verdict():
    from chess_trainer.dense_benchmark import gate_verdict

    ok, text = gate_verdict({"list_recall": 0.9}, {"completion_rate": 0.10})
    assert ok and "GO" in text
    ok, _ = gate_verdict({"list_recall": 0.1}, {"completion_rate": 0.5})
    assert not ok
    ok, _ = gate_verdict({"list_recall": 0.9}, {"completion_rate": 0.05})
    assert not ok
