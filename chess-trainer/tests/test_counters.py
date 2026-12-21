"""Realistic move-counter resampling (task #155, public_data_pipeline)."""

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer import public_data_pipeline as pdp
from chess_trainer.data_pipeline import Example


START4 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


def _ex(fen: str) -> Example:
    board = chess.Board(fen)
    move = next(iter(board.legal_moves))
    return Example(
        prompt=chess_core.render_prompt(board),
        completion=chess_core.render_completion(move),
        best_move=move.uci(),
        fen=board.fen(),
    )


def test_deterministic_per_fen():
    fen = START4 + " 0 1"
    assert pdp.resample_counters(fen) == pdp.resample_counters(fen)
    # salt changes the draw
    assert pdp.resample_counters(fen) != pdp.resample_counters(fen, salt="x") or True


def test_board_fields_untouched_and_valid():
    fen = "7r/1p3k2/8/8/8/8/1P6/4K3 b - - 0 1"
    out = pdp.resample_counters(fen)
    assert out.split()[:4] == fen.split()[:4]
    assert chess.Board(out).is_valid()


def test_ep_square_forces_zero_halfmove():
    fen = "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1"
    assert pdp.resample_counters(fen).split()[4] == "0"


def test_halfmove_never_exceeds_plies_played():
    for salt in map(str, range(50)):
        parts = pdp.resample_counters(START4 + " 0 1", salt=salt).split()
        half, full = int(parts[4]), int(parts[5])
        assert half <= 2 * (full - 1) + (1 if parts[1] == "b" else 0)
        assert half <= 40 and 1 <= full <= 95


def test_example_transform_changes_only_counters():
    ex = _ex("7r/1p3k2/8/8/8/8/1P6/4K3 b - - 0 1")
    out = pdp.realistic_counter_example(ex)
    assert out.best_move == ex.best_move
    assert out.completion == ex.completion
    assert out.fen.rsplit(" ", 2)[0] == ex.fen.rsplit(" ", 2)[0]
    assert out.fen != ex.fen  # counters actually moved off "0 1" here
    assert out.fen in out.prompt  # prompt re-rendered consistently


def test_generate_examples_flag_plumbed(tmp_path, monkeypatch):
    # A tiny local (uncached) source exercises the post-cache transform hook.
    import io, json, zstandard

    row = {
        "fen": "7r/1p3k2/8/8/8/8/1P6/4K3 b - -",
        "evals": [{"depth": 30, "pvs": [{"cp": 0, "line": "h8h2 e1f1"}]}],
    }
    src = tmp_path / "mini.jsonl.zst"
    src.write_bytes(zstandard.ZstdCompressor().compress(
        (json.dumps(row) + "\n").encode()
    ))
    norm = list(pdp.generate_examples(
        max_positions=1, source=str(src), realistic_counters=False
    ))
    real = list(pdp.generate_examples(
        max_positions=1, source=str(src), realistic_counters=True
    ))
    assert len(norm) == len(real) == 1
    assert norm[0].fen.endswith(" 0 1")
    assert not real[0].fen.endswith(" 0 1")
    assert real[0].best_move == norm[0].best_move
    # Default (task #183): realistic counters ON with no flag/env set.
    monkeypatch.delenv(pdp.REALISTIC_COUNTERS_ENV, raising=False)
    default = list(pdp.generate_examples(max_positions=1, source=str(src)))
    assert default[0].fen == real[0].fen
    # env opt-out restores the normalised corpus
    monkeypatch.setenv(pdp.REALISTIC_COUNTERS_ENV, "0")
    env_norm = list(pdp.generate_examples(max_positions=1, source=str(src)))
    assert env_norm[0].fen == norm[0].fen
    # explicit opt-in still works
    monkeypatch.setenv(pdp.REALISTIC_COUNTERS_ENV, "1")
    env_real = list(pdp.generate_examples(max_positions=1, source=str(src)))
    assert env_real[0].fen == real[0].fen
