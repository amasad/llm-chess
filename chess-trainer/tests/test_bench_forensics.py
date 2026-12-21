"""Task #380: bench per-game records are archived (not deleted) on success and
the forensics script can replay them to explain draws afterwards."""

import json
import os

import chess

from chess_trainer import bench_forensics as bf
from chess_trainer import campaign_resume as cr


# ---------------------------------------------------------------------------
# campaign_resume: archive instead of delete
# ---------------------------------------------------------------------------
def test_archive_path_twin():
    assert (cr.bench_games_archive_path("/x/wb.greedy.json.games.jsonl")
            == "/x/wb.greedy.json.games.archive.jsonl")
    assert (cr.bench_games_archive_path("/x/odd.name")
            == "/x/odd.name.archive.jsonl")


def test_archive_moves_live_cache_and_replaces_old_archive(tmp_path):
    p = str(tmp_path / "wb.greedy.json.games.jsonl")
    cr.append_bench_game(p, "x/ck1", {"result": "win"})
    cr.archive_bench_games(p)
    dest = cr.bench_games_archive_path(p)
    assert not os.path.exists(p)          # resume path sees no live cache
    assert cr.load_bench_games(p, "x/ck1") == []
    _, recs = bf.load_records(dest)
    assert [r["result"] for r in recs] == ["win"]

    # A later bench of a different checkpoint replaces the archive.
    cr.append_bench_game(p, "x/ck2", {"result": "draw"})
    cr.archive_bench_games(p)
    ckpt, recs = bf.load_records(dest)
    assert ckpt == "x/ck2"
    assert [r["result"] for r in recs] == ["draw"]


def test_archive_merges_across_a_resume_no_games_lost(tmp_path):
    """Task #400: archive, resume, archive again -> every game survives.

    The task-#386 failure mode: the greedy half archived its games, the
    workflow was reaped, and the resumed run archived only the post-restart
    games -- os.replace threw away the earlier archive."""
    p = str(tmp_path / "wb.greedy.json.games.jsonl")
    for i in range(3):
        cr.append_bench_game(p, "x/ck1", {"result": "win", "game_index": i})
    cr.archive_bench_games(p)
    # Reap + resume: the live cache starts over and (after replaying the
    # archive-superseded games elsewhere) holds only later games, including a
    # replay of game 2 with a newer record (live wins ties).
    cr.append_bench_game(p, "x/ck1", {"result": "draw", "game_index": 2})
    cr.append_bench_game(p, "x/ck1", {"result": "loss", "game_index": 3})
    cr.archive_bench_games(p)
    dest = cr.bench_games_archive_path(p)
    ckpt, recs = bf.load_records(dest)
    assert ckpt == "x/ck1"
    assert [(r["game_index"], r["result"]) for r in recs] == [
        (0, "win"), (1, "win"), (2, "draw"), (3, "loss")]
    assert not os.path.exists(p)  # live cache consumed


def test_archive_merge_falls_back_to_position_for_old_records(tmp_path):
    p = str(tmp_path / "wb.games.jsonl")
    # Pre-#400 records carry no game_index: position stands in for it.
    cr.append_bench_game(p, "x/ck1", {"result": "win"})
    cr.append_bench_game(p, "x/ck1", {"result": "draw"})
    cr.archive_bench_games(p)
    cr.append_bench_game(p, "x/ck1", {"result": "loss"})  # replays game 0
    cr.archive_bench_games(p)
    _, recs = bf.load_records(cr.bench_games_archive_path(p))
    assert [r["result"] for r in recs] == ["loss", "draw"]


def test_forensics_prefers_game_index_over_file_position():
    # 1.e4 e5 2.Nf3 Qh4?? 3.Nxh4: whoever is white ends up a queen. A merged
    # archive can start at an odd game_index, so colour must come from it.
    won = _uci_line(["e4", "e5", "Nf3", "Qh4", "Nxh4", "Nc6", "Nf3"])
    stats = bf.conversion_stats([{"result": "draw", "moves": won,
                                  "game_index": 2}])  # even index => white
    assert stats["reached_winning"] == 1
    flipped = bf.conversion_stats([{"result": "draw", "moves": won,
                                    "game_index": 3}])
    assert flipped["reached_winning"] == 0


def test_archive_missing_live_cache_is_noop(tmp_path):
    p = str(tmp_path / "none.games.jsonl")
    cr.archive_bench_games(p)  # no live cache, no archive created
    assert not os.path.exists(cr.bench_games_archive_path(p))


# ---------------------------------------------------------------------------
# forensics: replay + draw-mechanism classification
# ---------------------------------------------------------------------------
def _uci_line(sans: list[str]) -> list[str]:
    board = chess.Board()
    out = []
    for san in sans:
        mv = board.parse_san(san)
        out.append(mv.uci())
        board.push(mv)
    return out


def test_classify_threefold_claim():
    # Shuffle knights back and forth to a claimable threefold repetition.
    moves = _uci_line(["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"])
    board = bf.replay(moves)
    assert bf.classify_end(board, "draw") == "threefold repetition (claimed)"


def test_classify_stalemate_and_checkmate():
    # Fastest stalemate (Sam Loyd line).
    stale = _uci_line(["e3", "a5", "Qh5", "Ra6", "Qxa5", "h5", "Qxc7", "Rah6",
                       "h4", "f6", "Qxd7+", "Kf7", "Qxb7", "Qd3", "Qxb8", "Qh7",
                       "Qxc8", "Kg6", "Qe6"])
    assert bf.classify_end(bf.replay(stale), "draw") == "stalemate"
    mate = _uci_line(["f3", "e5", "g4", "Qh4#"])
    assert bf.classify_end(bf.replay(mate), "loss") == "checkmate"


def test_classify_forfeit_and_ply_cap():
    board = bf.replay(_uci_line(["e4", "e5"]))
    assert bf.classify_end(board, "illegal") == "forfeit (illegal move)"
    assert bf.classify_end(board, "draw") == "max-plies cap"


def test_material_balance_pov():
    board = chess.Board()
    board.remove_piece_at(chess.D8)  # black loses the queen
    assert bf.material_balance(board, from_white=True) == 9
    assert bf.material_balance(board, from_white=False) == -9


# ---------------------------------------------------------------------------
# forensics: conversion tally (task #386)
# ---------------------------------------------------------------------------
def test_conversion_counts_mate_delivery_and_misses():
    played = {"result": "win", "model_is_white": True,
              "moves": _uci_line(["e4", "f6", "d4", "g5", "Qh5#"])}
    missed = {"result": "draw", "model_is_white": True,
              "moves": _uci_line(["e4", "f6", "d4", "g5", "Nc3"])}
    stats = bf.conversion_stats([played, missed])
    assert stats["mate_in_one_offered"] == 2   # one ply in each game
    assert stats["mate_in_one_played"] == 1
    assert stats["mate_in_one_rate"] == 0.5
    # Neither game was ever materially winning, so conversion is undefined.
    assert stats["reached_winning"] == 0
    assert stats["conversion_rate"] is None


def test_conversion_flags_a_draw_from_a_winning_position():
    # 1.e4 e5 2.Nf3 Qh4?? 3.Nxh4 leaves the model (white) up a queen.
    won_material = _uci_line(["e4", "e5", "Nf3", "Qh4", "Nxh4", "Nc6", "Nf3"])
    stats = bf.conversion_stats(
        [{"result": "draw", "model_is_white": True, "moves": won_material}])
    assert stats["reached_winning"] == 1
    assert stats["drew_from_winning"] == 1
    assert stats["conversion_rate"] == 0.0
    assert stats["median_model_moves_after_crushing"] == 0
    # Colour matters: the same moves from black's point of view are a loss
    # of material, never a missed conversion.
    flipped = bf.conversion_stats(
        [{"result": "draw", "model_is_white": False, "moves": won_material}])
    assert flipped["reached_winning"] == 0


def test_conversion_ignores_unreplayable_records():
    assert bf.conversion_stats([{"result": "win", "plies": 30}]) == {
        "replayed_games": 0, "reached_winning": 0, "won_from_winning": 0,
        "drew_from_winning": 0, "lost_from_winning": 0, "conversion_rate": None,
        "mate_in_one_offered": 0, "mate_in_one_played": 0,
        "mate_in_one_rate": None, "stalemates_while_ahead": 0,
        "draws_while_winning": 0, "median_model_moves_after_crushing": None,
    }


def test_analyze_end_to_end(tmp_path, capsys):
    p = str(tmp_path / "wb.games.archive.jsonl")
    draw = _uci_line(["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"])
    with open(p, "w") as f:
        f.write(json.dumps({"ckpt": "x/ck"}) + "\n")
        f.write(json.dumps({"result": "draw", "plies": len(draw), "moves": draw,
                            "model_is_white": True}) + "\n")
        f.write(json.dumps({"result": "loss", "plies": 30}) + "\n")  # pre-#380
    bf.analyze(p)
    out = capsys.readouterr().out
    assert "threefold repetition (claimed)" in out
    assert "unreplayable: 1" in out
    assert "balanced" in out
