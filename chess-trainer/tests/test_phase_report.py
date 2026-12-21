"""Task #441: per-phase bench splits and the handoff clustering check."""

from __future__ import annotations

import json

from chess_trainer import phase_report as prp


def _game(move_records, moves=None, result="forfeit"):
    return {"result": result, "moves": moves or [], "move_records": move_records}


def _rec(ply, phase, cp_loss):
    return {"ply": ply, "phase": phase, "cp_loss": cp_loss}


def test_split_by_phase_buckets_moves_and_rates():
    games = [_game([
        _rec(2, "opening", 0), _rec(4, "opening", 150),
        _rec(30, "middlegame", 10), _rec(32, "middlegame", 20),
        _rec(80, "endgame", 400),
    ])]
    split = prp.split_by_phase(games)
    assert split["opening"]["scored_moves"] == 2
    assert split["opening"]["blunder_rate"] == 0.5
    assert split["middlegame"]["blunder_rate"] == 0.0
    assert split["middlegame"]["mean_cp_loss"] == 15.0
    assert split["endgame"]["severe_blunder_rate"] == 1.0
    assert split["_meta"]["games_with_records"] == 1


def test_split_reports_games_without_records_instead_of_dropping_them():
    """A bench that predates per-move records must be visibly empty, not
    silently reported as a clean split over nothing."""
    split = prp.split_by_phase([_game([]), _game([_rec(2, "opening", 0)])])
    assert split["_meta"] == {
        "games_with_records": 1, "games_without_records": 1,
        "boundaries": split["_meta"]["boundaries"]}
    assert split["endgame"]["blunder_rate"] is None


def test_compare_phase_splits_calls_beat_match_lose():
    def split(rate, n=400):
        return {"endgame": {"scored_moves": n, "blunders": int(rate * n),
                            "blunder_rate": rate, "mean_cp_loss": 100.0}}

    beat = prp.compare_phase_splits(split(0.05), split(0.25), "endgame")
    assert beat["verdict"] == "beat"
    assert beat["blunder_rate_delta"] == -0.2

    lose = prp.compare_phase_splits(split(0.25), split(0.05), "endgame")
    assert lose["verdict"] == "lose"

    match = prp.compare_phase_splits(split(0.20), split(0.21), "endgame")
    assert match["verdict"] == "match"
    assert match["noise_band"] > 0


def test_compare_phase_splits_flags_an_unmeasurable_phase():
    empty = {"opening": {"scored_moves": 0, "blunders": 0,
                         "blunder_rate": None, "mean_cp_loss": None}}
    out = prp.compare_phase_splits(empty, empty, "opening")
    assert out["verdict"] == "insufficient"


def test_handoff_profile_finds_the_seam_from_the_move_list():
    """A real game: the phase timeline is recovered by replaying the moves,
    so the handoff plies are the plies the router would switch weights at."""
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]
    recs = [_rec(0, "opening", 0), _rec(2, "opening", 0), _rec(4, "opening", 0)]
    prof = prp.handoff_profile(_game(recs, moves) and [_game(recs, moves)])
    # A six-ply opening never leaves the opening: no handoff at all.
    assert prof["handoffs"] == 0
    assert prof["no_handoff_games"]["scored_moves"] == 3
    assert prof["clusters_at_handoff"] is None


def test_handoff_profile_separates_near_from_far():
    # Force a timeline with one handoff by pinning the phases directly:
    # a long game that crosses out of the opening window at ply 20.
    moves = ["b1c3", "b8c6", "c3b1", "c6b8"] * 8  # 32 quiet plies, no captures
    recs = [_rec(p, "opening" if p < 20 else "middlegame",
                 300 if abs(p - 20) <= 2 else 0)
            for p in range(0, 32, 2)]
    prof = prp.handoff_profile([_game(recs, moves)])
    assert prof["handoffs"] >= 1
    assert prof["near"]["scored_moves"] > 0
    assert prof["far"]["scored_moves"] > 0
    # Blunders were placed only near the seam.
    assert prof["near"]["blunder_rate"] > prof["far"]["blunder_rate"]
    assert prof["clusters_at_handoff"] is True
    assert set(prof["by_distance"]) <= {"-2", "-1", "0", "1", "2"}


def test_load_games_skips_the_archive_header(tmp_path):
    p = tmp_path / "bench.games.archive.jsonl"
    p.write_text("\n".join([
        json.dumps({"ckpt": "abc"}),
        json.dumps({"result": "win", "moves": [], "move_records": []}),
        "",
        json.dumps({"result": "forfeit", "moves": [], "move_records": []}),
    ]) + "\n")
    assert len(prp.load_games(str(p))) == 2
    assert prp.load_games(str(tmp_path / "missing.jsonl")) == []


def test_report_for_archives_pools_files(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text(json.dumps(_game([_rec(2, "opening", 0)])) + "\n")
    b = tmp_path / "b.jsonl"
    b.write_text(json.dumps(_game([_rec(80, "endgame", 500)])) + "\n")
    rep = prp.report_for_archives([str(a), str(b)])
    assert rep["games"] == 2
    assert rep["by_phase"]["endgame"]["severe_blunders"] == 1
