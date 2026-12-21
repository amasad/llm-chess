"""Frozen live conversion pack and standalone checkpoint gate."""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import conversion_gate as gate
from chess_trainer.engine_policy import PolicyConfig


def _moves(sans: list[str]) -> list[str]:
    board = chess.Board()
    out = []
    for san in sans:
        move = board.parse_san(san)
        out.append(move.uci())
        board.push(move)
    return out


def _game(gid: str, moves: list[str], **over) -> dict:
    row = {
        "game_id": gid,
        "url": f"https://lichess.org/{gid}",
        "ts": f"2026-08-20T00:00:0{gid[-1]}Z",
        "opponent": "deterministic-bot",
        "rated": True,
        "speed": "blitz",
        "our_color": "white",
        "outcome": "loss",
        "status": "resign",
        "moves": moves,
        "checkpoint_id": "shipped",
        "policy": {"always_score": True, "finishing_guards": "mate+draw"},
    }
    row.update(over)
    return row


def _evals(n: int, *, pre: int = 500, post_from_us: int = 0) -> list[dict]:
    rows = [{"cp": 0, "mate": None, "best": None} for _ in range(n + 1)]
    rows[0] = {"cp": pre, "mate": None, "best": "e2e4"}
    # Position 1 is the opponent's view, hence the sign flip.
    rows[1] = {"cp": -post_from_us, "mate": None, "best": "e7e5"}
    return rows


def _pack(rows: list[dict]) -> dict:
    return {
        "schema": gate.PACK_SCHEMA,
        "version": gate.PACK_VERSION,
        "positions_sha256": gate._sha(rows),
        "thresholds": {"stockfish_depth": 12},
        "positions": rows,
        "holdout": {},
    }


def _valid_pack_doc() -> dict:
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    return _pack([{
        "id": "valid",
        "history_uci": [],
        "fen": board.fen(),
        "legal_moves": {uci: 0 for uci in legal},
    }])


def _policy(**over) -> PolicyConfig:
    values = {
        "always_score": True,
        "opening_variance": False,
        "opening_plies": 12,
        "opening_margin": 1.0,
        "mate_guard": True,
        "draw_guard": True,
        "draw_guard_material": 4.0,
        "draw_guard_confine": 2,
        "hang_guard": False,
        "search": False,
        "ensemble": False,
    }
    values.update(over)
    return PolicyConfig(**values)


def test_extracts_exact_pre_blunder_position_with_provenance():
    moves = _moves(["e4", "e5", "Nf3"])
    game = _game("g1", moves)
    rows, stats = gate.extract_failures(
        [game], {"g1": _evals(len(moves), pre=500, post_from_us=0)}
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["history_uci"] == []
    assert row["game_moves_uci"] == moves
    assert row["fen"] == chess.Board().fen()
    assert row["played_move"] == "e2e4"
    assert row["stockfish_best_move"] == "e2e4"
    assert row["played_cp_loss"] == 500
    assert row["checkpoint_id"] == "shipped"
    assert row["policy_key"].startswith("always_score")
    assert row["outcome"] == "loss"
    assert stats["qualifying_moves"] == 1


def test_display_path_keeps_project_sources_machine_independent():
    assert gate._display_path(gate.DEFAULT_BENCH_PATH) == (
        "artifacts/runs/lichess_bot.bench.jsonl"
    )


def test_build_fails_closed_when_latest_window_cache_is_incomplete(tmp_path):
    moves = _moves(["e4"])
    row = {
        "event": "game_finished",
        **_game("missing-cache", moves),
    }
    bench = tmp_path / "bench.jsonl"
    bench.write_text(json.dumps(row) + "\n")
    with pytest.raises(gate.PackError, match="not fully analysed"):
        gate.build_pack(
            bench_path=bench,
            cache_dir=tmp_path / "cache",
            out_path=tmp_path / "pack.json",
            max_games=1,
        )


def test_threshold_is_plus_100_through_plus_900_and_loss_at_least_300():
    moves = _moves(["e4"])
    games = [_game(f"g{i}", moves, opponent=f"bot-{i}") for i in range(5)]
    evals = {
        "g0": _evals(1, pre=99, post_from_us=-1000),
        "g1": _evals(1, pre=100, post_from_us=-200),
        "g2": _evals(1, pre=900, post_from_us=600),
        "g3": _evals(1, pre=901, post_from_us=-1000),
        "g4": _evals(1, pre=500, post_from_us=201),
    }
    qualified = set()
    for game in games:
        rows, _ = gate.extract_failures([game], {game["game_id"]: evals[game["game_id"]]})
        qualified.update(r["game_id"] for r in rows)
    assert qualified == {"g1", "g2"}


def test_one_worst_failure_per_game_and_replays_do_not_inflate_pack():
    moves = _moves(["e4", "e5", "Nf3"])
    game = _game("g1", moves)
    ev = _evals(len(moves), pre=500, post_from_us=100)
    ev[2] = {"cp": 800, "mate": None, "best": "g1f3"}
    ev[3] = {"cp": 200, "mate": None, "best": None}
    replay = _game("g2", moves)
    rows, stats = gate.extract_failures([game, replay], {"g1": ev, "g2": ev})
    assert len(rows) == 1
    assert rows[0]["ply"] == 3  # the 600cp failure, not the earlier 400cp one
    assert stats["qualifying_moves"] == 4
    assert sum(stats["dropped_duplicates"].values()) == 1


def test_repeated_deterministic_opponent_line_is_deduplicated():
    a_moves = _moves(["e4", "e5", "Nf3"])
    b_moves = _moves(["d4", "e5", "Nf3"])
    a = _game("g1", a_moves, opponent="same-bot")
    b = _game("g2", b_moves, opponent="same-bot")
    a_evals = [{"cp": 0, "mate": None, "best": None} for _ in range(4)]
    b_evals = [{"cp": 0, "mate": None, "best": None} for _ in range(4)]
    a_evals[2] = {"cp": 500, "mate": None, "best": "g1f3"}
    a_evals[3] = {"cp": 0, "mate": None, "best": None}
    b_evals[2] = {"cp": 600, "mate": None, "best": "g1f3"}
    b_evals[3] = {"cp": 0, "mate": None, "best": None}
    rows, stats = gate.extract_failures(
        [a, b],
        {"g1": a_evals, "g2": b_evals},
    )
    assert len(rows) == 1
    assert stats["dropped_duplicates"]["opponent_line"] == 1


def test_holdout_filter_blocks_game_position_replay_and_opponent_line():
    fen = chess.Board().fen()
    pack = {
        "holdout": {
            "game_ids": ["eval-game"],
            "position_fingerprints": [gate.position_fingerprint(fen)],
            "source_game_fingerprints": ["exact"],
            "opponent_line_fingerprints": ["line"],
        }
    }
    rows = [
        {"game_id": "eval-game", "fen": "other w - - 0 1"},
        {"game_id": "x", "fen": fen},
        {"game_id": "y", "fen": "other w - - 0 1",
         "source_game_fingerprint": "exact"},
        {"game_id": "z", "fen": "other w - - 0 1",
         "opponent_line_fingerprint": "line"},
        {"game_id": "keep", "fen": "other w - - 0 1"},
    ]
    kept, removed = gate.exclude_holdouts(rows, pack)
    assert [r["game_id"] for r in kept] == ["keep"]
    assert removed == {
        "game_id": 1, "position": 1, "exact_game": 1, "opponent_line": 1
    }


def test_score_uses_full_legal_rank_but_shipped_guard_choice(monkeypatch):
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    best = legal[1]
    labels = {u: 201 for u in legal}
    labels[best] = 700
    row = {
        "id": "p1", "game_id": "g1", "ply": 1,
        "history_uci": [], "fen": board.fen(),
        "played_move": legal[0], "stockfish_best_move": best,
        "pre_cp": 500, "legal_moves": labels,
    }
    monkeypatch.setattr(
        "chess_trainer.evaluate.finishing_guard_keep",
        lambda _board, _candidates: [0, 1],
    )
    # Model's raw order: legal[2] first (guard removes it), legal[0] second,
    # Stockfish best third. Shipped choice is legal[0].
    scores = [0.0] * len(legal)
    scores[2], scores[0], scores[1] = 3.0, 2.0, 1.0
    metrics = gate.score_pack(
        _pack([row]), lambda _b: (legal, scores), policy_config=_policy()
    )
    rec = metrics["per_position"][0]
    assert rec["chosen_move"] == legal[0]
    assert rec["best_move_model_rank"] == 3
    assert metrics["full_legal_set_ranking"]["stockfish_best_top3_rate"] == 1.0
    assert metrics["advantage_retention"]["held_rate"] == 1.0
    assert metrics["severe_blunder_avoidance"]["rate"] == 1.0


def test_score_rejects_partial_legal_set():
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    row = {
        "id": "p1", "game_id": "g1", "ply": 1,
        "history_uci": [], "fen": board.fen(),
        "played_move": legal[0], "stockfish_best_move": legal[0],
        "pre_cp": 500, "legal_moves": {u: 100 for u in legal},
    }
    with pytest.raises(gate.PackError, match="complete legal set"):
        gate.score_pack(
            _pack([row]),
            lambda _b: (legal[:-1], [0.0] * 19),
            policy_config=_policy(),
        )


def test_load_pack_verifies_content_hash_and_complete_labels(tmp_path):
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    row = {
        "id": "p1", "history_uci": [], "fen": board.fen(),
        "legal_moves": {u: 0 for u in legal},
    }
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(_pack([row])))
    assert gate.load_pack(path)["positions"][0]["id"] == "p1"
    doc = json.loads(path.read_text())
    doc["positions"][0]["legal_moves"].pop(legal[0])
    path.write_text(json.dumps(doc))
    with pytest.raises(gate.PackError, match="content hash"):
        gate.load_pack(path)


def test_candidate_cannot_overwrite_or_run_without_baseline(tmp_path):
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(json.dumps(_valid_pack_doc()))
    baseline_path = tmp_path / "baseline.json"
    with pytest.raises(gate.PackError, match="refusing to overwrite"):
        gate.score_checkpoint(
            "candidate",
            pack_path=pack_path,
            baseline_path=baseline_path,
            out_path=baseline_path,
        )
    with pytest.raises(gate.PackError, match="requires a valid"):
        gate.score_checkpoint(
            "candidate",
            pack_path=pack_path,
            baseline_path=baseline_path,
            out_path=tmp_path / "candidate.json",
        )


def test_changed_guard_environment_cannot_reuse_shipped_baseline(
    tmp_path, monkeypatch
):
    pack = _valid_pack_doc()
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(json.dumps(pack))
    _cfg, policy = gate.shipped_policy_stamp()
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({
        "schema": gate.REPORT_SCHEMA,
        "pack": {"positions_sha256": pack["positions_sha256"]},
        "policy": policy,
        "baseline": {"metrics": {}},
    }))
    monkeypatch.setenv(
        "ENGINE_HANG_GUARD",
        "0" if policy["finishing_guards"]["hang_guard"] else "1",
    )
    with pytest.raises(gate.PackError, match="different shipped policy"):
        gate.score_checkpoint(
            "candidate",
            pack_path=pack_path,
            baseline_path=baseline_path,
            out_path=tmp_path / "candidate.json",
        )


def test_report_includes_shipped_baseline_and_wide_bench_separation():
    metrics = {
        "positions": 1,
        "advantage_retention": {
            "held_rate": 1.0, "mean_fraction": 0.8,
        },
        "severe_blunder_avoidance": {"rate": 1.0},
        "full_legal_set_ranking": {
            "stockfish_best_top1_rate": 0.0, "mean_stockfish_best_rank": 2.0,
        },
    }
    pack = _pack([{"id": "x"}])
    report = gate.build_report(
        pack,
        metrics,
        {"checkpoint_id": "current-shipped"},
        policy={"shipped": True},
        as_baseline=True,
    )
    assert report["baseline"]["checkpoint"]["checkpoint_id"] == "current-shipped"
    assert report["target"] == report["baseline"]
    assert "not part of" in report["separate_from_wide_bench"]
    assert set(report["comparison_to_baseline"].values()) == {0.0}


def test_candidate_report_cannot_silently_self_baseline():
    metrics = {
        "positions": 1,
        "advantage_retention": {"held_rate": 1.0, "mean_fraction": 1.0},
        "severe_blunder_avoidance": {"rate": 1.0},
        "full_legal_set_ranking": {
            "stockfish_best_top1_rate": 1.0,
            "mean_stockfish_best_rank": 1.0,
        },
    }
    with pytest.raises(gate.PackError, match="requires the pinned"):
        gate.build_report(
            _pack([{"id": "x"}]),
            metrics,
            {"checkpoint_id": "candidate"},
            policy={"shipped": True},
        )


def test_baseline_loader_fails_closed_on_missing_or_policy_mismatch(tmp_path):
    pack = _pack([{"id": "x"}])
    policy = {"shipped": True, "finishing_guards": {"hang_guard": False}}
    missing = tmp_path / "missing.json"
    with pytest.raises(gate.PackError, match="requires a valid"):
        gate._load_baseline(missing, pack, policy)
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({
        "schema": gate.REPORT_SCHEMA,
        "pack": {"positions_sha256": pack["positions_sha256"]},
        "policy": {"shipped": True, "finishing_guards": {"hang_guard": True}},
        "baseline": {"metrics": {}},
    }))
    with pytest.raises(gate.PackError, match="different shipped policy"):
        gate._load_baseline(path, pack, policy)