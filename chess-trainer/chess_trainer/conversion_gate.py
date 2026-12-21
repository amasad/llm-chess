"""
conversion_gate -- frozen live failures every checkpoint must replay
===================================================================

The ordinary wide bench asks whether a checkpoint plays reasonable moves on
average.  This instrument asks a narrower question the live Lichess audit
exposed: when the engine already has a real advantage, can it avoid throwing it
away?

``build`` freezes independent positions immediately before live moves that lost
at least 300 centipawns from a +100..+900 position.  The source is the bot's
append-only finished-game log plus the audit's fixed-depth Stockfish cache, so
the pack preserves the complete move history, serving checkpoint/policy, played
move, best move and game outcome.  It keeps at most one (the worst) failure per
game, then deduplicates exact positions, exact replays and repeated deterministic
opponent lines.

Every legal move is labelled once at the pack's fixed Stockfish depth.  ``score``
is therefore read-only with respect to games, training and the pack: it asks a
checkpoint to rank the complete legal set through the same teacher-forced
always-score primitive used in production, applies the shipped finishing guards,
and reports advantage retention, severe-blunder avoidance and where Stockfish's
best move ranked in the model's full legal set.

Usage::

    PYTHONPATH=chess-trainer python -m chess_trainer.conversion_gate build
    PYTHONPATH=chess-trainer python -m chess_trainer.conversion_gate score \
        --checkpoint default

This is deliberately a standalone live-conversion gate, not another arm of the
generic wide bench and not a training-data builder.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable

import chess

from chess_trainer import checkpoints, lichess_audit
from chess_trainer import stockfish_engine as sf
from chess_trainer.pointer_file import dumps_safe, write_json_atomic


PACK_SCHEMA = "live-conversion-pack/1"
REPORT_SCHEMA = "live-conversion-gate/1"
PACK_VERSION = "live_conversion_v1"
POLICY = "shipped always-score full-legal-set ranking + finishing guards"
POLICY_RNG = "sha256 common random draw per frozen position"
SEPARATION = (
    "Standalone live-conversion gate over frozen real failure positions; "
    "not part of, and not interchangeable with, the generic wide bench."
)

MIN_PRE_CP = 100
MAX_PRE_CP = 900
SEVERE_LOSS_CP = 300
PACK_DEPTH = 12
DEFAULT_LIVE_GAMES = 199

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
DEFAULT_BENCH_PATH = _ROOT / "artifacts" / "runs" / "lichess_bot.bench.jsonl"
DEFAULT_CACHE_DIR = _ROOT / "artifacts" / "lichess_audit"
DEFAULT_PACK_PATH = _ROOT / "docs" / "research" / "live_conversion_pack.json"
DEFAULT_BASELINE_PATH = (
    _ROOT / "docs" / "research" / "live_conversion_baseline.json"
)
DEFAULT_REPORT_PATH = _ROOT / "artifacts" / "runs" / "live_conversion_gate.json"


class PackError(ValueError):
    """The frozen pack or one of its source records is inconsistent."""


def _sha(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: str | os.PathLike[str]) -> str:
    """Stable repository-local provenance when the source lives in this project."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(_ROOT))
    except ValueError:
        return str(path)


def position_key(fen: str) -> str:
    """Chess-position identity used for train/eval exclusion.

    Placement, side, castling and en-passant rights affect legal choices.  Move
    counters do not, and are intentionally excluded so a counter-only replay
    cannot cross the boundary under a second identity.
    """
    parts = fen.split()
    if len(parts) < 4:
        raise PackError(f"invalid FEN for position identity: {fen!r}")
    return " ".join(parts[:4])


def position_fingerprint(fen: str) -> str:
    return _sha(["position", position_key(fen)])


def game_fingerprint(moves: Iterable[str], our_color: str) -> str:
    return _sha(["game", our_color, list(moves)])


def opponent_line_fingerprint(
    history: list[str], our_color: str, opponent: str | None
) -> str:
    """Identity of the deterministic opponent replies seen before a decision.

    The opponent name is included because two independent opponents choosing an
    identical opening are not one replay.  Our moves are deliberately omitted:
    repeated deterministic reply scripts should contribute one evaluation
    example even when the engine reached them through a transposition.
    """
    our_white = our_color == "white"
    opponent_moves = [
        uci for ply, uci in enumerate(history)
        if ((ply % 2 == 0) != our_white)
    ]
    return _sha([
        "opponent-line",
        (opponent or "unknown").casefold(),
        "black" if our_white else "white",
        opponent_moves,
    ])


def _read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Append-only logs may end with one torn write.  A malformed
                # interior line is not safe to skip because it could be a game.
                if any(rest.strip() for rest in f):
                    raise PackError(f"{path}:{line_no}: malformed interior JSON")
                break
            if isinstance(row, dict):
                rows.append(row)
    return rows


def load_live_games(path: str | os.PathLike[str] = DEFAULT_BENCH_PATH) -> list[dict]:
    """Latest record per finished live game, in the audit's game shape."""
    by_id: dict[str, dict] = {}
    for row in _read_jsonl(path):
        if row.get("event") != "game_finished" or not row.get("game_id"):
            continue
        moves = row.get("moves")
        if not isinstance(moves, list) or not moves:
            continue
        gid = str(row["game_id"])
        by_id[gid] = {
            "game_id": gid,
            "url": row.get("url") or f"https://lichess.org/{gid}",
            "ts": row.get("ts"),
            "opponent": row.get("opponent"),
            "rated": bool(row.get("rated")),
            "speed": row.get("speed"),
            "our_color": row.get("our_color"),
            "outcome": row.get("outcome"),
            "status": row.get("lichess_status") or row.get("status"),
            "moves": [str(u) for u in moves],
            "checkpoint_id": row.get("checkpoint_id"),
            "policy": row.get("policy") if isinstance(row.get("policy"), dict) else None,
        }
    games = list(by_id.values())
    games.sort(key=lambda g: (str(g.get("ts") or ""), g["game_id"]))
    return games


def _load_cached_analysis(
    game: dict, cache_dir: str | os.PathLike[str], depth: int
) -> list[dict] | None:
    path = Path(cache_dir) / f"{game['game_id']}.json"
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("schema") != lichess_audit.SCHEMA:
        return None
    if int(doc.get("depth") or 0) != int(depth):
        return None
    if doc.get("moves") != game["moves"]:
        raise PackError(
            f"{game['game_id']}: audit cache move history differs from live log"
        )
    evals = doc.get("evals")
    if not isinstance(evals, list) or len(evals) != len(game["moves"]) + 1:
        return None
    return evals


def extract_failures(
    games: list[dict],
    analyses: dict[str, list[dict]],
    *,
    min_pre_cp: int = MIN_PRE_CP,
    max_pre_cp: int = MAX_PRE_CP,
    severe_loss_cp: int = SEVERE_LOSS_CP,
) -> tuple[list[dict], dict]:
    """Select one worst qualifying failure per game, then independent rows."""
    candidates: list[dict] = []
    qualifying_moves = 0
    for game in games:
        evals = analyses.get(game["game_id"])
        if not evals:
            continue
        if game.get("our_color") not in ("white", "black"):
            continue
        our_colour = chess.WHITE if game["our_color"] == "white" else chess.BLACK
        board = chess.Board()
        game_candidates: list[dict] = []
        for ply, uci in enumerate(game["moves"]):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise PackError(f"{game['game_id']}: illegal recorded move {uci} at {ply}")
            if board.turn == our_colour:
                pre = int((evals[ply] or {}).get("cp") or 0)
                post = -int((evals[ply + 1] or {}).get("cp") or 0)
                loss = max(0, pre - post)
                if min_pre_cp <= pre <= max_pre_cp and loss >= severe_loss_cp:
                    qualifying_moves += 1
                    history = list(game["moves"][:ply])
                    fen = board.fen()
                    gfp = game_fingerprint(game["moves"], game["our_color"])
                    ofp = opponent_line_fingerprint(
                        history, game["our_color"], game.get("opponent")
                    )
                    pfp = position_fingerprint(fen)
                    game_candidates.append({
                        "id": pfp[:16],
                        "game_id": game["game_id"],
                        "url": game.get("url"),
                        "ts": game.get("ts"),
                        "opponent": game.get("opponent"),
                        "rated": game.get("rated"),
                        "speed": game.get("speed"),
                        "our_color": game["our_color"],
                        "outcome": game.get("outcome"),
                        "status": game.get("status"),
                        "ply": ply + 1,
                        "fen": fen,
                        "history_uci": history,
                        "game_moves_uci": list(game["moves"]),
                        "played_move": uci,
                        "stockfish_best_move": (evals[ply] or {}).get("best"),
                        "pre_cp": pre,
                        "played_post_cp": post,
                        "played_cp_loss": loss,
                        "checkpoint_id": game.get("checkpoint_id"),
                        "policy": game.get("policy"),
                        "policy_key": lichess_audit.policy_key(game.get("policy")),
                        "position_fingerprint": pfp,
                        "source_game_fingerprint": gfp,
                        "opponent_line_fingerprint": ofp,
                    })
            board.push(move)
        if game_candidates:
            # One live game is one independent observation.  Keeping its worst
            # collapse avoids a long game contributing a correlated cluster.
            game_candidates.sort(
                key=lambda r: (-r["played_cp_loss"], r["ply"], r["id"])
            )
            candidates.append(game_candidates[0])

    kept: list[dict] = []
    seen_position: set[str] = set()
    seen_game: set[str] = set()
    seen_line: set[str] = set()
    dropped = {"position": 0, "exact_game": 0, "opponent_line": 0}
    # Largest failures get first claim when duplicate sources collide.
    for row in sorted(
        candidates,
        key=lambda r: (-r["played_cp_loss"], str(r.get("ts") or ""), r["game_id"]),
    ):
        if row["position_fingerprint"] in seen_position:
            dropped["position"] += 1
            continue
        if row["source_game_fingerprint"] in seen_game:
            dropped["exact_game"] += 1
            continue
        if row["opponent_line_fingerprint"] in seen_line:
            dropped["opponent_line"] += 1
            continue
        seen_position.add(row["position_fingerprint"])
        seen_game.add(row["source_game_fingerprint"])
        seen_line.add(row["opponent_line_fingerprint"])
        kept.append(row)
    kept.sort(key=lambda r: (str(r.get("ts") or ""), r["game_id"], r["ply"]))
    return kept, {
        "qualifying_moves": qualifying_moves,
        "qualifying_games": len(candidates),
        "kept_independent_positions": len(kept),
        "dropped_duplicates": dropped,
    }


def label_legal_moves(rows: list[dict], *, depth: int, workers: int) -> None:
    """Attach fixed-depth mover-view cp labels for every legal move, in place."""
    jobs: list[chess.Board] = []
    spans: list[tuple[int, list[str], list[int | None]]] = []
    for row in rows:
        board = board_from_history(row["history_uci"])
        if board.fen() != row["fen"]:
            raise PackError(f"{row['id']}: history does not reconstruct frozen FEN")
        ucis: list[str] = []
        terminals: list[int | None] = []
        start = len(jobs)
        for move in board.legal_moves:
            after = board.copy(stack=True)
            after.push(move)
            ucis.append(move.uci())
            if after.is_checkmate():
                terminals.append(sf.MATE_VALUE_CP)
            elif after.is_game_over(claim_draw=True):
                terminals.append(0)
            else:
                terminals.append(None)
                jobs.append(after)
        spans.append((start, ucis, terminals))

    engine_evals: list[int] = []
    if jobs:
        with sf.EnginePool(size=max(1, workers)) as pool:
            engine_evals = pool.evaluate_many(jobs, depth=depth)
    cursor = 0
    for row, (_start, ucis, terminals) in zip(rows, spans):
        labels: dict[str, int] = {}
        for uci, terminal in zip(ucis, terminals):
            if terminal is not None:
                labels[uci] = terminal
            else:
                labels[uci] = -int(engine_evals[cursor])
                cursor += 1
        if not labels:
            raise PackError(f"{row['id']}: frozen position has no legal move")
        row["legal_moves"] = labels
        # Multipv=1 from the original audit is the canonical requested field.
        # Fail if it is not legal rather than silently replacing provenance.
        best = row.get("stockfish_best_move")
        if best not in labels:
            raise PackError(f"{row['id']}: cached Stockfish best {best!r} is not legal")


def board_from_history(history: list[str]) -> chess.Board:
    board = chess.Board()
    for uci in history:
        board.push_uci(uci)
    return board


def build_pack(
    *,
    bench_path: str | os.PathLike[str] = DEFAULT_BENCH_PATH,
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR,
    out_path: str | os.PathLike[str] = DEFAULT_PACK_PATH,
    depth: int = PACK_DEPTH,
    workers: int | None = None,
    max_games: int = DEFAULT_LIVE_GAMES,
) -> dict:
    """Build and atomically freeze the live conversion evaluation pack."""
    all_games = load_live_games(bench_path)
    games = all_games[-max(1, int(max_games)):]
    attributed_games = [
        game for game in games
        if game.get("checkpoint_id") and isinstance(game.get("policy"), dict)
    ]
    analyses: dict[str, list[dict]] = {}
    missing_analysis: list[str] = []
    for game in attributed_games:
        cached = _load_cached_analysis(game, cache_dir, depth)
        if cached is not None:
            analyses[game["game_id"]] = cached
        else:
            missing_analysis.append(game["game_id"])
    if missing_analysis:
        preview = ", ".join(missing_analysis[:10])
        suffix = "" if len(missing_analysis) <= 10 else (
            f", ... (+{len(missing_analysis) - 10} more)"
        )
        raise PackError(
            f"latest attributed window is not fully analysed at depth {depth}; "
            f"missing {len(missing_analysis)} game(s): {preview}{suffix}. "
            "Run lichess_audit for this exact window before freezing the pack."
        )
    rows, selection = extract_failures(attributed_games, analyses)
    if not rows:
        raise PackError("no qualifying live advantage-losing positions found")
    workers = workers or max(1, min(8, os.cpu_count() or 4))
    label_legal_moves(rows, depth=depth, workers=workers)
    positions_sha = _sha(rows)
    doc = {
        "schema": PACK_SCHEMA,
        "version": PACK_VERSION,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "positions_sha256": positions_sha,
        "source": {
            "finished_game_log": _display_path(bench_path),
            "audit_cache": _display_path(cache_dir),
            "latest_games_requested": max_games,
            "finished_games_seen": len(games),
            "attributed_games_seen": len(attributed_games),
            "unattributed_games_excluded": len(games) - len(attributed_games),
            "analysed_games_seen": len(analyses),
        },
        "thresholds": {
            "min_pre_cp": MIN_PRE_CP,
            "max_pre_cp": MAX_PRE_CP,
            "minimum_played_cp_loss": SEVERE_LOSS_CP,
            "stockfish_depth": depth,
        },
        "deduplication": {
            **selection,
            "policy": (
                "worst qualifying failure per game; then unique position, exact "
                "game replay, and opponent reply line"
            ),
        },
        "holdout": {
            "game_ids": sorted({r["game_id"] for r in rows}),
            "position_fingerprints": sorted(
                {r["position_fingerprint"] for r in rows}
            ),
            "source_game_fingerprints": sorted(
                {r["source_game_fingerprint"] for r in rows}
            ),
            "opponent_line_fingerprints": sorted(
                {r["opponent_line_fingerprint"] for r in rows}
            ),
        },
        "positions": rows,
    }
    write_json_atomic(str(out_path), doc)
    return doc


def load_pack(path: str | os.PathLike[str] = DEFAULT_PACK_PATH) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PackError(f"cannot read conversion pack {path}: {exc}") from exc
    if doc.get("schema") != PACK_SCHEMA or doc.get("version") != PACK_VERSION:
        raise PackError(f"{path}: unsupported conversion pack schema/version")
    rows = doc.get("positions")
    if not isinstance(rows, list) or not rows:
        raise PackError(f"{path}: conversion pack has no positions")
    if _sha(rows) != doc.get("positions_sha256"):
        raise PackError(f"{path}: frozen position content hash mismatch")
    for row in rows:
        board = board_from_history(row.get("history_uci") or [])
        if board.fen() != row.get("fen"):
            raise PackError(f"{row.get('id')}: history/FEN mismatch")
        legal = {m.uci() for m in board.legal_moves}
        if set((row.get("legal_moves") or {})) != legal:
            raise PackError(f"{row.get('id')}: full legal-set labels are incomplete")
    return doc


def exclude_holdouts(rows: list[dict], pack: dict) -> tuple[list[dict], dict]:
    """Remove live eval games/positions/lines from a potential training slice."""
    holdout = pack.get("holdout") or {}
    game_ids = set(holdout.get("game_ids") or [])
    positions = set(holdout.get("position_fingerprints") or [])
    games = set(holdout.get("source_game_fingerprints") or [])
    lines = set(holdout.get("opponent_line_fingerprints") or [])
    kept: list[dict] = []
    removed = {"game_id": 0, "position": 0, "exact_game": 0, "opponent_line": 0}
    for row in rows:
        if row.get("game_id") in game_ids:
            removed["game_id"] += 1
            continue
        pfp = row.get("position_fingerprint")
        if not pfp and row.get("fen"):
            pfp = position_fingerprint(row["fen"])
        if pfp in positions:
            removed["position"] += 1
            continue
        if row.get("source_game_fingerprint") in games:
            removed["exact_game"] += 1
            continue
        if row.get("opponent_line_fingerprint") in lines:
            removed["opponent_line"] += 1
            continue
        kept.append(row)
    return kept, removed


ScoreFn = Callable[[chess.Board], tuple[list[str], list[float]]]


def shipped_policy_stamp() -> tuple[object, dict]:
    """Exact current serving policy, including guard knobs omitted by older stamps."""
    from chess_trainer import engine_policy
    from chess_trainer.evaluate import finishing_guard_report

    cfg = engine_policy.shipped_config()
    if not cfg.always_score:
        raise PackError("live conversion gate requires shipped always-score policy")
    if cfg.search or cfg.ensemble:
        raise PackError(
            "live conversion gate cannot claim shipped parity while search or "
            "ensemble is enabled"
        )
    return cfg, {
        "label": POLICY,
        "config": engine_policy.config_stamp(cfg),
        "finishing_guards": finishing_guard_report(),
        "opening_randomness": POLICY_RNG,
        "shipped": True,
    }


@contextlib.contextmanager
def _pinned_finishing_guards(policy: dict):
    """Hold the stamped guard values fixed for the complete scoring run."""
    guards = policy["finishing_guards"]
    values = {
        "ENGINE_MATE_GUARD": "1" if guards["mate_guard"] else "0",
        "ENGINE_DRAW_GUARD": "1" if guards["draw_guard"] else "0",
        "ENGINE_DRAW_GUARD_MATERIAL": str(guards["draw_guard_material"]),
        "ENGINE_DRAW_GUARD_CONFINE": str(guards["draw_guard_confine"]),
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL": (
            "off"
            if guards["draw_guard_soft_material"] is None
            else str(guards["draw_guard_soft_material"])
        ),
        "ENGINE_DRAW_GUARD_PAWN_RACE": (
            "1" if guards["draw_guard_pawn_race"] else "0"
        ),
        "ENGINE_HANG_GUARD": "1" if guards["hang_guard"] else "0",
    }
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _position_rng(pack: dict, row: dict) -> random.Random:
    seed = _sha([
        "live-conversion-policy-rng/1",
        pack["positions_sha256"],
        row["id"],
    ])
    return random.Random(int(seed, 16))


def score_pack(
    pack: dict,
    score_fn: ScoreFn,
    *,
    policy_config=None,
) -> dict:
    """Score one checkpoint on the pack through the shipped deterministic policy."""
    from chess_trainer.evaluate import finishing_guard_keep, select_scored_index

    if policy_config is None:
        policy_config, _stamp = shipped_policy_stamp()

    records: list[dict] = []
    for row in pack["positions"]:
        board = board_from_history(row["history_uci"])
        candidates, scores = score_fn(board)
        candidates = list(candidates)
        scores = [float(s) for s in scores]
        legal = [m.uci() for m in board.legal_moves]
        if (
            len(candidates) != len(legal)
            or len(scores) != len(legal)
            or len(set(candidates)) != len(candidates)
            or set(candidates) != set(legal)
        ):
            raise PackError(
                f"{row['id']}: scorer must return the complete legal set "
                "exactly once"
            )
        ranked_indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        ranks = {candidates[i]: rank + 1 for rank, i in enumerate(ranked_indices)}
        best = row["stockfish_best_move"]
        keep = finishing_guard_keep(board, candidates)
        allowed = list(range(len(candidates))) if keep is None else list(keep)
        if not allowed:
            raise PackError(f"{row['id']}: shipped guards removed every legal move")
        opening = (
            bool(policy_config.opening_variance)
            and len(board.move_stack) < int(policy_config.opening_plies)
        )
        allowed_i = select_scored_index(
            [scores[i] for i in allowed],
            opening=opening,
            margin=float(policy_config.opening_margin),
            rng=_position_rng(pack, row),
        )
        chosen_i = allowed[allowed_i]
        chosen = candidates[chosen_i]
        post_cp = int(row["legal_moves"][chosen])
        pre_cp = int(row["pre_cp"])
        cp_loss = max(0, pre_cp - post_cp)
        rank = ranks[best]
        records.append({
            "id": row["id"],
            "game_id": row["game_id"],
            "ply": row["ply"],
            "chosen_move": chosen,
            "played_move": row["played_move"],
            "stockfish_best_move": best,
            "best_move_model_rank": rank,
            "legal_moves": len(legal),
            "guarded_candidates": len(allowed),
            "opening_variance_applied": opening,
            "pre_cp": pre_cp,
            "chosen_post_cp": post_cp,
            "chosen_cp_loss": cp_loss,
            "advantage_retention": post_cp / pre_cp,
            "held_advantage": post_cp >= MIN_PRE_CP,
            "avoided_severe_blunder": cp_loss < SEVERE_LOSS_CP,
        })
    n = len(records)
    retention = [r["advantage_retention"] for r in records]
    ranks = [r["best_move_model_rank"] for r in records]
    return {
        "positions": n,
        "advantage_retention": {
            "mean_fraction": statistics.fmean(retention),
            "median_fraction": statistics.median(retention),
            "held_positions": sum(r["held_advantage"] for r in records),
            "held_rate": sum(r["held_advantage"] for r in records) / n,
            "mean_post_cp": statistics.fmean(r["chosen_post_cp"] for r in records),
        },
        "severe_blunder_avoidance": {
            "threshold_cp": SEVERE_LOSS_CP,
            "avoided": sum(r["avoided_severe_blunder"] for r in records),
            "rate": sum(r["avoided_severe_blunder"] for r in records) / n,
            "mean_cp_loss": statistics.fmean(r["chosen_cp_loss"] for r in records),
            "median_cp_loss": statistics.median(
                r["chosen_cp_loss"] for r in records
            ),
        },
        "full_legal_set_ranking": {
            "stockfish_best_top1_rate": sum(rank == 1 for rank in ranks) / n,
            "stockfish_best_top3_rate": sum(rank <= 3 for rank in ranks) / n,
            "mean_stockfish_best_rank": statistics.fmean(ranks),
            "mean_reciprocal_rank": statistics.fmean(1 / rank for rank in ranks),
        },
        "per_position": records,
    }


def _headline(metrics: dict) -> dict:
    return {
        "positions": metrics["positions"],
        "advantage_held_rate": metrics["advantage_retention"]["held_rate"],
        "mean_advantage_retention": metrics["advantage_retention"]["mean_fraction"],
        "severe_blunder_avoidance_rate": metrics[
            "severe_blunder_avoidance"
        ]["rate"],
        "stockfish_best_top1_rate": metrics[
            "full_legal_set_ranking"
        ]["stockfish_best_top1_rate"],
        "mean_stockfish_best_rank": metrics[
            "full_legal_set_ranking"
        ]["mean_stockfish_best_rank"],
    }


def build_report(
    pack: dict,
    metrics: dict,
    checkpoint: dict,
    *,
    baseline: dict | None = None,
    policy: dict,
    as_baseline: bool = False,
) -> dict:
    target = {"checkpoint": checkpoint, "metrics": metrics, "headline": _headline(metrics)}
    if as_baseline:
        base = target
    elif baseline is None:
        raise PackError("candidate report requires the pinned shipped baseline")
    else:
        base = baseline
    base_headline = base.get("headline") or _headline(base["metrics"])
    target_headline = target["headline"]
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "instrument": "live conversion gate",
        "separate_from_wide_bench": SEPARATION,
        "policy": policy,
        "pack": {
            "schema": pack["schema"],
            "version": pack["version"],
            "positions_sha256": pack["positions_sha256"],
            "positions": len(pack["positions"]),
            "stockfish_depth": pack["thresholds"]["stockfish_depth"],
        },
        "baseline": base,
        "target": target,
        "comparison_to_baseline": {
            key: target_headline[key] - base_headline[key]
            for key in (
                "advantage_held_rate",
                "mean_advantage_retention",
                "severe_blunder_avoidance_rate",
                "stockfish_best_top1_rate",
            )
        },
    }


def _load_baseline(
    path: str | os.PathLike[str], pack: dict, policy: dict
) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PackError(
            f"candidate score requires a valid shipped baseline at {path}: {exc}"
        ) from exc
    if doc.get("schema") != REPORT_SCHEMA:
        raise PackError(f"{path}: unsupported live conversion baseline schema")
    if (doc.get("pack") or {}).get("positions_sha256") != pack["positions_sha256"]:
        raise PackError(
            f"baseline {path} was scored on a different conversion pack"
        )
    if doc.get("policy") != policy:
        raise PackError(
            f"baseline {path} used a different shipped policy configuration"
        )
    baseline = doc.get("baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("metrics"), dict):
        raise PackError(f"{path}: malformed live conversion baseline")
    return baseline


def _make_scoring_client(sampler_path: str):
    if sampler_path.startswith("fireworks://"):
        from chess_trainer.fireworks_io import FireworksSamplingClient

        client = FireworksSamplingClient(
            model=sampler_path.removeprefix("fireworks://")
        )
    elif sampler_path.startswith("river://"):
        raise SystemExit(
            "River does not expose teacher-forced full-legal-set logprobs; "
            "this conversion gate cannot honestly score a River checkpoint."
        )
    else:
        from chess_trainer.tinker_io import ResilientSamplingClient

        client = ResilientSamplingClient(model_path=sampler_path)
    return client, client.get_tokenizer()


def score_checkpoint(
    checkpoint_spec: str,
    *,
    pack_path: str | os.PathLike[str] = DEFAULT_PACK_PATH,
    baseline_path: str | os.PathLike[str] = DEFAULT_BASELINE_PATH,
    out_path: str | os.PathLike[str] = DEFAULT_REPORT_PATH,
    refresh_baseline: bool = False,
) -> dict:
    """Resolve + score a checkpoint without mutating any model or data source."""
    from chess_trainer.evaluate import score_legal_moves

    pack = load_pack(pack_path)
    policy_config, policy_stamp = shipped_policy_stamp()
    same_output = Path(out_path).resolve() == Path(baseline_path).resolve()
    if refresh_baseline:
        if (checkpoint_spec or "").strip() != "default" or not same_output:
            raise PackError(
                "baseline refresh requires --checkpoint default and --out equal "
                "to --baseline"
            )
        baseline = None
    else:
        if same_output:
            raise PackError(
                "refusing to overwrite the shipped baseline without "
                "--refresh-baseline"
            )
        # Validate pack + policy binding before making any remote model calls.
        baseline = _load_baseline(baseline_path, pack, policy_stamp)
    sampler_path, provenance = checkpoints.resolve_eval_checkpoint(
        checkpoint_spec, purpose="live conversion gate"
    )
    if refresh_baseline and provenance.get("resolution") != "registry_default":
        raise PackError("baseline refresh did not resolve the registry default")
    client, tokenizer = _make_scoring_client(sampler_path)
    with _pinned_finishing_guards(policy_stamp):
        metrics = score_pack(
            pack,
            lambda board: score_legal_moves(client, board, tokenizer),
            policy_config=policy_config,
        )
    report = build_report(
        pack,
        metrics,
        provenance,
        baseline=baseline,
        policy=policy_stamp,
        as_baseline=refresh_baseline,
    )
    # A campaign may adopt this file after a crash.  The positions hash alone
    # does not bind thresholds or other instrument metadata, so stamp the
    # complete pinned pack bytes as well.
    report["pack"]["file_sha256"] = _file_sha256(pack_path)
    write_json_atomic(str(out_path), report)
    return report


def _print_score(report: dict) -> None:
    target = report["target"]["headline"]
    delta = report["comparison_to_baseline"]
    print(
        f"\n== Live conversion gate: {target['positions']} frozen positions ==\n"
        f"  advantage held       : {target['advantage_held_rate']:.1%}\n"
        f"  mean retention       : {target['mean_advantage_retention']:.2f}x\n"
        f"  severe blunder avoided: "
        f"{target['severe_blunder_avoidance_rate']:.1%}\n"
        f"  Stockfish best top-1 : {target['stockfish_best_top1_rate']:.1%}\n"
        f"  mean Stockfish rank  : {target['mean_stockfish_best_rank']:.2f}\n"
        f"  vs shipped baseline  : held {delta['advantage_held_rate']:+.1%}, "
        f"severe-avoid {delta['severe_blunder_avoidance_rate']:+.1%}, "
        f"top-1 {delta['stockfish_best_top1_rate']:+.1%}\n"
        f"  NOTE: {SEPARATION}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m chess_trainer.conversion_gate",
        description="Build or score the frozen live advantage-conversion gate.",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="freeze deduplicated live failures")
    build.add_argument("--bench", default=str(DEFAULT_BENCH_PATH))
    build.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    build.add_argument("--out", default=str(DEFAULT_PACK_PATH))
    build.add_argument("--depth", type=int, default=PACK_DEPTH)
    build.add_argument("--workers", type=int, default=0)
    build.add_argument("--max-games", type=int, default=DEFAULT_LIVE_GAMES)
    score = sub.add_parser("score", help="read-only checkpoint score")
    score.add_argument("--checkpoint", default="default")
    score.add_argument("--pack", default=str(DEFAULT_PACK_PATH))
    score.add_argument("--baseline", default=str(DEFAULT_BASELINE_PATH))
    score.add_argument("--out", default=str(DEFAULT_REPORT_PATH))
    score.add_argument(
        "--refresh-baseline",
        action="store_true",
        help="replace the pinned baseline; requires --checkpoint default and "
        "--out equal to --baseline",
    )
    args = ap.parse_args(argv)
    if args.command == "build":
        doc = build_pack(
            bench_path=args.bench,
            cache_dir=args.cache_dir,
            out_path=args.out,
            depth=args.depth,
            workers=args.workers or None,
            max_games=args.max_games,
        )
        print(dumps_safe({
            "pack": args.out,
            "positions": len(doc["positions"]),
            "positions_sha256": doc["positions_sha256"],
            "deduplication": doc["deduplication"],
        }, indent=2))
        return 0
    report = score_checkpoint(
        args.checkpoint,
        pack_path=args.pack,
        baseline_path=args.baseline,
        out_path=args.out,
        refresh_baseline=args.refresh_baseline,
    )
    _print_score(report)
    print(f"  report               : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())