"""Build the training data for the defended-conversion SFT A/B.

This module is intentionally stricter than the generic conversion corpus.  It
accepts only an explicit, content-hashed *training* split of attributed live
conversion failures, binds that split to the frozen live-conversion evaluation
pack, and fails if even one source row overlaps an evaluation holdout or has
unknown/fired fallback provenance.

For every accepted seed Stockfish supplies a short, deterministic tree:

    our best conversion move
      -> credible defensive reply A -> our response -> best defence -> response
      -> credible defensive reply B -> our response -> best defence -> response

The emitted examples use the served terse action interface (full-history
``chess_core.render_prompt`` plus a bare UCI completion).  No FEN-only shortcut
is used: every prompt is reconstructed from the complete UCI history so
repetition-sensitive positions retain their real history.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable, Iterable

import chess

from chess_trainer import chess_core, conversion_gate, dataset_registry, lichess_audit
from chess_trainer import stockfish_engine as sf
from chess_trainer.game_phase import phase_of
from chess_trainer.pointer_file import dumps_safe, write_json_atomic


SPLIT_SCHEMA = "live-conversion-train-split/1"
SLICE_SCHEMA = "defended-conversion-sft-slice/1"
DEFAULT_EVAL_PACK = conversion_gate.DEFAULT_PACK_PATH
DEFAULT_LIVE_LOG = conversion_gate.DEFAULT_BENCH_PATH
DEFAULT_AUDIT_CACHE = conversion_gate.DEFAULT_CACHE_DIR
DEFAULT_TRAIN_SPLIT = Path(
    "chess-trainer/docs/research/live_conversion_train_split.json"
)
DEFAULT_SLICE = Path("chess-trainer/artifacts/defended_conversion_sft.jsonl")
DEFAULT_META = Path("chess-trainer/artifacts/defended_conversion_sft.meta.json")

ADVANTAGE_BUCKETS = ("100-299", "300-599", "600-900")


class DefendedConversionError(ValueError):
    """The source split or generated slice violates a preregistered guard."""


@dataclass(frozen=True)
class BuildConfig:
    stockfish_depth: int = 14
    defender_multipv: int = 4
    defender_margin_cp: int = 100
    min_defensive_replies: int = 2
    response_rounds: int = 2
    min_winning_cp: int = 100
    min_seeds: int = 40
    min_phases: int = 2
    min_opponent_clusters: int = 4
    min_advantage_buckets: int = 3

    def validate(self) -> None:
        if self.stockfish_depth < 1:
            raise DefendedConversionError("stockfish_depth must be positive")
        if self.defender_multipv < self.min_defensive_replies:
            raise DefendedConversionError(
                "defender_multipv must cover min_defensive_replies"
            )
        if self.min_defensive_replies < 2:
            raise DefendedConversionError(
                "every seed must have more than one defensive reply"
            )
        if self.response_rounds < 2:
            raise DefendedConversionError(
                "defended continuations require at least two response rounds"
            )


def _canonical(value) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    )


def content_hash(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _read_json(path: str | os.PathLike[str]) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DefendedConversionError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise DefendedConversionError(f"{path}: expected one JSON object")
    return doc


def _advantage_bucket(cp: int) -> str:
    if 100 <= cp <= 299:
        return "100-299"
    if 300 <= cp <= 599:
        return "300-599"
    if 600 <= cp <= 900:
        return "600-900"
    raise DefendedConversionError(
        f"pre_cp={cp} is outside the preregistered +100..+900 range"
    )


def select_live_training_games(
    records: Iterable[dict],
    pack: dict,
    *,
    max_source_games: int = 400,
) -> tuple[list[dict], dict]:
    """Select a fallback-free source window strictly before the frozen eval window.

    Task 568 froze the latest ``N`` finished games, but only qualifying failure
    identities appear in the final pack. Reconstructing and excluding that whole
    source window prevents non-qualifying games from that evaluation collection
    period leaking into this training trial.
    """
    frozen_at = pack.get("frozen_at")
    source = pack.get("source") or {}
    eval_window_size = source.get("latest_games_requested")
    if not isinstance(frozen_at, str) or not frozen_at:
        raise DefendedConversionError("evaluation pack lacks frozen_at boundary")
    if not isinstance(eval_window_size, int) or eval_window_size < 1:
        raise DefendedConversionError(
            "evaluation pack lacks latest_games_requested boundary"
        )
    if max_source_games < 1:
        raise DefendedConversionError("max_source_games must be positive")

    by_id: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict) or record.get("event") != "game_finished":
            continue
        game_id = record.get("game_id")
        moves = record.get("moves")
        ts = record.get("ts")
        if not game_id:
            continue
        if not isinstance(moves, list) or not moves:
            # Match conversion_gate.load_live_games(), which defined Task
            # 568's source population: aborted zero-move events are not games
            # in the frozen window.
            continue
        if not isinstance(ts, str) or not ts:
            raise DefendedConversionError(
                f"finished game {game_id!r} lacks a timestamp needed to "
                "reconstruct the frozen evaluation window"
            )
        if ts > frozen_at:
            continue
        by_id[str(game_id)] = record
    finished = sorted(
        by_id.values(),
        key=lambda row: (str(row.get("ts") or ""), str(row["game_id"])),
    )
    if len(finished) <= eval_window_size:
        raise DefendedConversionError(
            f"only {len(finished)} finished games exist at freeze boundary; "
            f"cannot exclude the {eval_window_size}-game evaluation window"
        )
    eval_window = finished[-eval_window_size:]
    eval_ids = {str(row["game_id"]) for row in eval_window}
    holdout_ids = set((pack.get("holdout") or {}).get("game_ids") or [])
    missing_holdouts = sorted(holdout_ids - eval_ids)
    if missing_holdouts:
        raise DefendedConversionError(
            "cannot reconstruct Task 568 evaluation source window; holdout game "
            f"IDs are absent: {', '.join(missing_holdouts[:5])}"
        )

    rejected = Counter()
    eligible: list[dict] = []
    for row in finished[:-eval_window_size]:
        if not row.get("checkpoint_id") or not isinstance(row.get("policy"), dict):
            rejected["unattributed"] += 1
            continue
        if (
            row.get("fallback_fired") is not False
            or type(row.get("fallback_count")) is not int
            or row.get("fallback_count") != 0
            or row.get("fallback_plies") != []
        ):
            rejected["fallback_unknown_or_fired"] += 1
            continue
        if row.get("our_color") not in ("white", "black"):
            rejected["invalid_color"] += 1
            continue
        opponent = row.get("opponent")
        if not isinstance(opponent, str) or not opponent.strip():
            rejected["missing_opponent"] += 1
            continue
        eligible.append(row)
    selected = eligible[-max_source_games:]
    games = [{
        "game_id": str(row["game_id"]),
        "url": row.get("url") or f"https://lichess.org/{row['game_id']}",
        "ts": row.get("ts"),
        "opponent": row["opponent"].strip(),
        "rated": bool(row.get("rated")),
        "speed": row.get("speed"),
        "our_color": row["our_color"],
        "outcome": row.get("outcome"),
        "status": row.get("lichess_status") or row.get("status"),
        "moves": [str(move) for move in row["moves"]],
        "checkpoint_id": row["checkpoint_id"],
        "policy": row["policy"],
        "fallback_provenance": {"known": True, "fired": False},
    } for row in selected]
    if not games:
        raise DefendedConversionError(
            "no attributed, explicitly fallback-free games before eval window"
        )
    report = {
        "frozen_at": frozen_at,
        "finished_games_at_freeze": len(finished),
        "evaluation_source_window_games": len(eval_window),
        "evaluation_source_window_game_ids_sha256": content_hash(
            sorted(eval_ids)
        ),
        "evaluation_holdout_games": len(holdout_ids),
        "pre_evaluation_games": len(finished) - len(eval_window),
        "eligible_fallback_free_games": len(eligible),
        "selected_for_audit": len(games),
        "selected_game_ids_sha256": content_hash(
            [game["game_id"] for game in games]
        ),
        "selection": (
            "latest eligible games strictly before Task 568's entire frozen "
            "source window; attributed and explicit fallback_fired=false, "
            "fallback_count=0, fallback_plies=[]"
        ),
        "rejected": dict(sorted(rejected.items())),
    }
    return games, report


def build_training_split_from_live(
    *,
    bench_path: str | os.PathLike[str] = DEFAULT_LIVE_LOG,
    cache_dir: str | os.PathLike[str] = DEFAULT_AUDIT_CACHE,
    eval_pack_path: str | os.PathLike[str] = DEFAULT_EVAL_PACK,
    out_path: str | os.PathLike[str] = DEFAULT_TRAIN_SPLIT,
    audit_depth: int = conversion_gate.PACK_DEPTH,
    workers: int | None = None,
    max_source_games: int = 400,
    config: BuildConfig = BuildConfig(),
) -> dict:
    """Build the explicit live-failure training split used by this trial."""
    pack = conversion_gate.load_pack(eval_pack_path)
    raw_records = conversion_gate._read_jsonl(bench_path)
    games, boundary = select_live_training_games(
        raw_records, pack, max_source_games=max_source_games
    )
    workers = workers or max(1, min(8, os.cpu_count() or 4))
    analyses = lichess_audit.analyse_games(
        games,
        depth=audit_depth,
        workers=workers,
        cache_dir=str(cache_dir),
    )
    failures, extraction = conversion_gate.extract_failures(games, analyses)
    rows: list[dict] = []
    for failure in failures:
        board = _board_from_history(
            failure["history_uci"], row_id=failure["id"]
        )
        opponent = str(failure["opponent"]).strip()
        row = {
            **failure,
            "split": "train",
            "source_kind": "live_conversion_failure",
            "fallback_provenance": {"known": True, "fired": False},
            "phase": phase_of(board),
            "opponent_cluster": opponent.casefold(),
            "advantage_bucket": _advantage_bucket(failure["pre_cp"]),
            "evaluation_pack_sha256": pack["positions_sha256"],
        }
        rows.append(row)

    rows, holdout_removed = conversion_gate.exclude_holdouts(rows, pack)
    if not rows:
        raise DefendedConversionError(
            "all extracted live failures overlap the frozen evaluation pack"
        )
    rows.sort(key=lambda row: (str(row.get("ts") or ""), row["game_id"], row["id"]))
    doc = {
        "schema": SPLIT_SCHEMA,
        "split": "train",
        "evaluation_pack_sha256": pack["positions_sha256"],
        "rows_sha256": content_hash(rows),
        "source": {
            "finished_game_log": str(bench_path),
            "audit_cache": str(cache_dir),
            "stockfish_depth": audit_depth,
            "boundary": boundary,
            "extraction": extraction,
            "holdout_removed": holdout_removed,
        },
        "rows": rows,
    }
    write_json_atomic(str(out_path), doc)
    _validated, report, _pack = load_training_split(
        out_path, eval_pack_path=eval_pack_path, config=config
    )
    doc["preflight"] = report
    write_json_atomic(str(out_path), doc)
    return doc


def _board_from_history(history: list[str], *, row_id: str) -> chess.Board:
    board = chess.Board()
    try:
        for uci in history:
            board.push_uci(uci)
    except (ValueError, AssertionError) as exc:
        raise DefendedConversionError(
            f"{row_id}: history_uci is not a legal replay ({exc})"
        ) from exc
    return board


def _required_text(row: dict, key: str, row_id: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DefendedConversionError(f"{row_id}: missing non-empty {key}")
    return value.strip()


def _validate_seed(row: dict) -> dict:
    row_id = _required_text(row, "id", "<unknown>")
    if row.get("split") != "train":
        raise DefendedConversionError(
            f"{row_id}: split must be exactly 'train', got {row.get('split')!r}"
        )
    if row.get("source_kind") != "live_conversion_failure":
        raise DefendedConversionError(
            f"{row_id}: source_kind must be 'live_conversion_failure'"
        )
    fallback = row.get("fallback_provenance")
    if not isinstance(fallback, dict):
        raise DefendedConversionError(
            f"{row_id}: explicit fallback_provenance is required"
        )
    if fallback.get("known") is not True or fallback.get("fired") is not False:
        raise DefendedConversionError(
            f"{row_id}: fallback provenance must be known and fallback must "
            "not have fired"
        )

    history = row.get("history_uci")
    game_moves = row.get("game_moves_uci")
    if not isinstance(history, list) or not all(isinstance(x, str) for x in history):
        raise DefendedConversionError(f"{row_id}: history_uci must be a string list")
    if not isinstance(game_moves, list) or not all(
        isinstance(x, str) for x in game_moves
    ):
        raise DefendedConversionError(
            f"{row_id}: game_moves_uci must be a string list"
        )
    if game_moves[: len(history)] != history or len(game_moves) <= len(history):
        raise DefendedConversionError(
            f"{row_id}: full source game must extend history_uci"
        )

    board = _board_from_history(history, row_id=row_id)
    if board.fen() != row.get("fen"):
        raise DefendedConversionError(f"{row_id}: history/FEN mismatch")
    our_color = row.get("our_color")
    if our_color not in ("white", "black"):
        raise DefendedConversionError(f"{row_id}: our_color must be white/black")
    expected_turn = chess.WHITE if our_color == "white" else chess.BLACK
    if board.turn != expected_turn:
        raise DefendedConversionError(
            f"{row_id}: replay side to move is not our_color"
        )
    if board.is_game_over(claim_draw=True):
        raise DefendedConversionError(f"{row_id}: seed is already game-over")

    played = _required_text(row, "played_move", row_id)
    try:
        played_move = chess.Move.from_uci(played)
    except ValueError as exc:
        raise DefendedConversionError(
            f"{row_id}: invalid played_move {played!r}"
        ) from exc
    if played_move not in board.legal_moves:
        raise DefendedConversionError(f"{row_id}: played_move is illegal")
    if game_moves[len(history)] != played:
        raise DefendedConversionError(
            f"{row_id}: game replay does not contain played_move at the seed ply"
        )

    pre_cp = row.get("pre_cp")
    cp_loss = row.get("played_cp_loss")
    if not isinstance(pre_cp, int) or not isinstance(cp_loss, int):
        raise DefendedConversionError(
            f"{row_id}: pre_cp and played_cp_loss must be integers"
        )
    bucket = _advantage_bucket(pre_cp)
    if cp_loss < conversion_gate.SEVERE_LOSS_CP:
        raise DefendedConversionError(
            f"{row_id}: played_cp_loss={cp_loss} is not a live conversion failure"
        )
    if row.get("advantage_bucket") != bucket:
        raise DefendedConversionError(
            f"{row_id}: advantage_bucket must be {bucket!r}"
        )

    actual_phase = phase_of(board)
    if row.get("phase") != actual_phase:
        raise DefendedConversionError(
            f"{row_id}: phase must be derived from the replay "
            f"({actual_phase!r}), got {row.get('phase')!r}"
        )
    _required_text(row, "opponent_cluster", row_id)
    _required_text(row, "opponent", row_id)
    _required_text(row, "game_id", row_id)
    _required_text(row, "checkpoint_id", row_id)
    if not isinstance(row.get("policy"), dict) or not row["policy"]:
        raise DefendedConversionError(
            f"{row_id}: explicit non-empty serving policy attribution is required"
        )

    expected = {
        "position_fingerprint": conversion_gate.position_fingerprint(board.fen()),
        "source_game_fingerprint": conversion_gate.game_fingerprint(
            game_moves, our_color
        ),
        "opponent_line_fingerprint": conversion_gate.opponent_line_fingerprint(
            history, our_color, row["opponent"]
        ),
    }
    for field, fingerprint in expected.items():
        if row.get(field) != fingerprint:
            raise DefendedConversionError(
                f"{row_id}: {field} does not match replay provenance"
            )
    return dict(row)


def _validate_split_source_boundary(doc: dict, pack: dict) -> dict:
    """Reconstruct and authenticate the generated split against the live log."""
    source = doc.get("source")
    if not isinstance(source, dict):
        raise DefendedConversionError(
            "training split lacks verifiable live-source provenance"
        )
    bench_path = source.get("finished_game_log")
    boundary = source.get("boundary")
    if (
        not isinstance(bench_path, str)
        or not bench_path
        or not isinstance(boundary, dict)
    ):
        raise DefendedConversionError(
            "training split lacks finished-game log or source boundary"
        )
    selected_n = boundary.get("selected_for_audit")
    if not isinstance(selected_n, int) or selected_n < 1:
        raise DefendedConversionError(
            "training split source boundary has invalid selected_for_audit"
        )
    try:
        records = conversion_gate._read_jsonl(bench_path)
    except (OSError, conversion_gate.PackError) as exc:
        raise DefendedConversionError(
            f"cannot reconstruct training split source boundary: {exc}"
        ) from exc
    games, actual = select_live_training_games(
        records, pack, max_source_games=selected_n
    )
    if actual != boundary:
        raise DefendedConversionError(
            "training split source boundary does not match the frozen live log"
        )
    by_id = {game["game_id"]: game for game in games}
    rows = doc.get("rows") or []
    for row in rows:
        row_id = str(row.get("id") or "<unknown>")
        game = by_id.get(str(row.get("game_id") or ""))
        if game is None:
            raise DefendedConversionError(
                f"{row_id}: source game is outside the authenticated pre-evaluation "
                "training window"
            )
        expected = {
            "checkpoint_id": game["checkpoint_id"],
            "policy": game["policy"],
            "our_color": game["our_color"],
            "opponent": game["opponent"],
            "game_moves_uci": game["moves"],
            "fallback_provenance": game["fallback_provenance"],
        }
        mismatched = [
            key for key, value in expected.items() if row.get(key) != value
        ]
        if mismatched:
            raise DefendedConversionError(
                f"{row_id}: live-source attribution mismatch: "
                + ", ".join(mismatched)
            )
    return {
        "finished_game_log": bench_path,
        "boundary": boundary,
        "authenticated_rows": len(rows),
    }


def load_training_split(
    path: str | os.PathLike[str],
    *,
    eval_pack_path: str | os.PathLike[str] = DEFAULT_EVAL_PACK,
    config: BuildConfig = BuildConfig(),
) -> tuple[list[dict], dict, dict]:
    """Validate the explicit training split and return (rows, report, pack).

    Contamination fails the entire load; it is never silently dropped.  Exact
    duplicate identities are deterministically deduplicated and counted before
    diversity checks.
    """
    config.validate()
    doc = _read_json(path)
    if doc.get("schema") != SPLIT_SCHEMA:
        raise DefendedConversionError(
            f"{path}: expected schema {SPLIT_SCHEMA!r}"
        )
    if doc.get("split") != "train":
        raise DefendedConversionError(f"{path}: document split must be 'train'")
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise DefendedConversionError(f"{path}: split has no rows")
    if content_hash(rows) != doc.get("rows_sha256"):
        raise DefendedConversionError(f"{path}: rows_sha256 content mismatch")

    pack = conversion_gate.load_pack(eval_pack_path)
    if doc.get("evaluation_pack_sha256") != pack.get("positions_sha256"):
        raise DefendedConversionError(
            f"{path}: split is not bound to the current frozen evaluation pack"
        )

    source_validation = _validate_split_source_boundary(doc, pack)
    validated = [_validate_seed(row) for row in rows]
    kept, removed = conversion_gate.exclude_holdouts(validated, pack)
    if len(kept) != len(validated):
        detail = ", ".join(f"{k}={v}" for k, v in removed.items() if v)
        raise DefendedConversionError(
            "training/evaluation contamination detected by the shared holdout "
            f"guard ({detail}); refusing the entire split"
        )

    unique: list[dict] = []
    seen = {
        "position": set(),
        "exact_game": set(),
        "opponent_line": set(),
        "game_id": set(),
    }
    dropped = Counter()
    fields = (
        ("game_id", "game_id"),
        ("position", "position_fingerprint"),
        ("exact_game", "source_game_fingerprint"),
        ("opponent_line", "opponent_line_fingerprint"),
    )
    for row in sorted(
        kept,
        key=lambda r: (-r["played_cp_loss"], str(r.get("ts") or ""), r["id"]),
    ):
        collision = next(
            (label for label, field in fields if row[field] in seen[label]),
            None,
        )
        if collision:
            dropped[collision] += 1
            continue
        for label, field in fields:
            seen[label].add(row[field])
        unique.append(row)
    unique.sort(key=lambda r: (str(r.get("ts") or ""), r["game_id"], r["id"]))

    counts = {
        "phase": dict(sorted(Counter(r["phase"] for r in unique).items())),
        "opponent_cluster": dict(
            sorted(Counter(r["opponent_cluster"] for r in unique).items())
        ),
        "advantage_bucket": dict(
            sorted(Counter(r["advantage_bucket"] for r in unique).items())
        ),
    }
    failures: list[str] = []
    if len(unique) < config.min_seeds:
        failures.append(f"seeds {len(unique)} < {config.min_seeds}")
    if len(counts["phase"]) < config.min_phases:
        failures.append(
            f"phases {len(counts['phase'])} < {config.min_phases}"
        )
    if len(counts["opponent_cluster"]) < config.min_opponent_clusters:
        failures.append(
            "opponent clusters "
            f"{len(counts['opponent_cluster'])} < {config.min_opponent_clusters}"
        )
    if len(counts["advantage_bucket"]) < config.min_advantage_buckets:
        failures.append(
            "advantage buckets "
            f"{len(counts['advantage_bucket'])} < {config.min_advantage_buckets}"
        )
    if failures:
        raise DefendedConversionError(
            "training split failed preregistered diversity floors: "
            + "; ".join(failures)
        )
    report = {
        "source_path": str(path),
        "source_schema": SPLIT_SCHEMA,
        "source_rows_sha256": doc["rows_sha256"],
        "source_validation": source_validation,
        "evaluation_pack_sha256": pack["positions_sha256"],
        "input_rows": len(rows),
        "accepted_seeds": len(unique),
        "deduplicated": dict(sorted(dropped.items())),
        "holdout_removed": removed,
        "fallback_rule": "known=true and fired=false (fail whole split otherwise)",
        "counts": counts,
        "diversity_floors": {
            "min_seeds": config.min_seeds,
            "min_phases": config.min_phases,
            "min_opponent_clusters": config.min_opponent_clusters,
            "min_advantage_buckets": config.min_advantage_buckets,
        },
    }
    return unique, report, pack


AnalyseFn = Callable[[chess.Board, int, int, int], list[sf.ScoredMove]]


def _default_analyse(
    board: chess.Board, k: int, depth: int, pv_len: int
) -> list[sf.ScoredMove]:
    # This convenience path is used only by small/manual calls.  The full slice
    # builder supplies one persistent engine-backed closure below.
    with sf.open_engine() as engine:
        return sf.top_moves_with_pv(
            engine, board, k=k, depth=depth, pv_len=pv_len
        )


def _teacher_row(
    board: chess.Board,
    move: chess.Move,
    *,
    seed: dict,
    branch: str,
    decision: int,
    teacher_cp: int,
) -> dict:
    history = [m.uci() for m in board.move_stack]
    return {
        "prompt": chess_core.render_prompt(board),
        "completion": chess_core.render_completion(move),
        "best_move": move.uci(),
        "fen": board.fen(),
        "history_uci": history,
        "source_seed_id": seed["id"],
        "source_game_id": seed["game_id"],
        "source_position_fingerprint": seed["position_fingerprint"],
        "branch": branch,
        "decision": decision,
        "teacher_cp": int(teacher_cp),
        "phase": seed["phase"],
        "opponent_cluster": seed["opponent_cluster"],
        "advantage_bucket": seed["advantage_bucket"],
        "interface": "terse-uci",
    }


def generate_seed_tree(
    seed: dict,
    *,
    config: BuildConfig = BuildConfig(),
    analyse: AnalyseFn = _default_analyse,
) -> tuple[list[dict], dict]:
    """Generate one seed's root demonstration and defensive branches."""
    config.validate()
    board = _board_from_history(seed["history_uci"], row_id=seed["id"])
    roots = analyse(board.copy(stack=True), 1, config.stockfish_depth, 5)
    if not roots:
        raise DefendedConversionError(f"{seed['id']}: Stockfish returned no root")
    root = roots[0]
    if root.cp < config.min_winning_cp:
        raise DefendedConversionError(
            f"{seed['id']}: best conversion value {root.cp}cp is below "
            f"{config.min_winning_cp}cp"
        )
    if root.move not in board.legal_moves:
        raise DefendedConversionError(f"{seed['id']}: illegal Stockfish root")

    rows = [
        _teacher_row(
            board, root.move, seed=seed, branch="root", decision=0,
            teacher_cp=root.cp,
        )
    ]
    after_root = board.copy(stack=True)
    after_root.push(root.move)
    if after_root.is_game_over(claim_draw=True):
        raise DefendedConversionError(
            f"{seed['id']}: root move ends the game; no defended continuation"
        )
    candidates = analyse(
        after_root.copy(stack=True),
        config.defender_multipv,
        config.stockfish_depth,
        5,
    )
    if not candidates:
        raise DefendedConversionError(
            f"{seed['id']}: Stockfish returned no defensive replies"
        )
    best_defence = candidates[0].cp
    credible = [
        move for move in candidates
        if best_defence - move.cp <= config.defender_margin_cp
    ]
    if len(credible) < config.min_defensive_replies:
        raise DefendedConversionError(
            f"{seed['id']}: only {len(credible)} credible defensive replies "
            f"within {config.defender_margin_cp}cp; need "
            f"{config.min_defensive_replies}"
        )

    branch_docs: list[dict] = []
    emitted_positions = {conversion_gate.position_fingerprint(board.fen())}
    for branch_index, defence in enumerate(credible):
        branch_id = f"defence-{branch_index + 1}"
        line_board = after_root.copy(stack=True)
        if defence.move not in line_board.legal_moves:
            raise DefendedConversionError(
                f"{seed['id']} {branch_id}: illegal defensive reply"
            )
        line_board.push(defence.move)
        moves = [root.move.uci(), defence.move.uci()]
        replies = [{
            "move": defence.move.uci(),
            "defender_cp": int(defence.cp),
            "gap_from_best_cp": int(best_defence - defence.cp),
        }]
        decisions = 0
        for response_round in range(config.response_rounds):
            if line_board.is_game_over(claim_draw=True):
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: defence terminates before "
                    "the supervised response"
                )
            response_infos = analyse(
                line_board.copy(stack=True), 1, config.stockfish_depth, 5
            )
            if not response_infos:
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: no conversion response"
                )
            response = response_infos[0]
            if response.cp < config.min_winning_cp:
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: conversion response value "
                    f"{response.cp}cp fell below {config.min_winning_cp}cp"
                )
            pfp = conversion_gate.position_fingerprint(line_board.fen())
            if pfp in emitted_positions:
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: generated branch transposes to "
                    "a repeated supervised position"
                )
            emitted_positions.add(pfp)
            rows.append(
                _teacher_row(
                    line_board, response.move, seed=seed, branch=branch_id,
                    decision=response_round + 1, teacher_cp=response.cp,
                )
            )
            line_board.push(response.move)
            moves.append(response.move.uci())
            decisions += 1
            if response_round + 1 >= config.response_rounds:
                break
            if line_board.is_game_over(claim_draw=True):
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: line terminates before all "
                    "preregistered response rounds"
                )
            next_defence = analyse(
                line_board.copy(stack=True), 1, config.stockfish_depth, 5
            )
            if not next_defence:
                raise DefendedConversionError(
                    f"{seed['id']} {branch_id}: no second defensive reply"
                )
            reply = next_defence[0]
            line_board.push(reply.move)
            moves.append(reply.move.uci())
            replies.append({
                "move": reply.move.uci(),
                "defender_cp": int(reply.cp),
                "gap_from_best_cp": 0,
            })
        branch_docs.append({
            "branch": branch_id,
            "moves_uci": moves,
            "defensive_replies": replies,
            "supervised_responses": decisions,
        })
    return rows, {
        "seed_id": seed["id"],
        "root_move": root.move.uci(),
        "root_cp": int(root.cp),
        "credible_defensive_replies": len(credible),
        "branches": branch_docs,
    }


def _validate_emitted_row(row: dict) -> None:
    board = _board_from_history(
        row.get("history_uci") or [], row_id=str(row.get("source_seed_id"))
    )
    if board.fen() != row.get("fen"):
        raise DefendedConversionError("generated row history/FEN mismatch")
    if row.get("prompt") != chess_core.render_prompt(board):
        raise DefendedConversionError("generated row prompt is not normal interface")
    move = chess.Move.from_uci(row["best_move"])
    if move not in board.legal_moves:
        raise DefendedConversionError("generated row teacher move is illegal")
    if row.get("completion") != chess_core.render_completion(move):
        raise DefendedConversionError(
            "generated row completion is not normal terse interface"
        )


def build_slice(
    split_path: str | os.PathLike[str],
    *,
    eval_pack_path: str | os.PathLike[str] = DEFAULT_EVAL_PACK,
    out_path: str | os.PathLike[str] = DEFAULT_SLICE,
    meta_path: str | os.PathLike[str] = DEFAULT_META,
    config: BuildConfig = BuildConfig(),
    analyse: AnalyseFn | None = None,
    push: bool = True,
) -> dict:
    """Build, atomically persist, and optionally mirror the defended slice."""
    seeds, preflight, _pack = load_training_split(
        split_path, eval_pack_path=eval_pack_path, config=config
    )

    rows: list[dict] = []
    trees: list[dict] = []
    surviving_seeds: list[dict] = []
    generation_rejections: list[dict] = []

    def run_with(analyse_fn: AnalyseFn) -> None:
        for seed in seeds:
            try:
                seed_rows, tree = generate_seed_tree(
                    seed, config=config, analyse=analyse_fn
                )
            except DefendedConversionError as exc:
                generation_rejections.append({
                    "seed_id": seed["id"],
                    "reason": str(exc),
                })
                continue
            rows.extend(seed_rows)
            trees.append(tree)
            surviving_seeds.append(seed)

    if analyse is not None:
        run_with(analyse)
    else:
        with sf.open_engine() as engine:
            run_with(
                lambda board, k, depth, pv_len: sf.top_moves_with_pv(
                    engine, board, k=k, depth=depth, pv_len=pv_len
                )
            )

    for row in rows:
        _validate_emitted_row(row)
    surviving_counts = {
        "phase": dict(sorted(Counter(
            seed["phase"] for seed in surviving_seeds
        ).items())),
        "opponent_cluster": dict(sorted(Counter(
            seed["opponent_cluster"] for seed in surviving_seeds
        ).items())),
        "advantage_bucket": dict(sorted(Counter(
            seed["advantage_bucket"] for seed in surviving_seeds
        ).items())),
    }
    generation_failures: list[str] = []
    if len(surviving_seeds) < config.min_seeds:
        generation_failures.append(
            f"tree-bearing seeds {len(surviving_seeds)} < {config.min_seeds}"
        )
    for label, minimum in (
        ("phase", config.min_phases),
        ("opponent_cluster", config.min_opponent_clusters),
        ("advantage_bucket", config.min_advantage_buckets),
    ):
        if len(surviving_counts[label]) < minimum:
            generation_failures.append(
                f"tree-bearing {label} groups "
                f"{len(surviving_counts[label])} < {minimum}"
            )
    if generation_failures:
        raise DefendedConversionError(
            "defended-tree filtering failed preregistered diversity floors: "
            + "; ".join(generation_failures)
        )
    positions = [conversion_gate.position_fingerprint(r["fen"]) for r in rows]
    if len(set(positions)) != len(positions):
        raise DefendedConversionError(
            "generated slice contains a repeated supervised position"
        )
    source_games = {r["source_game_id"] for r in rows}
    if len(source_games) != len(surviving_seeds):
        raise DefendedConversionError(
            "generated slice lost a source seed; every accepted seed must survive"
        )

    branch_counts = Counter(r["branch"] for r in rows)
    meta = {
        "schema": SLICE_SCHEMA,
        "rows": len(rows),
        "rows_sha256": content_hash(rows),
        "config": asdict(config),
        "preflight": preflight,
        "generation_filter": {
            "input_seeds": len(seeds),
            "accepted_tree_seeds": len(surviving_seeds),
            "rejected_seeds": len(generation_rejections),
            "rejections": generation_rejections,
            "counts": surviving_counts,
            "rule": (
                "accept only seeds with a winning root, multiple credible "
                "defenses, and every preregistered supervised response round"
            ),
        },
        "data_diversity": {
            "source_seeds": len(surviving_seeds),
            "source_games": len(source_games),
            "supervised_positions": len(positions),
            "phase": surviving_counts["phase"],
            "opponent_cluster": surviving_counts["opponent_cluster"],
            "advantage_bucket": surviving_counts["advantage_bucket"],
            "branch": dict(sorted(branch_counts.items())),
        },
        "trees": trees,
        "interface": {
            "prompt": "chess_core.render_prompt(board with full move stack)",
            "completion": "chess_core.render_completion(move): bare UCI",
            "history_preserved": True,
        },
        "evaluation_exclusion": {
            "pack_sha256": preflight["evaluation_pack_sha256"],
            "shared_guard": "conversion_gate.exclude_holdouts",
            "removed": preflight["holdout_removed"],
        },
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(_canonical(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out)
    write_json_atomic(str(meta_path), meta)

    key = (
        f"defended_conversion_sft_{meta['rows_sha256'][:16]}"
        f"_d{config.stockfish_depth}"
    )
    meta["dataset_key"] = key
    write_json_atomic(str(meta_path), meta)
    if push:
        dataset_registry.push(
            key,
            str(out_path),
            str(meta_path),
            rows=len(rows),
            exhausted=True,
            params={
                "schema": SLICE_SCHEMA,
                "rows_sha256": meta["rows_sha256"],
                "config": asdict(config),
                "evaluation_pack_sha256": preflight[
                    "evaluation_pack_sha256"
                ],
            },
        )
    return meta


def read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows: list[dict] = []
    with open(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DefendedConversionError(
                    f"{path}:{line_no}: malformed JSON"
                ) from exc
            if not isinstance(row, dict):
                raise DefendedConversionError(f"{path}:{line_no}: row is not object")
            rows.append(row)
    return rows


def validate_ordinary_corpus(rows: list[dict], pack: dict) -> dict:
    """Prove the control/rehearsal corpus does not contain frozen holdouts.

    Ordinary SFT rows are position examples rather than attributed live-game
    records, so FEN is the mandatory boundary. If richer live provenance is
    present, ``exclude_holdouts`` also checks game/source/opponent-line
    identities. A collision fails the entire campaign rather than silently
    changing the control corpus.
    """
    checked: list[dict] = []
    for index, row in enumerate(rows):
        prompt = row.get("prompt")
        completion = row.get("completion")
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise DefendedConversionError(
                f"ordinary row {index} lacks prompt/completion strings"
            )
        fen = row.get("fen")
        if not isinstance(fen, str):
            raise DefendedConversionError(
                f"ordinary row {index} lacks FEN required for eval exclusion"
            )
        prompt_fens = re.findall(r"(?m)^FEN: (.+)$", prompt)
        history_lines = re.findall(r"(?m)^Moves so far: (.+)$", prompt)
        if len(prompt_fens) != 1 or len(history_lines) != 1:
            raise DefendedConversionError(
                f"ordinary row {index} is not a history-bound served prompt"
            )
        if prompt_fens[0] != fen:
            raise DefendedConversionError(
                f"ordinary row {index} FEN metadata does not match its prompt"
            )
        history_text = history_lines[0].strip()
        history = [] if history_text == "(none)" else history_text.split()
        if history:
            try:
                board = conversion_gate.board_from_history(history)
            except ValueError as exc:
                raise DefendedConversionError(
                    f"ordinary row {index} has illegal prompt history"
                ) from exc
            if board.fen() != fen:
                raise DefendedConversionError(
                    f"ordinary row {index} prompt history/FEN mismatch"
                )
        else:
            try:
                board = chess.Board(fen)
            except ValueError as exc:
                raise DefendedConversionError(
                    f"ordinary row {index} has invalid FEN"
                ) from exc
        cot = prompt.endswith("Reasoning:")
        expected_prompt = chess_core.render_prompt(
            board, cot=cot, perception=False
        )
        if prompt != expected_prompt:
            raise DefendedConversionError(
                f"ordinary row {index} is outside the served terse/CoT interface"
            )
        parsed = chess_core.parse_move(completion, board, cot=cot)
        if not parsed.legal or parsed.move is None:
            raise DefendedConversionError(
                f"ordinary row {index} has an illegal completion"
            )
        if cot:
            if parsed.format_ok is not True:
                raise DefendedConversionError(
                    f"ordinary row {index} has malformed CoT move tags"
                )
        elif completion != chess_core.render_completion(parsed.move):
            raise DefendedConversionError(
                f"ordinary row {index} is not an exact terse completion"
            )
        bound = dict(row)
        bound["history_uci"] = history
        bound["position_fingerprint"] = conversion_gate.position_fingerprint(
            board.fen()
        )
        live_keys = (
            "game_id",
            "game_moves_uci",
            "our_color",
            "opponent",
            "source_game_fingerprint",
            "opponent_line_fingerprint",
            "fallback_provenance",
        )
        if any(key in row for key in live_keys):
            missing = [key for key in live_keys if key not in row]
            if missing:
                raise DefendedConversionError(
                    f"ordinary row {index} has partial live provenance: "
                    + ", ".join(missing)
                )
            game_moves = row["game_moves_uci"]
            our_color = row["our_color"]
            opponent = row["opponent"]
            fallback = row["fallback_provenance"]
            if (
                not isinstance(game_moves, list)
                or not all(isinstance(move, str) for move in game_moves)
                or game_moves[: len(history)] != history
                or our_color not in ("white", "black")
                or not isinstance(opponent, str)
                or not opponent
                or not isinstance(fallback, dict)
                or fallback.get("known") is not True
                or fallback.get("fired") is not False
            ):
                raise DefendedConversionError(
                    f"ordinary row {index} has unauthenticated live provenance"
                )
            source_fp = conversion_gate.game_fingerprint(game_moves, our_color)
            line_fp = conversion_gate.opponent_line_fingerprint(
                history, our_color, opponent
            )
            if row["source_game_fingerprint"] != source_fp:
                raise DefendedConversionError(
                    f"ordinary row {index} source-game fingerprint mismatch"
                )
            if row["opponent_line_fingerprint"] != line_fp:
                raise DefendedConversionError(
                    f"ordinary row {index} opponent-line fingerprint mismatch"
                )
        checked.append(bound)
    kept, removed = conversion_gate.exclude_holdouts(checked, pack)
    if len(kept) != len(checked):
        detail = ", ".join(f"{key}={value}" for key, value in removed.items() if value)
        raise DefendedConversionError(
            "ordinary corpus overlaps the frozen conversion evaluation pack "
            f"({detail}); refusing both arms"
        )
    return {
        "rows_checked": len(checked),
        "evaluation_pack_sha256": pack["positions_sha256"],
        "holdout_removed": removed,
        "rule": (
            "every row structurally binds prompt, FEN, and legal served-interface "
            "completion; non-empty histories must replay exactly, while standard "
            "position-only rows use explicit Moves so far: (none); shared game/"
            "position/source-game/opponent-line exclusion guard; any collision fails"
        ),
    }


def _token_count(tokenizer, row: dict) -> int:
    try:
        return len(tokenizer.encode(row["prompt"], add_special_tokens=False)) + len(
            tokenizer.encode(row["completion"], add_special_tokens=False)
        )
    except (KeyError, TypeError) as exc:
        raise DefendedConversionError(
            "every corpus row needs prompt/completion strings"
        ) from exc


def _stable_row_key(row: dict, seed: int) -> str:
    return hashlib.sha256(
        f"{seed}:".encode("ascii") + _canonical(row).encode("utf-8")
    ).hexdigest()


def _interface_mode(row: dict) -> str:
    return "cot" if row.get("prompt", "").endswith("Reasoning:") else "terse"


def _cot_to_terse_control(row: dict) -> dict | None:
    """Render an unused standard CoT example as the same served terse action.

    This is only for control-slot token matching.  The underlying ordinary
    position and demonstrated move are unchanged; full replay history is kept.
    Position-only CoT rows are skipped because rendering them from their FEN
    would not provide the long, history-bearing control examples this reserve
    is intended to supply.
    """
    if _interface_mode(row) != "cot":
        return None
    prompt = row.get("prompt")
    completion = row.get("completion")
    fen = row.get("fen")
    if not all(isinstance(value, str) and value for value in (prompt, completion, fen)):
        return None
    history_lines = re.findall(r"(?m)^Moves so far: (.+)$", prompt)
    if len(history_lines) != 1 or history_lines[0].strip() == "(none)":
        return None
    history = history_lines[0].split()
    board = chess.Board()
    try:
        for uci in history:
            board.push_uci(uci)
    except (ValueError, chess.IllegalMoveError):
        return None
    if board.fen() != fen:
        return None
    parsed = chess_core.parse_move(completion, board, cot=True)
    if not parsed.legal or parsed.move is None or parsed.format_ok is not True:
        return None
    converted = dict(row)
    converted["prompt"] = chess_core.render_prompt(
        board, cot=False, perception=False
    )
    converted["completion"] = chess_core.render_completion(parsed.move)
    converted["control_reserve_transform"] = "served-cot-to-terse/1"
    return converted


def build_token_matched_corpora(
    ordinary_rows: list[dict],
    treatment_rows: list[dict],
    tokenizer,
    *,
    total_rows: int,
    treatment_rows_count: int,
    seed: int = 570,
    max_relative_gap: float = 0.005,
) -> tuple[list[dict], list[dict], dict]:
    """Create equal-row A/B corpora with a hard tokenizer-budget tolerance.

    Common ordinary rows are byte-identical across arms.  Fixed treatment slots
    use distinct defended examples; the corresponding control slots are chosen
    from a disjoint ordinary reserve by nearest exact tokenizer length.
    """
    if not (0 < treatment_rows_count < total_rows):
        raise DefendedConversionError("treatment row count must be within budget")
    if len(treatment_rows) < treatment_rows_count:
        raise DefendedConversionError(
            f"defended slice has {len(treatment_rows)} rows but the fixed dose "
            f"requires {treatment_rows_count}; repeating lines is forbidden"
        )
    ordinary = sorted(ordinary_rows, key=lambda r: _stable_row_key(r, seed))
    treatment = sorted(
        treatment_rows, key=lambda r: _stable_row_key(r, seed + 1)
    )[:treatment_rows_count]
    required_treatment_fields = (
        "fen",
        "source_seed_id",
        "phase",
        "opponent_cluster",
        "advantage_bucket",
        "branch",
    )
    for row in treatment:
        missing = [field for field in required_treatment_fields if field not in row]
        if missing:
            raise DefendedConversionError(
                "defended treatment row is missing provenance/diversity fields: "
                + ", ".join(missing)
            )
    common_n = total_rows - treatment_rows_count
    if len(ordinary) < common_n + treatment_rows_count:
        raise DefendedConversionError(
            f"ordinary corpus has {len(ordinary)} rows; need at least "
            f"{common_n + treatment_rows_count} for common rows plus matching reserve"
        )
    common = ordinary[:common_n]
    reserve: list[dict] = []
    converted_reserve = 0
    for row in ordinary[common_n:]:
        if _interface_mode(row) == "terse":
            reserve.append(row)
            continue
        converted = _cot_to_terse_control(row)
        if converted is not None:
            reserve.append(converted)
            converted_reserve += 1
    if len(reserve) < treatment_rows_count:
        raise DefendedConversionError(
            f"ordinary corpus has only {len(reserve)} unused terse rows; need "
            f"{treatment_rows_count} for terse-for-terse token matching"
        )

    # Greedy one-to-one nearest matching over every unused ordinary row.
    # Standard CoT rows are deterministically re-rendered through the served
    # terse interface, preserving their position, move, and complete history.
    # Deterministic tie-break = original stable order.
    available = [
        (_token_count(tokenizer, row), index, row)
        for index, row in enumerate(reserve)
    ]
    control_slots: list[dict] = []
    for trt in sorted(treatment, key=lambda r: _token_count(tokenizer, r)):
        target = _token_count(tokenizer, trt)
        best_i = min(
            range(len(available)),
            key=lambda i: (
                abs(available[i][0] - target),
                available[i][0],
                available[i][1],
            ),
        )
        _, _, picked = available.pop(best_i)
        control_slots.append(picked)
    control_slots.sort(key=lambda r: _stable_row_key(r, seed + 2))
    treatment.sort(key=lambda r: _stable_row_key(r, seed + 2))

    # Spread changed slots through the fixed logical order rather than creating
    # a contiguous curriculum. sft_train applies the same seeded shuffle to both
    # equal-length files, preserving matched slot positions.
    ctl = list(common)
    trt = list(common)
    for i, (control_row, treatment_row) in enumerate(
        zip(control_slots, treatment)
    ):
        position = min(len(ctl), (i * total_rows) // treatment_rows_count)
        ctl.insert(position, control_row)
        trt.insert(position, treatment_row)
    if len(ctl) != total_rows or len(trt) != total_rows:
        raise AssertionError("corpus schedule did not preserve fixed row budget")

    ctl_tokens = sum(_token_count(tokenizer, row) for row in ctl)
    trt_tokens = sum(_token_count(tokenizer, row) for row in trt)
    gap = trt_tokens - ctl_tokens
    relative = abs(gap) / max(1, ctl_tokens)
    if relative > max_relative_gap:
        raise DefendedConversionError(
            f"token-matching failed: treatment-control gap {gap:+d} tokens "
            f"({relative:.3%}) exceeds preregistered {max_relative_gap:.3%}"
        )
    treatment_diversity = {
        "source_seeds": len({r["source_seed_id"] for r in treatment}),
        "phase": dict(sorted(Counter(r["phase"] for r in treatment).items())),
        "opponent_cluster": dict(
            sorted(Counter(r["opponent_cluster"] for r in treatment).items())
        ),
        "advantage_bucket": dict(
            sorted(Counter(r["advantage_bucket"] for r in treatment).items())
        ),
        "branch": dict(sorted(Counter(r["branch"] for r in treatment).items())),
    }
    minimum_treatment_seeds = min(32, treatment_rows_count)
    if treatment_diversity["source_seeds"] < minimum_treatment_seeds:
        raise DefendedConversionError(
            "fixed treatment dose is too concentrated: "
            f"{treatment_diversity['source_seeds']} source seeds < "
            f"{minimum_treatment_seeds}"
        )
    report = {
        "total_rows_per_arm": total_rows,
        "common_ordinary_rows": common_n,
        "changed_slots": treatment_rows_count,
        "treatment_fraction": treatment_rows_count / total_rows,
        "distinct_treatment_rows": len(
            {conversion_gate.position_fingerprint(r["fen"]) for r in treatment}
        ),
        "control_tokens": ctl_tokens,
        "treatment_tokens": trt_tokens,
        "token_gap": gap,
        "relative_token_gap": relative,
        "max_relative_token_gap": max_relative_gap,
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "seed": seed,
        "treatment_diversity": treatment_diversity,
        "minimum_treatment_source_seeds": minimum_treatment_seeds,
        "control_reserve_rows": len(reserve),
        "control_reserve_cot_to_terse": converted_reserve,
        "control_interface_modes": dict(
            sorted(Counter(_interface_mode(row) for row in ctl).items())
        ),
        "treatment_interface_modes": dict(
            sorted(Counter(_interface_mode(row) for row in trt).items())
        ),
    }
    if report["control_interface_modes"] != report["treatment_interface_modes"]:
        raise DefendedConversionError(
            "control/treatment interface composition differs; defended terse "
            "rows must replace ordinary terse rows"
        )
    return ctl, trt, report


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(_canonical(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build fallback-free defended-conversion SFT demonstrations"
    )
    parser.add_argument("--split", required=True)
    parser.add_argument("--eval-pack", default=str(DEFAULT_EVAL_PACK))
    parser.add_argument("--out", default=str(DEFAULT_SLICE))
    parser.add_argument("--meta", default=str(DEFAULT_META))
    parser.add_argument("--depth", type=int, default=BuildConfig.stockfish_depth)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args(argv)
    config = BuildConfig(stockfish_depth=args.depth)
    meta = build_slice(
        args.split,
        eval_pack_path=args.eval_pack,
        out_path=args.out,
        meta_path=args.meta,
        config=config,
        push=not args.no_push,
    )
    print(dumps_safe({
        "slice": args.out,
        "meta": args.meta,
        "rows": meta["rows"],
        "rows_sha256": meta["rows_sha256"],
        "dataset_key": meta["dataset_key"],
        "data_diversity": meta["data_diversity"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())