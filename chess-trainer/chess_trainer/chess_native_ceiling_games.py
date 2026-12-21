"""Immutable, candidate-only native-ceiling game collection.

This module deliberately contains no checkpoint discovery, provisioning, paid
provider, registry, or analysis code.  Callers must supply an explicit run
identity and (for candidate games) a policy callable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import chess
import chess.engine

from chess_trainer.pointer_file import write_json_atomic

PLAN = Path(__file__).parents[1] / "docs/research/chess_native_reference/ceiling/plan.frozen.json"
OPENINGS = PLAN.with_name("openings.json")
SEED = 588000
RUNGS = (1700, 1900, 2000, 2100, 2300, 2500, 2700, 2900)
EDGES = ((1700, 1900), (1900, 2000), (2000, 2100), (2100, 2300),
         (2300, 2500), (2500, 2700), (2700, 2900), (1700, 2000),
         (1900, 2100), (2100, 2500), (2500, 2900))
BINARY = "/nix/store/l4y0zjkvmnbqwz8grmb34d280n599i75-stockfish-17/bin/stockfish"
BINARY_SHA256 = "c6e9c394649d11d8ce72789b423d9d8768f4ad1473f334283c1d4de329a31603"
MOVE_TIME = .05
MAX_PLIES = 300


class InfrastructureError(RuntimeError):
    """A primary run cannot continue without replacing or hiding evidence."""


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_hash(value: Any) -> str:
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _load_inputs() -> tuple[dict, dict]:
    plan_raw, openings_raw = PLAN.read_bytes(), OPENINGS.read_bytes()
    plan, openings = json.loads(plan_raw), json.loads(openings_raw)
    expected = plan["frozen_input_sha256"]["openings.json"]
    if _sha_bytes(openings_raw) != expected:
        raise InfrastructureError("frozen openings hash mismatch")
    return plan, openings


def _opening(row: list) -> dict:
    return dict(zip(("id", "name", "family_id", "history_uci", "final_fen"), row))


def _initial_board(openings: dict, opening: dict) -> chess.Board:
    board = chess.Board(openings["root_fen"])
    for token in opening["history_uci"]:
        move = chess.Move.from_uci(token)
        if move not in board.legal_moves:
            raise InfrastructureError(f"illegal frozen opening move {token} in {opening['id']}")
        board.push(move)
    # Frozen FENs use python-chess's default legal-en-passant convention.  The
    # game records still use ``en_passant="fen"`` so the complete historical
    # board state is retained.  Compare canonical board positions here rather
    # than rejecting a valid history solely because an uncapturable double-pawn
    # move is rendered as (for example) ``d6`` versus ``-``.
    if board.fen() != chess.Board(opening["final_fen"]).fen():
        raise InfrastructureError(f"frozen opening FEN mismatch in {opening['id']}")
    return board


def _repair_adoption(out: Path, old_identity: dict, new_identity: dict) -> dict | None:
    path = out / "repair_adoption.json"
    if not path.exists():
        return None
    receipt_path = out / "repair_adoption.receipt.json"
    if not receipt_path.exists():
        raise InfrastructureError("repair adoption mapping lacks immutable receipt")
    raw = path.read_bytes()
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("sha") != _sha_bytes(raw):
        raise InfrastructureError("repair adoption archive receipt mismatch")
    mapping = json.loads(raw)
    claimed = mapping.pop("mapping_sha256", None)
    if claimed != _canonical_hash(mapping):
        raise InfrastructureError("repair adoption mapping hash mismatch")
    mapping["mapping_sha256"] = claimed
    if (mapping.get("old_identity_sha256") != _canonical_hash(old_identity)
            or mapping.get("new_identity_sha256") != _canonical_hash(new_identity)):
        raise InfrastructureError("repair adoption identity binding mismatch")
    return mapping


def frozen_schedule(mode: str) -> list[dict]:
    """Return the complete deterministic, interleaved schedule."""
    _, data = _load_inputs()
    rows = [_opening(row) for row in data["calibration" if mode == "calibration" else "candidate"]]
    groups = list(EDGES if mode == "calibration" else RUNGS)
    # One independently shuffled opening/color pair per group, then transpose.
    # Thus no rung/edge can be preferentially completed at the start.
    columns = []
    for index, group in enumerate(groups):
        pairs = [(row, color) for row in rows for color in ("white", "black")]
        random.Random(SEED + index).shuffle(pairs)
        columns.append([(group, row, color) for row, color in pairs])
    schedule = []
    for round_index in range(64):
        order = list(range(len(groups)))
        random.Random(SEED + 1000 + round_index).shuffle(order)
        for group_index in order:
            group, row, color = columns[group_index][round_index]
            label = f"{group[0]}-{group[1]}" if isinstance(group, tuple) else str(group)
            schedule.append({
                "game_id": f"{mode}-{label}-{row['id']}-{color}",
                "mode": mode, "group": list(group) if isinstance(group, tuple) else group,
                "opening": row, "candidate_color": color if mode == "candidate" else None,
                "lower_color": color if mode == "calibration" else None,
                "schedule_index": len(schedule),
            })
    return schedule


class _Stockfish:
    def __init__(self, binary: str, elo: int):
        self.binary, self.elo, self.engine = binary, elo, None

    def __enter__(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(self.binary)
        self.engine.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True,
                               "UCI_Elo": self.elo})
        return self

    def __call__(self, board: chess.Board):
        result = self.engine.play(board, chess.engine.Limit(time=MOVE_TIME))
        if result.move is None:
            raise InfrastructureError("Stockfish returned no move")
        return result.move, {"engine_elo": self.elo}

    def __exit__(self, *_):
        if self.engine is not None:
            self.engine.quit()


def _default_engine_factory(binary: str, elo: int):
    return _Stockfish(binary, elo)


def _invoke(actor: Callable, board: chess.Board, native: bool) -> tuple[chess.Move, dict, float, float | None]:
    before = time.monotonic()
    answer = actor(board)
    elapsed = time.monotonic() - before
    diagnostics: dict = {}
    native_latency = elapsed if native else None
    if isinstance(answer, dict):
        token = answer.get("move") or answer.get("uci") or answer.get("move_uci")
        diagnostics = {k: v for k, v in answer.items() if k not in ("move", "uci", "move_uci")}
        native_latency = diagnostics.pop("native_latency_seconds", native_latency)
    elif isinstance(answer, tuple):
        token, diagnostics = answer
        diagnostics = dict(diagnostics or {})
        native_latency = diagnostics.pop("native_latency_seconds", native_latency)
    else:
        token = answer
    move = token if isinstance(token, chess.Move) else chess.Move.from_uci(str(token))
    return move, diagnostics, elapsed, native_latency


def _outcome(board: chess.Board) -> tuple[str, str]:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return "1/2-1/2", "post_history_ply_cap"
    termination = outcome.termination.name.lower()
    return outcome.result(), termination


def validate_game_record(record: dict) -> dict:
    """Independently replay a sealed record and validate result/adjudication."""
    board = chess.Board(record["root_fen"])
    for token in record["history_uci"]:
        move = chess.Move.from_uci(token)
        if move not in board.legal_moves:
            raise ValueError("illegal opening history")
        board.push(move)
    if len(record["plies"]) > MAX_PLIES:
        raise ValueError("post-history ply cap exceeded")
    for index, ply in enumerate(record["plies"]):
        if board.is_game_over(claim_draw=False):
            raise ValueError(f"ply recorded after terminal outcome at ply {index}")
        if board.fen(en_passant="fen") != ply["pre_fen"]:
            raise ValueError(f"pre-FEN mismatch at ply {index}")
        expected_actor = "white" if board.turn else "black"
        if ply["actor_color"] != expected_actor:
            raise ValueError(f"actor color mismatch at ply {index}")
        if record["mode"] == "candidate":
            is_primary = expected_actor == record["candidate_color"]
            actor = "candidate" if is_primary else "engine"
        elif record["mode"] == "calibration":
            is_primary = expected_actor == record["lower_color"]
            actor = "lower" if is_primary else "higher"
        else:
            raise ValueError("unknown game mode")
        if ply["actor"] != actor:
            raise ValueError(f"actor identity mismatch at ply {index}")
        move = chess.Move.from_uci(ply["uci"])
        if move not in board.legal_moves:
            raise ValueError(f"illegal move at ply {index}")
        board.push(move)
        if board.fen(en_passant="fen") != ply["post_fen"]:
            raise ValueError(f"post-FEN mismatch at ply {index}")
    if board.fen(en_passant="fen") != record["final_fen"]:
        raise ValueError("final FEN mismatch")
    expected_result, expected_reason = _outcome(board)
    if len(record["plies"]) < MAX_PLIES and board.outcome(claim_draw=False) is None:
        raise ValueError("record stopped before a terminal outcome or cap")
    if record["result"] != expected_result or record["terminal_reason"] != expected_reason:
        raise ValueError("result or adjudication mismatch")
    return {"ok": True, "plies": len(record["plies"]), "result": expected_result}


def _play(spec: dict, openings: dict, binary: str, engine_factory: Callable,
          candidate: Callable | None, interrupted_path: Path,
          deadline_hook: Callable | None, admission_hook: Callable | None) -> dict:
    board = _initial_board(openings, spec["opening"])
    record = {
        "schema": "chess-native-ceiling-game/1", "game_id": spec["game_id"],
        "mode": spec["mode"], "schedule_index": spec["schedule_index"],
        "group": spec["group"], "opening_id": spec["opening"]["id"],
        "opening_name": spec["opening"]["name"], "family_id": spec["opening"]["family_id"],
        "root_fen": openings["root_fen"], "history_uci": spec["opening"]["history_uci"],
        "opening_final_fen": spec["opening"]["final_fen"],
        "candidate_color": spec["candidate_color"], "lower_color": spec["lower_color"],
        "plies": [], "complete": False,
    }
    write_json_atomic(str(interrupted_path), record)
    if admission_hook:
        admission_hook(record, 0)
    try:
        if spec["mode"] == "calibration":
            low, high = spec["group"]
            contexts = [engine_factory(binary, low), engine_factory(binary, high)]
        else:
            contexts = [engine_factory(binary, int(spec["group"]))]
        with contexts[0] as first:
            if spec["mode"] == "calibration":
                with contexts[1] as second:
                    players = {"lower": first, "higher": second}
                    return _play_loop(board, record, players, deadline_hook, admission_hook,
                                      interrupted_path)
            candidate_color = spec["candidate_color"]
            players = {"candidate": candidate, "engine": first}
            record["candidate_color"] = candidate_color
            return _play_loop(board, record, players, deadline_hook, admission_hook,
                              interrupted_path)
    except BaseException as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        record["final_fen"] = board.fen(en_passant="fen")
        write_json_atomic(str(interrupted_path), record)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise InfrastructureError(f"game {spec['game_id']} interrupted; primary run incomplete") from exc


def _play_loop(board: chess.Board, record: dict, players: dict,
               deadline_hook: Callable | None, admission_hook: Callable | None,
               checkpoint_path: Path) -> dict:
    while not board.is_game_over(claim_draw=False) and len(record["plies"]) < MAX_PLIES:
        if deadline_hook:
            deadline_hook(record["game_id"], len(record["plies"]))
        if admission_hook:
            admission_hook(record, len(record["plies"]))
        white = bool(board.turn)
        if record["mode"] == "calibration":
            lower_white = record["lower_color"] == "white"
            actor = "lower" if white == lower_white else "higher"
        else:
            candidate_white = record["candidate_color"] == "white"
            actor = "candidate" if white == candidate_white else "engine"
        pre = board.fen(en_passant="fen")
        move, diagnostics, elapsed, native_latency = _invoke(
            players[actor], board, actor == "candidate")
        # This check is intentionally identical for both actors and before push.
        if move not in board.legal_moves:
            raise InfrastructureError(f"{actor} returned illegal move {move.uci()}")
        board.push(move)
        record["plies"].append({
            "ply": len(record["plies"]) + 1, "actor": actor,
            "actor_color": "white" if white else "black", "uci": move.uci(),
            "pre_fen": pre, "post_fen": board.fen(en_passant="fen"),
            "elapsed_seconds": elapsed, "native_latency_seconds": native_latency,
            "diagnostics": diagnostics,
        })
        # The in-progress path is intentionally durable after every actor ply.
        # A process death therefore leaves evidence and makes the primary run
        # incomplete rather than causing an unnoticed replacement game.
        record["final_fen"] = board.fen(en_passant="fen")
        write_json_atomic(str(checkpoint_path), record)
    record["final_fen"] = board.fen(en_passant="fen")
    record["result"], record["terminal_reason"] = _outcome(board)
    record["complete"] = True
    validate_game_record(record)
    return record


def _run(mode: str, output_dir: str | os.PathLike, identity: dict, *,
         candidate: Callable | None, engine_factory: Callable, binary: str,
         concurrency: int, on_game_sealed: Callable | None,
         deadline_hook: Callable | None, admission_hook: Callable | None) -> dict:
    if not isinstance(identity, dict) or not identity:
        raise ValueError("an explicit non-empty run identity object is required")
    if mode == "candidate" and candidate is None:
        raise ValueError("candidate execution requires an explicitly injected callable")
    if engine_factory is _default_engine_factory:
        if binary != BINARY or _sha_file(Path(binary)) != BINARY_SHA256:
            raise InfrastructureError("exact pinned Stockfish binary/hash required")
    plan, openings = _load_inputs()
    out, games = Path(output_dir), Path(output_dir) / "games"
    games.mkdir(parents=True, exist_ok=True)
    run_identity = {
        "schema": "chess-native-ceiling-run-identity/1", "mode": mode,
        "identity": identity, "plan_sha256": _sha_file(PLAN),
        "openings_sha256": _sha_file(OPENINGS), "seed": SEED, "binary": binary,
        "binary_sha256": BINARY_SHA256, "move_time_seconds": MOVE_TIME,
        "threads": 1, "hash_mb": 16, "max_plies_after_history": MAX_PLIES,
        "archive_receipts_required": on_game_sealed is not None,
    }
    identity_path = out / "identity.json"
    if identity_path.exists():
        stored_identity = json.loads(identity_path.read_text())
        if stored_identity != run_identity:
            adoption = _repair_adoption(out, stored_identity, run_identity)
            if adoption is None:
                raise InfrastructureError("resume identity does not match sealed run identity")
            write_json_atomic(str(identity_path), run_identity)
    else:
        write_json_atomic(str(identity_path), run_identity)
    adoption = None
    adoption_path = out / "repair_adoption.json"
    if adoption_path.exists():
        receipt_path = out / "repair_adoption.receipt.json"
        raw = adoption_path.read_bytes()
        if (not receipt_path.exists()
                or json.loads(receipt_path.read_text()).get("sha") != _sha_bytes(raw)):
            raise InfrastructureError("repair adoption archive receipt mismatch")
        raw_adoption = json.loads(raw)
        claimed = raw_adoption.pop("mapping_sha256", None)
        if claimed != _canonical_hash(raw_adoption):
            raise InfrastructureError("repair adoption mapping hash mismatch")
        raw_adoption["mapping_sha256"] = claimed
        if raw_adoption.get("new_identity_sha256") != _canonical_hash(run_identity):
            raise InfrastructureError("repair adoption targets another identity")
        adoption = raw_adoption
    schedule = frozen_schedule(mode)
    sealed: dict[str, str] = {}
    receipt_hashes: dict[str, str] = {}
    state_path = out / "state.json"
    prior_state = json.loads(state_path.read_text()) if state_path.exists() else {}
    expected_games = prior_state.get("game_sha256", {})
    expected_receipts = prior_state.get("receipt_sha256", {})
    pending = []
    for spec in schedule:
        path = games / f"{spec['game_id']}.json"
        if path.exists():
            raw = path.read_bytes()
            row = json.loads(raw)
            validate_game_record(row)
            adopted = (adoption or {}).get("games", {}).get(spec["game_id"])
            identity_ok = row.get("run_identity_hash") == _canonical_hash(run_identity)
            if adopted:
                identity_ok = (adopted.get("game_sha256") == _sha_bytes(raw)
                               and row.get("run_identity_hash")
                               == adoption.get("old_identity_sha256"))
            if (not row.get("complete") or row["game_id"] != spec["game_id"]
                    or not identity_ok
                    or row.get("group") != spec["group"]
                    or row.get("opening_id") != spec["opening"]["id"]):
                raise InfrastructureError(f"invalid sealed game {spec['game_id']}")
            digest = _sha_bytes(raw)
            if spec["game_id"] in expected_games and expected_games[spec["game_id"]] != digest:
                raise InfrastructureError(f"sealed game hash mismatch: {spec['game_id']}")
            sealed[spec["game_id"]] = digest
            if on_game_sealed is not None:
                receipt_path = path.with_suffix(".receipt.json")
                if not receipt_path.exists():
                    raise InfrastructureError(f"sealed game lacks archive receipt: {spec['game_id']}")
                receipt_raw = receipt_path.read_bytes()
                receipt = json.loads(receipt_raw)
                if receipt.get("sha") != digest:
                    raise InfrastructureError(f"archive receipt hash mismatch: {spec['game_id']}")
                receipt_digest = _sha_bytes(receipt_raw)
                if (spec["game_id"] in expected_receipts
                        and expected_receipts[spec["game_id"]] != receipt_digest):
                    raise InfrastructureError(f"receipt file hash mismatch: {spec['game_id']}")
                receipt_hashes[spec["game_id"]] = receipt_digest
        else:
            pending.append(spec)
    write_json_atomic(str(state_path), {"mode": mode, "status": "running",
        "total_games": len(schedule), "sealed_games": len(sealed),
        "game_sha256": sealed, "receipt_sha256": receipt_hashes,
        "identity_hash": _canonical_hash(run_identity)})

    def work(spec):
        interrupted = games / f"{spec['game_id']}.interrupted.json"
        if interrupted.exists():
            raise InfrastructureError(f"interrupted game exists: {spec['game_id']}; no silent redo")
        row = _play(spec, openings, binary, engine_factory, candidate, interrupted,
                    deadline_hook, admission_hook)
        row["run_identity_hash"] = _canonical_hash(run_identity)
        path = games / f"{spec['game_id']}.json"
        pending_path = games / f"{spec['game_id']}.pending.json"
        write_json_atomic(str(pending_path), row)
        digest = _sha_file(pending_path)
        receipt_digest = None
        if on_game_sealed:
            # The callback consumes pending bytes.  It must durably round-trip
            # them and publish the sibling receipt before this game is locally
            # considered sealed.
            try:
                on_game_sealed(row, pending_path, digest)
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise InfrastructureError("archive callback failed; game remains pending") from exc
            pending_receipt = pending_path.with_suffix(".receipt.json")
            if not pending_receipt.exists():
                raise InfrastructureError("archive callback returned without a receipt")
            receipt_raw = pending_receipt.read_bytes()
            receipt = json.loads(receipt_raw)
            if receipt.get("sha") != digest:
                raise InfrastructureError("archive receipt does not match pending game bytes")
            receipt_digest = _sha_bytes(receipt_raw)
            os.replace(pending_receipt, path.with_suffix(".receipt.json"))
        os.replace(pending_path, path)
        # Last operation: only a locally sealed, remotely receipted game may
        # discard its durable in-progress evidence.
        interrupted.unlink()
        return spec["game_id"], digest, receipt_digest

    try:
        if concurrency == 1:
            completed = map(work, pending)
            for game_id, digest, receipt_digest in completed:
                sealed[game_id] = digest
                if receipt_digest is not None:
                    receipt_hashes[game_id] = receipt_digest
                write_json_atomic(str(state_path), {"mode": mode, "status": "running",
                    "total_games": len(schedule), "sealed_games": len(sealed),
                    "game_sha256": sealed, "receipt_sha256": receipt_hashes,
                    "identity_hash": _canonical_hash(run_identity)})
        else:
            pool = ThreadPoolExecutor(max_workers=concurrency)
            source = iter(pending)
            futures = {}
            try:
                for _ in range(concurrency):
                    spec = next(source, None)
                    if spec is not None:
                        futures[pool.submit(work, spec)] = spec
                while futures:
                    future = next(as_completed(futures))
                    futures.pop(future)
                    game_id, digest, receipt_digest = future.result()
                    sealed[game_id] = digest
                    if receipt_digest is not None:
                        receipt_hashes[game_id] = receipt_digest
                    write_json_atomic(str(state_path), {"mode": mode, "status": "running",
                        "total_games": len(schedule), "sealed_games": len(sealed),
                        "game_sha256": sealed, "receipt_sha256": receipt_hashes,
                        "identity_hash": _canonical_hash(run_identity)})
                    spec = next(source, None)
                    if spec is not None:
                        futures[pool.submit(work, spec)] = spec
            finally:
                # On failure, queued work is cancelled and no new engine or
                # candidate calls are admitted. Already-running calls finish.
                pool.shutdown(wait=True, cancel_futures=True)
    except BaseException:
        write_json_atomic(str(state_path), {"mode": mode, "status": "incomplete",
            "total_games": len(schedule), "sealed_games": len(sealed),
            "game_sha256": sealed, "receipt_sha256": receipt_hashes,
            "identity_hash": _canonical_hash(run_identity)})
        raise
    ordered = []
    for spec in schedule:
        item = {"game_id": spec["game_id"], "sha256": sealed[spec["game_id"]]}
        if on_game_sealed is not None:
            item["receipt_sha256"] = receipt_hashes[spec["game_id"]]
        ordered.append(item)
    completion = {"schema": "chess-native-ceiling-completion/1", "status": "complete",
                  "mode": mode, "identity_hash": _canonical_hash(run_identity),
                  "games": ordered, "games_manifest_sha256": _canonical_hash(ordered)}
    write_json_atomic(str(out / "completion.json"), completion)
    write_json_atomic(str(state_path), {"mode": mode, "status": "complete",
        "total_games": len(schedule), "sealed_games": len(sealed),
        "game_sha256": sealed, "receipt_sha256": receipt_hashes,
        "identity_hash": _canonical_hash(run_identity)})
    return completion


def run_calibration(output_dir, identity, *, engine_factory=_default_engine_factory,
                    binary=BINARY, concurrency=4, on_game_sealed=None,
                    deadline_hook=None, admission_hook=None):
    return _run("calibration", output_dir, identity, candidate=None,
                engine_factory=engine_factory, binary=binary, concurrency=concurrency,
                on_game_sealed=on_game_sealed, deadline_hook=deadline_hook,
                admission_hook=admission_hook)


def run_candidate(output_dir, identity, *, candidate, engine_factory=_default_engine_factory,
                  binary=BINARY, concurrency=1, on_game_sealed=None,
                  deadline_hook=None, admission_hook=None):
    return _run("candidate", output_dir, identity, candidate=candidate,
                engine_factory=engine_factory, binary=binary, concurrency=concurrency,
                on_game_sealed=on_game_sealed, deadline_hook=deadline_hook,
                admission_hook=admission_hook)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Native ceiling game collector")
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibration")
    cal.add_argument("--output-dir", required=True)
    cal.add_argument("--identity-json", required=True)
    cal.add_argument("--concurrency", type=int, default=4)
    status = sub.add_parser("status")
    status.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    # Child Stockfish and any parent-launched candidate service inherit a
    # workspace-root import path rather than the caller's current directory.
    root = str(Path(__file__).parents[1])
    os.environ["PYTHONPATH"] = root + (os.pathsep + os.environ["PYTHONPATH"]
                                      if os.environ.get("PYTHONPATH") else "")
    if args.command == "status":
        path = Path(args.output_dir) / "state.json"
        print(path.read_text() if path.exists() else json.dumps({"status": "not_started"}))
        return 0
    identity = json.loads(Path(args.identity_json).read_text())
    run_calibration(args.output_dir, identity, concurrency=args.concurrency)
    return 0


if __name__ == "__main__":
    sys.exit(main())