"""Frozen 64-position native 270M CPU/GPU gate and loopback move service.

This is an experiment instrument.  It performs no acquisition, installation,
model loading, or socket binding at import time.  CPU and GPU entry points are
separate processes because the verified native loaders deliberately pin
different JAX platforms.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socketserver
import sys
import tempfile
import time
from typing import Any

import chess
import numpy as np

from chess_trainer import chess_native_reference as reference
from chess_trainer.chess_native_reference_assets import verify_checkpoint, verify_upstream


MODEL = "270M"
MAX_REQUEST_BYTES = 65_536
DOCS = Path(__file__).resolve().parents[1] / "docs/research/chess_native_reference/ceiling"
FIXTURES = DOCS / "parity_fixtures.json"
OPENINGS = DOCS / "openings.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file()),
                       key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256_file(path).encode() + b"\n")
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _fen(board: chess.Board) -> str:
    return board.fen(en_passant="fen")


def load_fixtures(fixtures_path: Path = FIXTURES,
                  openings_path: Path = OPENINGS) -> list[dict[str, Any]]:
    """Resolve the 40 opening references and validate all frozen board histories."""
    raw = json.loads(fixtures_path.read_text(encoding="utf-8"))
    openings = json.loads(openings_path.read_text(encoding="utf-8"))
    if raw.get("frozen") is not True or raw.get("count") != 64:
        raise ValueError("parity fixture set is not the frozen 64-position set")
    root = openings["root_fen"]
    indexed = {}
    for section in ("candidate", "calibration"):
        for row in openings[section]:
            indexed[row[0]] = {
                "opening_id": row[0], "name": row[1], "family_id": row[2],
                "root_fen": root, "history_uci": row[3], "final_fen": row[4],
                "tags": ["opening_reference"],
            }
    resolved = []
    for row in raw["fixtures"]:
        fixture_id = row[0]
        if len(row) == 2:
            prefix, opening_id = row[1].split(":", 1)
            if prefix != "openings" or opening_id not in indexed:
                raise ValueError(f"{fixture_id}: unresolved opening reference")
            item = dict(indexed[opening_id])
            item.update(id=fixture_id, opening_reference=row[1])
        elif len(row) == 5:
            item = {
                "id": fixture_id, "root_fen": row[1], "history_uci": row[2],
                "final_fen": row[3], "tags": row[4],
            }
        else:
            raise ValueError(f"{fixture_id}: invalid fixture row")
        board = replay_board(item["root_fen"], item["history_uci"], item["final_fen"])
        if board.is_game_over(claim_draw=False):
            raise ValueError(f"{fixture_id}: fixture is automatically terminal")
        if "claimable_threefold" in item["tags"] and not board.can_claim_threefold_repetition():
            raise ValueError(f"{fixture_id}: repetition tag is not satisfied")
        resolved.append(item)
    if len(resolved) != 64 or len({row["id"] for row in resolved}) != 64:
        raise ValueError("fixture IDs are not exactly 64 unique values")
    return resolved


def replay_board(root_fen: str, history_uci: list[str],
                 final_fen: str | None = None) -> chess.Board:
    try:
        board = chess.Board(root_fen)
    except ValueError as exc:
        raise ValueError("invalid root FEN") from exc
    if not board.is_valid():
        raise ValueError("invalid root board")
    for uci in history_uci:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError as exc:
            raise ValueError(f"invalid history move {uci!r}") from exc
        if move not in board.legal_moves:
            raise ValueError(f"illegal history move {uci!r}")
        board.push(move)
        if not board.is_valid():
            raise ValueError(f"invalid board after history move {uci!r}")
    # Frozen openings were authored with python-chess's default (legal en-passant)
    # FEN spelling.  Explicit en-passant fixtures have a legal capture, so their
    # stored spelling is identical under either mode.
    if final_fen is not None and board.fen() != final_fen:
        raise ValueError("history does not reconstruct the exact final FEN")
    return board


def _identity(source: Path, checkpoint: Path, fixtures_path: Path,
              openings_path: Path) -> dict[str, Any]:
    source = verify_upstream(source)
    step = verify_checkpoint(checkpoint, model=MODEL)
    return {
        "model": MODEL,
        "source_tree_sha256": tree_sha256(source),
        "checkpoint_tree_sha256": tree_sha256(step),
        "fixtures_sha256": sha256_file(fixtures_path),
        "openings_sha256": sha256_file(openings_path),
        "instrument_sha256": sha256_file(Path(__file__).resolve()),
        "checkpoint_step": reference.CHECKPOINT_STEP,
    }


def _runtime() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "chess", "jax", "jaxlib", "dm-haiku",
                 "orbax-checkpoint", "chex", "optax"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0], "packages": packages,
        "platform_selection": os.environ.get("JAX_PLATFORMS"),
    }


def _record(fixture: dict[str, Any], scores: Any) -> dict[str, Any]:
    moves = [move.uci() for move in scores.moves]
    action_ids = [reference.MOVE_TO_ACTION[move] for move in moves]
    return {
        "id": fixture["id"], "opening_reference": fixture.get("opening_reference"),
        "root_fen": fixture["root_fen"], "history_uci": fixture["history_uci"],
        "final_fen": fixture["final_fen"], "tags": fixture["tags"],
        "legal_moves_uci": moves, "upstream_action_ids": action_ids,
        "log_probs": np.asarray(scores.log_probs).tolist(),
        "values": np.asarray(scores.values).tolist(),
        "selection_values": np.asarray(scores.selection_values).tolist(),
        "chosen_move": scores.move.uci(),
        "native_elapsed_seconds": float(scores.elapsed_seconds),
    }


def cpu_reference(source: Path, checkpoint: Path, output: Path,
                  *, fixtures_path: Path = FIXTURES,
                  openings_path: Path = OPENINGS) -> dict[str, Any]:
    """Load the verified CPU model once and checkpoint after each single analysis."""
    fixtures = load_fixtures(fixtures_path, openings_path)
    identity = _identity(source, checkpoint, fixtures_path, openings_path)
    records: list[dict[str, Any]] = []
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        if prior.get("identity") != identity:
            raise RuntimeError("CPU checkpoint identity does not match current inputs")
        records = prior.get("records", [])
        if [r.get("id") for r in records] != [f["id"] for f in fixtures[:len(records)]]:
            raise RuntimeError("CPU checkpoint is not an exact fixture prefix")
        if prior.get("status") == "complete" and len(records) == 64:
            return prior
    started = time.perf_counter()
    policy, _ = reference.load_native(source, checkpoint, model=MODEL)
    load_seconds = time.perf_counter() - started
    document = {
        "schema": "chess-native-ceiling-cpu-reference/1", "status": "in_progress",
        "identity": identity, "records": records, "runtime": _runtime(),
        "load_seconds": load_seconds,
    }
    for fixture in fixtures[len(records):]:
        board = replay_board(fixture["root_fen"], fixture["history_uci"], fixture["final_fen"])
        before = (_fen(board), tuple(board.move_stack))
        scores = policy.analyse(board)  # exactly one native call per unfinished fixture
        if before != (_fen(board), tuple(board.move_stack)):
            raise RuntimeError(f"{fixture['id']}: native analysis mutated board history")
        document["records"].append(_record(fixture, scores))
        _atomic_json(output, document)
    document["status"] = "complete"
    document["completed_records"] = 64
    document["evidence_sha256"] = _canonical_hash(document["records"])
    _atomic_json(output, document)
    return document


def _as_array(record: dict[str, Any], name: str) -> np.ndarray:
    value = np.asarray(record[name])
    if not np.isfinite(value).all():
        raise RuntimeError(f"{record.get('id')}: non-finite {name}")
    return value


def gpu_gate(source: Path, checkpoint: Path, cpu_path: Path, output: Path,
             *, fixtures_path: Path = FIXTURES,
             openings_path: Path = OPENINGS) -> dict[str, Any]:
    """Require exact behavioral parity; report non-fatal CPU/GPU numeric drift."""
    cpu = json.loads(cpu_path.read_text(encoding="utf-8"))
    fixtures = load_fixtures(fixtures_path, openings_path)
    identity = _identity(source, checkpoint, fixtures_path, openings_path)
    if cpu.get("status") != "complete" or cpu.get("identity") != identity:
        raise RuntimeError("CPU reference is incomplete or identity-mismatched")
    if len(cpu.get("records", [])) != 64:
        raise RuntimeError("CPU reference does not contain 64 records")
    # Lazy import is mandatory: this module selects CUDA before importing JAX.
    from chess_trainer.chess_native_270m_gpu import (
        load_native_270m_gpu, runtime_fingerprint,
    )
    started = time.perf_counter()
    policy, _, gpu_inputs, jax = load_native_270m_gpu(source, checkpoint)
    load_seconds = time.perf_counter() - started
    records = []
    behavioral_failures = []
    numerical_pass = True
    for fixture, expected in zip(fixtures, cpu["records"], strict=True):
        board = replay_board(fixture["root_fen"], fixture["history_uci"], fixture["final_fen"])
        before = (_fen(board), tuple(board.move_stack))
        first = policy.analyse(board)
        second = policy.analyse(board)
        gpu_a, gpu_b = _record(fixture, first), _record(fixture, second)
        failures = []
        if before != (_fen(board), tuple(board.move_stack)):
            failures.append("history_mutation")
        for key in ("legal_moves_uci", "upstream_action_ids", "chosen_move"):
            if gpu_a[key] != expected[key]:
                failures.append(f"cpu_gpu_{key}")
            if gpu_a[key] != gpu_b[key]:
                failures.append(f"gpu_replay_{key}")
        for key in ("log_probs", "values", "selection_values"):
            a, b, c = _as_array(gpu_a, key), _as_array(gpu_b, key), _as_array(expected, key)
            if not np.array_equal(a, b):
                failures.append(f"gpu_replay_{key}")
        if first.move != first.moves[int(np.argmax(first.selection_values))]:
            failures.append("tie_break")
        comparisons = {}
        for key in ("log_probs", "values", "selection_values"):
            a, c = _as_array(gpu_a, key), _as_array(expected, key)
            if a.shape != c.shape:
                failures.append(f"cpu_gpu_{key}_shape")
                comparisons[key] = {"shape_match": False}
                numerical_pass = False
                continue
            delta = np.abs(a - c)
            close = bool(np.allclose(a, c, atol=1e-5, rtol=1e-5))
            numerical_pass &= close
            comparisons[key] = {
                "shape_match": True, "max_abs_delta": float(delta.max(initial=0)),
                "mean_abs_delta": float(delta.mean()), "allclose_atol_rtol_1e-5": close,
            }
        if failures:
            behavioral_failures.append({"id": fixture["id"], "failures": failures})
        records.append({
            "id": fixture["id"], "chosen_move": gpu_a["chosen_move"],
            "legal_moves_uci": gpu_a["legal_moves_uci"],
            "upstream_action_ids": gpu_a["upstream_action_ids"],
            "first_native_seconds": gpu_a["native_elapsed_seconds"],
            "second_native_seconds": gpu_b["native_elapsed_seconds"],
            "cpu_gpu": comparisons,
            "gpu_replay_hashes": {
                key: [_canonical_hash(gpu_a[key]), _canonical_hash(gpu_b[key])]
                for key in ("log_probs", "values", "selection_values")
            },
        })
    passed = not behavioral_failures
    result = {
        "schema": "chess-native-ceiling-gpu-gate/1", "status": "passed" if passed else "failed",
        "passed": passed, "rating_allowed": passed, "identity": identity,
        "cpu_reference_sha256": sha256_file(cpu_path),
        "behavioral_failures": behavioral_failures,
        "numerical_cpu_gpu_atol_rtol_1e-5": numerical_pass,
        "numerical_failure_is_nonfatal_when_behavior_matches": True,
        "records": records, "load_seconds": load_seconds,
        "runtime": runtime_fingerprint(jax), "gpu_verified_inputs": gpu_inputs,
    }
    result["gate_hash"] = _canonical_hash({k: v for k, v in result.items() if k != "gate_hash"})
    _atomic_json(output, result)
    if not passed:
        raise RuntimeError("hard GPU policy gate failed; no rating is allowed")
    return result


def reconstruct_request(payload: Any) -> chess.Board:
    if not isinstance(payload, dict) or not isinstance(payload.get("fen"), str):
        raise ValueError("request requires string field 'fen'")
    history = payload.get("uci_history")
    if not isinstance(history, list) or not all(isinstance(move, str) for move in history):
        raise ValueError("request requires complete string-list field 'uci_history'")
    root = payload.get("root_fen", chess.STARTING_FEN)
    if not isinstance(root, str):
        raise ValueError("root_fen must be a string")
    board = replay_board(root, history)
    try:
        supplied = chess.Board(payload["fen"])
    except ValueError as exc:
        raise ValueError("invalid input FEN") from exc
    if _fen(board) != _fen(supplied):
        raise ValueError("input FEN does not exactly match root/history replay")
    if board.is_game_over(claim_draw=False):
        raise ValueError("request position is automatically terminal")
    return board


def serve(source: Path, checkpoint: Path, gate_path: Path, port: int) -> None:
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    identity = _identity(source, checkpoint, FIXTURES, OPENINGS)
    if gate.get("passed") is not True or gate.get("rating_allowed") is not True:
        raise RuntimeError("a passed hard GPU gate is required before serving")
    if gate.get("identity") != identity:
        raise RuntimeError("GPU gate identity does not match service inputs")
    expected_gate_hash = _canonical_hash({k: v for k, v in gate.items() if k != "gate_hash"})
    if gate.get("gate_hash") != expected_gate_hash:
        raise RuntimeError("GPU gate content hash is invalid")
    from chess_trainer.chess_native_270m_gpu import (
        load_native_270m_gpu, runtime_fingerprint,
    )
    policy, _, inputs, jax = load_native_270m_gpu(source, checkpoint)
    attestation = {
        "ok": True, "kind": "attestation", "model": MODEL,
        "instrument_sha256": identity["instrument_sha256"],
        "source_tree_sha256": identity["source_tree_sha256"],
        "checkpoint_tree_sha256": identity["checkpoint_tree_sha256"],
        "gate_hash": gate["gate_hash"], "gate_file_sha256": sha256_file(gate_path),
        "runtime": runtime_fingerprint(jax), "checkpoint_inputs": inputs,
    }

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            try:
                if len(raw) > MAX_REQUEST_BYTES:
                    raise ValueError("request exceeds 65536 bytes")
                payload = json.loads(raw)
                if payload == {"op": "attest"}:
                    answer = attestation
                else:
                    board = reconstruct_request(payload)
                    scores = policy.analyse(board)
                    move = scores.move.uci()
                    history = payload["uci_history"]
                    answer = {
                        "ok": True, "uci": move, "move_uci": move,
                        "fen": _fen(board), "input_fen": payload["fen"],
                        "root_fen": payload.get("root_fen", chess.STARTING_FEN),
                        "uci_history": history,
                        "history_sha256": hashlib.sha256(json.dumps(
                            history, separators=(",", ":")).encode()).hexdigest(),
                        "native_seconds": float(scores.elapsed_seconds),
                        "latency_seconds": float(scores.elapsed_seconds),
                    }
            except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
                answer = {"ok": False, "error": str(exc)}
            self.wfile.write(json.dumps(answer, allow_nan=False).encode() + b"\n")

    class LoopbackServer(socketserver.TCPServer):
        allow_reuse_address = True

    with LoopbackServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("cpu-reference", "gate", "serve"))
    parser.add_argument("--mode", choices=("cpu", "gate", "serve"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-reference", type=Path)
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    mode = args.mode or {"cpu-reference": "cpu"}.get(args.command, args.command)
    if mode is None:
        parser.error("provide --mode cpu|gate|serve (or a command)")
    if mode == "cpu":
        if not args.output:
            parser.error("cpu mode requires --output")
        cpu_reference(args.source, args.checkpoint, args.output)
    elif mode == "gate":
        if not args.output or not args.cpu_reference:
            parser.error("gate mode requires --cpu-reference and --output")
        gpu_gate(args.source, args.checkpoint, args.cpu_reference, args.output)
    else:
        if not args.gate_report:
            parser.error("serve mode requires --gate-report")
        serve(args.source, args.checkpoint, args.gate_report, args.port)


if __name__ == "__main__":
    main()