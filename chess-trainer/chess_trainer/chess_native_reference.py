"""Experiment-only DeepMind action-value adapter; never a serving provider.

The representation and picker below are adapted from google-deepmind/
searchless_chess (Apache-2.0; Copyright 2025 DeepMind Technologies Limited).
The adjacent provenance manifest pins the original implementation and CC-BY-4.0
weights. Offline tests compare these routines with the pinned upstream bodies.

This is NOT a Qwen checkpoint, a new training run, or an Elo result. Importing
this module needs only the project's existing numpy/chess dependencies. Native
loading is explicit, verifies bytes first, and never downloads or installs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import chess
import numpy as np


CHARACTERS = "0123456789abcdefghpnrkqPBNRQKw."
NUM_BUCKETS = 128
SEQUENCE_LENGTH = 77
CHECKPOINT_STEP = 6_400_000
SMOKE_WALL_SECONDS = 900
SMOKE_CPU_LIMIT = 2
REQUIRED_MODULES = (
    "jax", "haiku", "orbax.checkpoint", "chex", "optax",
    "grain", "apache_beam", "jaxtyping", "scipy",
)
MODEL_ARCHITECTURES = {
    # Pinned upstream src/engines/constants.py::_build_neural_engine.
    "9M": {"num_layers": 8, "embedding_dim": 256, "num_heads": 8},
    "270M": {"num_layers": 16, "embedding_dim": 1024, "num_heads": 8},
}


def tokenize_fen(fen: str) -> np.ndarray:
    """Upstream absolute orientation, clocks retained; no color mirroring.

    Black's bishop and Black-to-move both use the existing 'b' character.
    Castling is the compact FEN rights string padded on the right, NOT four
    independently occupied slots. These details are part of the trained input.
    """
    board, side, castling, ep, half, full = fen.split(" ")
    text = side
    for char in board.replace("/", ""):
        text += "." * int(char) if char in "12345678" else char
    text += ("" if castling == "-" else castling).ljust(4, ".")
    text += ".." if ep == "-" else ep
    text += half.ljust(3, ".") + full.ljust(3, ".")
    if len(text) != SEQUENCE_LENGTH:
        raise ValueError("FEN is outside upstream's 77-token representation")
    return np.array([CHARACTERS.index(c) for c in text], dtype=np.uint8)


def action_vocabulary() -> dict[str, int]:
    """Exact upstream 1,968 action IDs, including all underpromotions."""
    moves = []
    board = chess.BaseBoard.empty()
    for square in range(64):
        targets = []
        for piece in ("Q", "N"):
            board.set_piece_at(square, chess.Piece.from_symbol(piece))
            targets.extend(board.attacks(square))
        board.remove_piece_at(square)
        moves.extend(chess.square_name(square) + chess.square_name(t) for t in targets)
    for rank, next_rank in (("2", "1"), ("7", "8")):
        for i, file in enumerate("abcdefgh"):
            destinations = [file]
            if i > 0:
                destinations.append("abcdefgh"[i - 1])
            if i < 7:
                destinations.append("abcdefgh"[i + 1])
            for dest in destinations:
                moves.extend(f"{file}{rank}{dest}{next_rank}{p}" for p in "qrbn")
    if len(set(moves)) != 1968:
        raise RuntimeError("Upstream action vocabulary no longer matches")
    return {move: i for i, move in enumerate(moves)}


MOVE_TO_ACTION = action_vocabulary()
BUCKET_VALUES = (np.arange(NUM_BUCKETS, dtype=np.float64) + 0.5) / NUM_BUCKETS


def action_sequences(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    """One [77 FEN tokens, action ID, dummy return=0] row per legal action."""
    if board.chess960 or not board.is_valid():
        raise ValueError("Reference supports valid standard-chess boards only")
    moves = sorted(board.legal_moves, key=lambda move: MOVE_TO_ACTION[move.uci()])
    if not moves or board.is_game_over():
        raise ValueError("No decision to score on a terminal board")
    fen = tokenize_fen(board.fen()).astype(np.int32)
    rows = np.tile(np.append(fen, [0, 0]), (len(moves), 1)).astype(np.int32)
    rows[:, -2] = [MOVE_TO_ACTION[move.uci()] for move in moves]
    return moves, rows


def expected_values(log_probs: np.ndarray, count: int) -> np.ndarray:
    """Decode normalized bucket LOG probabilities, never argmax-bin or WDL.

    P(return | current state, action) already describes the current mover.
    Do NOT flip bins for Black or after an action (that is the state-value
    model's different contract). Fail instead of hiding invalid model output.
    """
    log_probs = np.asarray(log_probs)
    if log_probs.shape != (count, NUM_BUCKETS):
        raise ValueError(f"Expected ({count}, 128) log probabilities, got {log_probs.shape}")
    if np.isnan(log_probs).any() or np.isposinf(log_probs).any():
        raise ValueError("Non-finite model output")
    probs = np.exp(log_probs)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=2e-5, rtol=2e-5):
        raise ValueError("Output is not normalized log probabilities")
    return np.inner(probs, BUCKET_VALUES)


def repetition_scores(
    board: chess.Board, moves: list[chess.Move], values: np.ndarray
) -> np.ndarray:
    """Match upstream's repetition override, using full history, without mutation.

    This is the external model's own policy, not the project's finishing guards.
    Upstream clamps fivefold/claimable-threefold successor values to 0.5.
    """
    scores = values.copy()
    for i, move in enumerate(moves):
        board.push(move)
        try:
            if board.is_fivefold_repetition() or board.can_claim_threefold_repetition():
                scores[i] = 0.5
        finally:
            board.pop()
    return scores


@dataclass
class ActionScores:
    moves: list[chess.Move]
    log_probs: np.ndarray
    values: np.ndarray
    selection_values: np.ndarray
    elapsed_seconds: float

    @property
    def move(self) -> chess.Move:
        # Upstream breaks ties by the lowest global action ID, NOT UCI text.
        return self.moves[int(np.argmax(self.selection_values))]


class ReferencePolicy:
    """A board->Move adapter accepted by the existing matched-game runner."""

    def __init__(self, predict_fn):
        self.predict_fn = predict_fn

    def analyse(self, board: chess.Board) -> ActionScores:
        started = time.perf_counter()
        moves, sequences = action_sequences(board)
        output = np.asarray(self.predict_fn(sequences))
        if output.shape != (len(moves), SEQUENCE_LENGTH + 2, NUM_BUCKETS):
            raise ValueError(f"Unexpected upstream predictor shape: {output.shape}")
        log_probs = output[:, -1]
        values = expected_values(log_probs, len(moves))
        scores = repetition_scores(board, moves, values)
        return ActionScores(moves, log_probs, values, scores, time.perf_counter() - started)

    def __call__(self, board: chess.Board) -> chess.Move:
        return self.analyse(board).move

    def batch_policy(self, boards):
        """Existing Elo batch-policy seam. No fallback or random substitutions."""
        from chess_trainer.evaluate import PolicyMove

        return [
            PolicyMove(move=self(board), from_model=True, forfeit=False, format_ok=True)
            for board in boards
        ]


def runtime_preflight() -> dict:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            missing.append(module)
    versions = {}
    for package in (
        "numpy", "chess", "jax", "jaxlib", "dm-haiku", "orbax-checkpoint",
        "chex", "optax", "grain", "grain-nightly", "apache-beam", "jaxtyping", "scipy",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version.split()[0], "installed": versions, "missing": missing,
        "upstream_documented_python": "3.10",
        "runtime_parity_verified": False,
        "weight_smoke": "blocked_missing_dependencies" if missing else "not_run",
        "paid_cap_usd": 0, "paid_execution_authorized": False,
    }


def load_native(source_dir: Path, checkpoint_root: Path, *, model: str = "9M"):
    """Load a trusted pinned model via untouched upstream transformer/checkpoint code.

    Must be invoked in a dedicated CPU smoke process AFTER install approval.
    Source directory must be named searchless_chess so upstream's absolute
    imports are unambiguous. No global cwd changes; no registry writes.
    """
    from chess_trainer.chess_native_reference_assets import (
        verify_checkpoint, verify_upstream,
    )

    if model not in MODEL_ARCHITECTURES:
        raise ValueError(f"unsupported native model label: {model!r}")
    source_dir = source_dir.resolve()
    verify_upstream(source_dir)
    checkpoint_step_dir = verify_checkpoint(checkpoint_root, model=model)
    preflight = runtime_preflight()
    if preflight["missing"]:
        raise RuntimeError(f"Native smoke blocked; missing: {preflight['missing']}. No auto-install.")
    if source_dir.name != "searchless_chess":
        raise ValueError("Pinned checkout directory must be named searchless_chess")
    if any(n == "searchless_chess" or n.startswith("searchless_chess.") for n in sys.modules):
        raise RuntimeError("Run native smoke in a fresh process; upstream already imported")
    if "jax" in sys.modules:
        raise RuntimeError("Run native smoke before importing JAX")
    os.environ["JAX_PLATFORMS"] = "cpu"  # no accidental GPU allocation/use
    # Do not generate unpinned executable caches in the verified source tree.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_dir.parent))
    from jax import random as jrandom
    from searchless_chess.src import tokenizer, training_utils, transformer, utils
    from searchless_chess.src.engines import neural_engines

    architecture = MODEL_ARCHITECTURES[model]
    cfg = transformer.TransformerConfig(
        vocab_size=utils.NUM_ACTIONS, output_size=128,
        pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2,
        num_heads=architecture["num_heads"], num_layers=architecture["num_layers"],
        embedding_dim=architecture["embedding_dim"], apply_post_ln=True,
        apply_qk_layernorm=False, use_causal_mask=False,
    )
    predictor = transformer.build_transformer_predictor(config=cfg)
    params = training_utils.load_parameters(
        checkpoint_dir=str(checkpoint_step_dir.parent),
        params=predictor.initial_params(
            rng=jrandom.PRNGKey(1), targets=np.ones((1, 1), dtype=np.uint32),
        ),
        step=CHECKPOINT_STEP, use_ema_params=False,
    )
    predict = neural_engines.wrap_predict_fn(predictor, params, batch_size=1)
    _, bins = utils.get_uniform_buckets_edges_values(128)
    original = neural_engines.ActionValueEngine(return_buckets_values=bins, predict_fn=predict)
    return ReferencePolicy(predict), original


def load_native_9m(source_dir: Path, checkpoint_root: Path):
    """Compatibility spelling for the explicit 9M native loader."""
    return load_native(source_dir, checkpoint_root, model="9M")


def smoke_boards(*, model: str = "9M") -> list[chess.Board]:
    """Compatibility fixtures, deliberately NOT a representative strength pack."""
    boards = [chess.Board()]
    for moves in (
        "e2e4",
        "e2e4 a7a6 e4e5 d7d5",  # legal en passant
        "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1",  # repetition with history
    ):
        board = chess.Board()
        for move in moves.split():
            board.push_uci(move)
        boards.append(board)
    boards.extend(chess.Board(fen) for fen in (
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 19 42",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 19 42",
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 80",
        "4k3/P7/8/8/8/8/7p/4K3 b - - 0 80",
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
    ))
    # The 270M preflight remains a distribution/move/determinism comparison,
    # but bounds CPU-only restore/JIT/inference to a minimal representative pair.
    return boards[:2] if model == "270M" else boards


def native_smoke(source_dir: Path, checkpoint_root: Path, *, model: str = "9M") -> dict:
    start = time.perf_counter()
    policy, original = load_native(source_dir, checkpoint_root, model=model)
    load_seconds = time.perf_counter() - start
    records = []
    for board in smoke_boards(model=model):
        before = (board.fen(), list(board.move_stack))
        scores = policy.analyse(board)
        upstream = np.asarray(original.analyse(board)["log_probs"])
        if not np.allclose(scores.log_probs, upstream, atol=1e-6, rtol=1e-6):
            raise RuntimeError("Native distribution parity failed")
        if scores.move != original.play(board):
            raise RuntimeError("Native selected-move parity failed")
        repeat = policy.analyse(board)
        if not np.allclose(scores.log_probs, repeat.log_probs, atol=1e-6, rtol=1e-6):
            raise RuntimeError("Native deterministic replay failed")
        if before != (board.fen(), list(board.move_stack)):
            raise RuntimeError("Smoke mutated game history")
        records.append({
            "root_fen": board.root().fen(),
            "moves_uci": [m.uci() for m in board.move_stack],
            "fen": board.fen(), "chosen_move": scores.move.uci(),
            "legal_moves": [m.uci() for m in scores.moves],
            "bucket_log_probs": scores.log_probs.tolist(),
            "expected_values": scores.values.tolist(),
            "selection_values": scores.selection_values.tolist(),
            "first_call_seconds": scores.elapsed_seconds,
            "warm_call_seconds": repeat.elapsed_seconds,
        })
    runtime = runtime_preflight()
    runtime.update(runtime_parity_verified=True, weight_smoke="passed")
    return {
        "stage": f"{model}_native_compatibility_only", "model": model, "passed": True,
        "strength_evaluation": "not_run", "model_origin": "DeepMind external CC-BY-4.0",
        "runtime": runtime, "load_seconds": load_seconds,
        "batch_size": 1, "records": records, "new_paid_spend_usd": 0,
        "resource_limits": {
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "wall_seconds": SMOKE_WALL_SECONDS,
            "supervised": os.environ.get("_CHESS_NATIVE_SMOKE_SUPERVISED") == "1",
        },
    }


def supervised_smoke(source: Path, checkpoint: Path, output: Path, *, model: str = "9M") -> None:
    """Bound the entire native process (imports/restore/JIT/inference included).

    A fresh process restricts affinity before NumPy/JAX import; all descendants
    inherit it. The parent kills the process group at the deadline, including
    children. No paid compute provisioning exists in this path.
    """
    from chess_trainer.pointer_file import write_json_atomic

    cpus = sorted(os.sched_getaffinity(0))[:SMOKE_CPU_LIMIT]
    if not cpus:
        raise RuntimeError("No CPU available for smoke")
    bootstrap = (
        "import os,runpy;"
        f"os.sched_setaffinity(0,{cpus!r});"
        "runpy.run_module('chess_trainer.chess_native_reference',run_name='__main__')"
    )
    env = os.environ.copy()
    env.update(
        _CHESS_NATIVE_SMOKE_SUPERVISED="1", JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    command = [
        sys.executable, "-c", bootstrap, "_smoke-worker",
        "--allow-local-smoke", "--source", str(source.resolve()),
        "--checkpoint", str(checkpoint.resolve()), "--output", str(output.resolve()),
        "--model", model,
    ]
    write_json_atomic(str(output), {
        "stage": f"{model}_native_compatibility_only", "model": model, "status": "running",
        "passed": False, "strength_evaluation": "not_run",
        "cpu_affinity": cpus, "wall_seconds": SMOKE_WALL_SECONDS,
    })
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        returncode = process.wait(timeout=SMOKE_WALL_SECONDS)
        if returncode:
            raise RuntimeError(f"Native smoke failed with exit status {returncode}")
    except BaseException as exc:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write_json_atomic(str(output), {
            "stage": f"{model}_native_compatibility_only", "model": model, "status": "failed",
            "passed": False, "strength_evaluation": "not_run",
            "error": type(exc).__name__,
            "cpu_affinity": cpus, "wall_seconds": SMOKE_WALL_SECONDS,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "_smoke-worker"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-local-smoke", action="store_true")
    parser.add_argument("--model", choices=tuple(MODEL_ARCHITECTURES), default="9M")
    args = parser.parse_args()
    if args.stage == "preflight":
        result = runtime_preflight()
    else:
        if not args.allow_local_smoke or not args.source or not args.checkpoint or not args.output:
            parser.error("smoke requires --allow-local-smoke, --source, --checkpoint, --output")
        if args.stage == "smoke":
            supervised_smoke(args.source, args.checkpoint, args.output, model=args.model)
            return
        if os.environ.get("_CHESS_NATIVE_SMOKE_SUPERVISED") != "1":
            parser.error("internal worker requires the supervised smoke entry point")
        if len(os.sched_getaffinity(0)) > SMOKE_CPU_LIMIT:
            parser.error("internal worker affinity exceeds the CPU limit")
        result = native_smoke(args.source, args.checkpoint, model=args.model)
    if args.output:
        from chess_trainer.pointer_file import write_json_atomic
        write_json_atomic(str(args.output), result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()