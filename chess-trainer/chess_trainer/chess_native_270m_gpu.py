"""GPU-only, hash-verified preflight and localhost move service for Searchless 270M.

This module is deliberately separate from ``chess_native_reference``: importing
the latter's loader would set JAX_PLATFORMS=cpu.  It never downloads, installs,
starts a provider, or binds a non-loopback socket.

The line protocol used by ``serve`` is JSON in / JSON out.  A request is
``{"fen": "...", "uci_history": ["e2e4", ...]}``; the history is replayed
from the normal initial position and must reconstruct exactly the supplied FEN.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import time
from typing import Any

# This must be before *any* import which could import JAX.  Refuse later too,
# because changing this variable after JAX initialization is not meaningful.
if "jax" not in sys.modules:
    # JAX 0.4.38's generic ``gpu`` selector probes both CUDA and ROCm.  On a
    # CUDA-only Lambda image that can fail while initializing the absent ROCm
    # plugin even though ``jax.devices()`` correctly sees the NVIDIA card.
    os.environ["JAX_PLATFORMS"] = "cuda"

import chess
import numpy as np

from chess_trainer import chess_native_reference as reference
from chess_trainer.chess_native_reference_assets import verify_checkpoint, verify_upstream


MODEL = "270M"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs/research/chess_native_reference"
SUMMARY_PATH = DOCS_DIR / "270m_smoke_summary.json"
MAX_REQUEST_BYTES = 65_536


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_hash(root: Path) -> str:
    """Hash names and contents, so reported verification is independently useful."""
    digest = hashlib.sha256()
    for item in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.as_posix()):
        digest.update(item.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(_sha256_file(item).encode("ascii") + b"\n")
    return digest.hexdigest()


def _require_gpu() -> Any:
    if "jax" in sys.modules:
        # It is safe when this module was the importer, but impossible to prove
        # the platform selection was made early in the other case.
        if os.environ.get("JAX_PLATFORMS") != "cuda":
            raise RuntimeError("JAX was imported before this GPU-only preflight")
    import jax

    devices = jax.devices()
    gpu_devices = [device for device in devices if device.platform == "gpu"]
    if not gpu_devices or not devices or any(device.platform != "gpu" for device in devices):
        raise RuntimeError(f"actual GPU required; JAX reports {devices!r}")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"actual GPU required; default backend is {jax.default_backend()!r}")
    return jax


def runtime_fingerprint(jax: Any) -> dict[str, Any]:
    """Report enough runtime state to make a later GPU comparison auditable."""
    packages = {}
    for package in ("jax", "jaxlib", "numpy", "dm-haiku", "orbax-checkpoint", "chex", "optax"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    cuda_packages = {}
    for distribution in importlib.metadata.distributions():
        name = (distribution.metadata.get("Name") or "").lower()
        if any(marker in name for marker in ("cuda", "nvidia", "cudnn", "nccl")):
            cuda_packages[name] = distribution.version
    try:
        nvidia_smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        nvidia_smi = [f"unavailable: {type(exc).__name__}: {exc}"]
    return {
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "gpu_devices": [str(device) for device in jax.devices("gpu")],
        "packages": packages,
        "cuda_runtime_packages": dict(sorted(cuda_packages.items())),
        "nvidia_smi": nvidia_smi,
        "image": {key: os.environ[key] for key in (
            "REPL_IMAGE", "REPLIT_DEPLOYMENT", "NIX_IMAGE", "CUDA_VERSION",
            "CUDA_HOME", "LD_LIBRARY_PATH",
        ) if key in os.environ},
    }


def verified_inputs(source: Path, checkpoint: Path) -> dict[str, Any]:
    """Verify every pinned member before any JAX allocation or upstream import."""
    source = verify_upstream(source)
    step = verify_checkpoint(checkpoint, model=MODEL)
    # verify_* fails closed on absent manifest hashes; record actual verified trees.
    return {
        "source_dir": str(source),
        "source_tree_sha256": _tree_hash(source),
        "checkpoint_step_dir": str(step),
        "checkpoint_tree_sha256": _tree_hash(step),
        "manifest_sha256": _sha256_file(
            Path(reference.__file__).resolve().parents[1]
            / "docs/research/chess_native_reference/upstream_manifest.json"
        ),
    }


def load_native_270m_gpu(source: Path, checkpoint: Path):
    """The pinned 270M architecture/restore semantics, with GPU selected first."""
    inputs = verified_inputs(source, checkpoint)
    if source.resolve().name != "searchless_chess":
        raise ValueError("Pinned checkout directory must be named searchless_chess")
    if any(name == "searchless_chess" or name.startswith("searchless_chess.") for name in sys.modules):
        raise RuntimeError("Run in a fresh process; upstream already imported")
    jax = _require_gpu()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source.resolve().parent))
    from jax import random as jrandom
    from searchless_chess.src import tokenizer, training_utils, transformer, utils
    from searchless_chess.src.engines import neural_engines

    architecture = reference.MODEL_ARCHITECTURES[MODEL]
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
        checkpoint_dir=str(Path(inputs["checkpoint_step_dir"]).parent),
        params=predictor.initial_params(
            rng=jrandom.PRNGKey(1), targets=np.ones((1, 1), dtype=np.uint32),
        ),
        step=reference.CHECKPOINT_STEP, use_ema_params=False,
    )
    predict = neural_engines.wrap_predict_fn(predictor, params, batch_size=1)
    _, bins = utils.get_uniform_buckets_edges_values(128)
    original = neural_engines.ActionValueEngine(return_buckets_values=bins, predict_fn=predict)
    return reference.ReferencePolicy(predict), original, inputs, jax


def stable_array_sha256(value: np.ndarray) -> str:
    """Cross-process stable comparison representation (dtype, shape, C bytes)."""
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": array.shape},
        sort_keys=True, separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()


def tracked_array_sha256(value: np.ndarray) -> str:
    """The canonical JSON hash used by the checked-in CPU smoke summary."""
    text = json.dumps(np.asarray(value).tolist(), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tracked_fixtures() -> list[dict[str, Any]]:
    try:
        result = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        fixtures = result["fixtures"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"tracked CPU smoke pins are unavailable: {exc}") from exc
    if len(fixtures) != 2:
        raise RuntimeError("tracked CPU smoke does not contain the exact 270M fixture pair")
    return fixtures


def smoke(source: Path, checkpoint: Path, cpu_reference: Path) -> dict[str, Any]:
    """Load once, compare all legal distributions/moves, and replay deterministically."""
    started = time.perf_counter()
    policy, original, inputs, jax = load_native_270m_gpu(source, checkpoint)
    load_seconds = time.perf_counter() - started
    expected = _tracked_fixtures()
    cpu_records = json.loads(cpu_reference.read_text(encoding="utf-8"))["records"]
    if len(cpu_records) != 2:
        raise RuntimeError("CPU parity evidence does not contain the exact fixture pair")
    records = []
    numerical_parity = True
    for board, tracked, cpu in zip(
        reference.smoke_boards(model=MODEL), expected, cpu_records, strict=True
    ):
        before = (board.fen(), list(board.move_stack))
        result = policy.analyse(board)
        upstream = np.asarray(original.analyse(board)["log_probs"])
        if not np.allclose(result.log_probs, upstream, atol=1e-6, rtol=1e-6):
            raise RuntimeError("GPU distribution differs from pinned upstream engine")
        if result.move != original.play(board):
            raise RuntimeError("GPU selected move differs from pinned upstream engine")
        replay = policy.analyse(board)
        if not np.array_equal(result.log_probs, replay.log_probs) or result.move != replay.move:
            raise RuntimeError("GPU deterministic replay failed")
        if before != (board.fen(), list(board.move_stack)):
            raise RuntimeError("GPU smoke mutated game history")
        hashes = {
            "bucket_log_probs_sha256": stable_array_sha256(result.log_probs),
            "expected_values_sha256": stable_array_sha256(result.values),
            "selection_values_sha256": stable_array_sha256(result.selection_values),
        }
        if result.move.uci() != tracked["chosen_move"] or len(result.moves) != tracked["legal_move_count"]:
            raise RuntimeError("GPU move/legal-action result mismatches tracked CPU smoke")
        comparisons = {}
        for name, gpu_value, cpu_key in (
            ("bucket_log_probs", result.log_probs, "bucket_log_probs"),
            ("expected_values", result.values, "expected_values"),
            ("selection_values", result.selection_values, "selection_values"),
        ):
            cpu_value = np.asarray(cpu[cpu_key])
            gpu_value = np.asarray(gpu_value)
            delta = np.abs(gpu_value - cpu_value)
            comparisons[name] = {
                "max_abs_delta": float(delta.max(initial=0)),
                "mean_abs_delta": float(delta.mean()),
                "allclose_atol_1e-5_rtol_1e-5": bool(
                    np.allclose(gpu_value, cpu_value, atol=1e-5, rtol=1e-5)
                ),
            }
            numerical_parity = numerical_parity and comparisons[name][
                "allclose_atol_1e-5_rtol_1e-5"
            ]
        records.append({
            "fen": board.fen(), "chosen_move": result.move.uci(),
            "legal_moves": [move.uci() for move in result.moves],
            "distribution_hashes": hashes, "cpu_gpu_comparisons": comparisons,
            "first_call_seconds": result.elapsed_seconds,
            "warm_call_seconds": replay.elapsed_seconds,
        })
    return {
        "schema": "chess-native-reference-270m-gpu-preflight/1",
        "passed": numerical_parity,
        "policy_equivalent_on_fixtures": True,
        "numerical_parity_atol_1e-5_rtol_1e-5": numerical_parity,
        "model": MODEL, "load_seconds": load_seconds, "records": records,
        "verified_inputs": inputs, "runtime": runtime_fingerprint(jax),
    }


def reconstruct_request(payload: Any) -> chess.Board:
    if not isinstance(payload, dict) or not isinstance(payload.get("fen"), str):
        raise ValueError("request requires string field 'fen'")
    history = payload.get("uci_history")
    if not isinstance(history, list) or not all(isinstance(move, str) for move in history):
        raise ValueError("request requires complete string-list field 'uci_history'")
    board = chess.Board()
    for uci in history:
        try:
            board.push_uci(uci)
        except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError, ValueError) as exc:
            raise ValueError(f"illegal history move {uci!r}") from exc
    try:
        supplied = chess.Board(payload["fen"])
    except ValueError as exc:
        raise ValueError("invalid FEN") from exc
    if board.fen(en_passant="fen") != supplied.fen(en_passant="fen"):
        raise ValueError("FEN does not exactly match the board reconstructed from complete UCI history")
    return board


def serve(source: Path, checkpoint: Path, port: int) -> None:
    policy, _, inputs, jax = load_native_270m_gpu(source, checkpoint)
    def attestation():
        # This is intentionally served on the same loopback-only connection as
        # moves.  The runner binds it before it opens any paid incumbent client.
        evidence = Path(os.environ.get("CHESS_NATIVE_GPU_PREFLIGHT", ""))
        return {"ok": True, "kind": "attestation", "model": MODEL,
                "checkpoint_step": reference.CHECKPOINT_STEP,
                "service_sha256": _sha256_file(Path(__file__).resolve()),
                "source_tree_sha256": _tree_hash(source),
                "checkpoint_tree_sha256": _tree_hash(checkpoint),
                "model_config": reference.MODEL_ARCHITECTURES[MODEL],
                "jax_backend": jax.default_backend(),
                "jax_devices": [str(d) for d in jax.devices()],
                "gpu_preflight_evidence": str(evidence),
                "gpu_preflight_sha256": _sha256_file(evidence) if evidence.is_file() else None,
                "checkpoint_inputs": inputs}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            raw = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if len(raw) > MAX_REQUEST_BYTES:
                response = {"ok": False, "error": "request exceeds 65536 bytes"}
            else:
                try:
                    payload = json.loads(raw)
                    if payload == {"op": "attest"}:
                        response = attestation()
                    else:
                        board = reconstruct_request(payload)
                        started = time.perf_counter()
                        move = policy(board).uci()
                        history = payload["uci_history"]
                        response = {"ok": True, "uci": move, "move_uci": move,
                                    "fen": board.fen(en_passant="fen"),
                                    "uci_history": history,
                                    "history_sha256": hashlib.sha256(
                                        json.dumps(history, separators=(",", ":")).encode()).hexdigest(),
                                    "latency_seconds": time.perf_counter() - started}
                except (ValueError, json.JSONDecodeError) as exc:
                    response = {"ok": False, "error": str(exc)}
            self.wfile.write(json.dumps(response, allow_nan=False).encode("utf-8") + b"\n")

    class LocalServer(socketserver.TCPServer):
        allow_reuse_address = True

    with LocalServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "smoke", "serve"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-reference", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.source, args.checkpoint, args.port)
        return
    if args.command == "preflight":
        inputs = verified_inputs(args.source, args.checkpoint)
        jax = _require_gpu()
        result = {"passed": True, "model": MODEL, "verified_inputs": inputs,
                  "runtime": runtime_fingerprint(jax)}
    else:
        if not args.cpu_reference:
            parser.error("smoke requires --cpu-reference from an isolated pinned CPU run")
        result = smoke(args.source, args.checkpoint, args.cpu_reference)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()