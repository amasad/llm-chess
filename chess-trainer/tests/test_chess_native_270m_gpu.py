"""Contract tests only: no JAX import or checkpoint/model loading."""

import chess
import numpy as np
import pytest

from chess_trainer import chess_native_270m_gpu as gpu


def test_stable_array_hash_includes_shape_and_dtype():
    assert gpu.stable_array_sha256(np.array([1], dtype=np.int32)) != gpu.stable_array_sha256(
        np.array([1], dtype=np.int64)
    )
    assert len(gpu.tracked_array_sha256(np.array([.5], dtype=np.float64))) == 64
    assert gpu.stable_array_sha256(np.array([1, 2], dtype=np.int32)) == gpu.stable_array_sha256(
        np.array([1, 2], dtype=np.int32)
    )


def test_history_reconstruction_requires_exact_final_fen():
    board = chess.Board()
    board.push_uci("e2e4")
    request = {"fen": board.fen(en_passant="fen"), "uci_history": ["e2e4"]}
    rebuilt = gpu.reconstruct_request(request)
    assert rebuilt.fen(en_passant="fen") == board.fen(en_passant="fen")
    with pytest.raises(ValueError, match="does not exactly match"):
        gpu.reconstruct_request({"fen": chess.STARTING_FEN, "uci_history": ["e2e4"]})


def test_history_reconstruction_rejects_missing_or_illegal_history():
    with pytest.raises(ValueError, match="complete"):
        gpu.reconstruct_request({"fen": chess.STARTING_FEN})
    with pytest.raises(ValueError, match="illegal history"):
        gpu.reconstruct_request({"fen": chess.STARTING_FEN, "uci_history": ["e2e5"]})


def test_gpu_module_selects_cuda_not_generic_gpu():
    # JAX 0.4.38's generic GPU selector also probes ROCm and fails on a
    # CUDA-only Lambda image.  Keep this exact platform selection pinned.
    assert gpu.os.environ["JAX_PLATFORMS"] == "cuda"