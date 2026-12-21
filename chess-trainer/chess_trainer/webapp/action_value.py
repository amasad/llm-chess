"""Web-only access to the trained action-value model; never promotes the bot."""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

MODEL_ID = "av_main"
SHA256 = "c39b4a0a1c83fe7b45b7d0d4ab754b10992afd17cf3d55cce6dcf90853f523cb"
CHECKPOINT = Path(__file__).resolve().parents[2] / "artifacts/av_gpu/av_main/latest.npz"
STORAGE_KEY = f"models/action-value/{MODEL_ID}/{SHA256}.npz"


def entry() -> dict:
    return {
        "id": MODEL_ID,
        "label": "Action-value chess · av_main",
        "stage": "action_value",
        "created": None,
        "metrics": {},
        "sampler_path": f"local-av://{MODEL_ID}",
    }


def _verified(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == SHA256


def ensure_checkpoint() -> Path:
    if _verified(CHECKPOINT):
        return CHECKPOINT
    from chess_trainer import object_store

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".download")
    try:
        if not object_store.download_file(STORAGE_KEY, str(temporary)):
            raise RuntimeError("The av_main checkpoint could not be restored from storage.")
        if not _verified(temporary):
            raise RuntimeError("The av_main checkpoint failed its integrity check.")
        temporary.replace(CHECKPOINT)
    finally:
        temporary.unlink(missing_ok=True)
    return CHECKPOINT


class ActionValueClient:
    """Serialize CPU inference and initialization; fail rather than substitute."""

    def __init__(self):
        self._lock = threading.Lock()
        self._player = None

    def move(self, board):
        with self._lock:
            if self._player is None:
                os.environ.setdefault("JAX_PLATFORMS", "cpu")
                os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
                from chess_trainer.av_model import Player

                self._player = Player(ensure_checkpoint())
            # Player temporarily pushes/pops moves for the repetition rule.
            # Keep the caller's board untouched, preserving its whole history.
            move = self._player(board.copy(stack=True))
            if move not in board.legal_moves:
                raise RuntimeError("The action-value model returned an illegal move.")
            return move


CLIENT = ActionValueClient()


def loaded_client() -> dict:
    # Actual loading happens in the bounded inference thread, not on the
    # streaming request's asyncio event loop.
    return {
        "id": MODEL_ID, "client": CLIENT, "tokenizer": None,
        "stage": "action_value", "provider": "local-av",
    }
