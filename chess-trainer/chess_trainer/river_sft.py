"""
river_sft -- arm-file guarded River SFT launcher
=================================================

This is the CLI entry point for launching an SFT fine-tuning run on River AI.
It mirrors the arm-file guarding pattern used by all other trainer launchers
in this project: the workflow won't start unless the arm file exists, and it
removes the arm file before training so a crash doesn't auto-relaunch.

Usage (via the workflow launcher)::

    # 1. Arm the launcher
    touch chess-trainer/artifacts/.arm-river-sft
    # 2. Start the workflow (or restart it in the Replit UI)
    # The workflow command is:
    #   CHESS_PROVIDER=river PYTHONPATH=chess-trainer python -m chess_trainer.river_sft

Environment variables
---------------------
CHESS_PROVIDER          Must be "river" (set automatically by the workflow)
RIVER_API_KEY           River bearer token (from Replit Secrets)
RIVER_BASE_MODEL        Base model override (default: Qwen/Qwen3.6-35B-A3B-FP8)
SFT_DATASET_PATH        Path to the chess-trainer JSONL dataset
CKPT_PREFIX             Checkpoint registry prefix -- isolates river pointers
                        from live tinker:// entries (e.g. CKPT_PREFIX=river_)
LORA_RANK               LoRA rank (default: 32; River hard-limits to 32)
SFT_LR                  Learning rate (default: 2e-4)
SFT_EPOCHS              Number of epochs (default: 1)
SFT_BATCH_SIZE          Batch size (default: 64)
SFT_CHECKPOINT_EVERY    Save a mid-epoch checkpoint every N steps (0=end only)
RUN_ID                  Run identifier for the run-status contract
                        (default: river_sft)

After the run completes, the river:// inference checkpoint path is printed and
registered in the checkpoint registry.  To evaluate or serve it, set
CHESS_PROVIDER=river and point the server at the registered checkpoint.
"""

from __future__ import annotations

import os
import sys

_ARM_FILE = os.path.join(
    os.path.dirname(__file__), "..", "artifacts", ".arm-river-sft"
)
_ARM_FILE = os.path.normpath(_ARM_FILE)


def _check_arm_file() -> bool:
    """Return True if the arm file exists; remove it if so (one-shot)."""
    if not os.path.exists(_ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            "To launch intentionally:\n"
            f"  touch {_ARM_FILE}\n"
            "  restart this workflow (or re-run this module)."
        )
        return False
    os.remove(_ARM_FILE)
    print(f"Arm file found and removed: {_ARM_FILE}")
    return True


def main() -> None:
    if not _check_arm_file():
        sys.exit(0)

    # Confirm the provider is set to river.
    provider = os.environ.get("CHESS_PROVIDER", "")
    if provider.lower() != "river":
        print(
            "ERROR: CHESS_PROVIDER must be 'river' to run this launcher.\n"
            "Set CHESS_PROVIDER=river in the workflow environment."
        )
        sys.exit(1)

    # Fail loudly if the API key is missing, before spending time on anything else.
    from chess_trainer.river_io import _get_api_key

    try:
        _get_api_key()
    except EnvironmentError as e:
        print(f"LAUNCH ERROR: {e}")
        sys.exit(1)

    from chess_trainer.config import CONFIG
    from chess_trainer import data_pipeline
    from chess_trainer.river_io import run_sft
    from chess_trainer.run_status import RunStatus

    print(CONFIG.summary())
    print(f"Provider: {provider}")

    dataset_path = os.environ.get("SFT_DATASET_PATH", data_pipeline.DEFAULT_DATASET_PATH)
    run_id = os.environ.get("RUN_ID", "river_sft")

    rs = RunStatus(run=run_id, kind="sft", phase="init")

    try:
        infer_path = run_sft(dataset_path, run_id, rs, config=CONFIG)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    print()
    print("=" * 60)
    print("River SFT complete.")
    print(f"  Inference checkpoint: {infer_path}")
    print()
    print("To evaluate this checkpoint:")
    print("  CHESS_PROVIDER=river python -m chess_trainer.evaluate")
    print()
    print("To serve this checkpoint via the chess engine:")
    print(f"  CHESS_PROVIDER=river python -m chess_trainer.webapp.server")
    print("=" * 60)


if __name__ == "__main__":
    main()
