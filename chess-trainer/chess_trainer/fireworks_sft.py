"""
fireworks_sft -- arm-file guarded Fireworks SFT launcher
=========================================================

This is the CLI entry point for launching an SFT fine-tuning job on Fireworks
AI.  It mirrors the arm-file guarding pattern used by all other trainer
launchers in this project: the workflow won't start unless the arm file exists,
and it removes the arm file before training so a crash doesn't auto-relaunch.

Usage (via the workflow launcher)::

    # 1. Arm the launcher
    touch chess-trainer/artifacts/.arm-fw-sft
    # 2. Start the workflow (or restart it in the Replit UI)
    # The workflow command is:
    #   PYTHONPATH=chess-trainer python -m chess_trainer.fireworks_sft

Environment variables
---------------------
CHESS_PROVIDER          Must be "fireworks" (set automatically by the workflow)
FIREWORKS_API_KEY       Fireworks bearer token (from Replit Secrets)
FIREWORKS_BASE_MODEL    Base model for fine-tuning (default: qwen3-8b)
FIREWORKS_MODEL         Set this AFTER a job completes to point inference at
                        the new fine-tuned model (the job writes it for you)
SFT_DATASET_PATH        Path to the chess-trainer JSONL dataset
FW_SFT_STATUS_PATH      Where to write the run status JSON
                        (default: chess-trainer/artifacts/fw_sft_status.json)
LORA_RANK               LoRA rank (default: 32)
SFT_LR                  Learning rate (default: 2e-4)
SFT_EPOCHS              Number of epochs (default: 1)
SFT_BATCH_SIZE          Batch size (default: 64)
CKPT_PREFIX             Checkpoint registry prefix (isolates pointers from live
                        tinker:// entries)
"""

from __future__ import annotations

import os
import sys

_ARM_FILE = os.path.join(
    os.path.dirname(__file__), "..", "artifacts", ".arm-fw-sft"
)
_ARM_FILE = os.path.normpath(_ARM_FILE)


def _check_arm_file() -> bool:
    """Return True if the arm file exists; remove it if so (one-shot)."""
    if not os.path.exists(_ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            f"To launch intentionally:\n"
            f"  touch {_ARM_FILE}\n"
            f"  restart this workflow (or re-run this module)."
        )
        return False
    os.remove(_ARM_FILE)
    print(f"Arm file found and removed: {_ARM_FILE}")
    return True


def main() -> None:
    if not _check_arm_file():
        sys.exit(0)

    # Confirm the provider is set to fireworks.
    provider = os.environ.get("CHESS_PROVIDER", "")
    if provider.lower() != "fireworks":
        print(
            "ERROR: CHESS_PROVIDER must be 'fireworks' to run this launcher.\n"
            "Set CHESS_PROVIDER=fireworks in the workflow environment."
        )
        sys.exit(1)

    from chess_trainer.config import CONFIG
    from chess_trainer import data_pipeline, checkpoints
    from chess_trainer.fireworks_io import run_sft_job, deploy_fine_tuned_model
    from chess_trainer.run_status import RunStatus

    print(CONFIG.summary())
    print(f"Provider: {provider}")

    status_path = os.environ.get("FW_SFT_STATUS_PATH",
                                 "chess-trainer/artifacts/fw_sft_status.json")
    dataset_path = os.environ.get("SFT_DATASET_PATH",
                                  data_pipeline.DEFAULT_DATASET_PATH)
    run_id = os.environ.get("RUN_ID", "fw_sft")

    # Optional attach mode (opt-in, never baked into the workflow command):
    # if FW_SFT_ATTACH_JOB is unset but a one-shot attach file exists, consume
    # it.  This lets a crashed poller re-attach to an in-flight Fireworks job:
    #   echo "<job resource name>" > chess-trainer/artifacts/.fw-sft-attach-job
    attach_file = os.path.join(os.path.dirname(_ARM_FILE), ".fw-sft-attach-job")
    if not os.environ.get("FW_SFT_ATTACH_JOB") and os.path.exists(attach_file):
        with open(attach_file) as f:
            job_name = f.read().strip()
        os.remove(attach_file)
        if job_name:
            os.environ["FW_SFT_ATTACH_JOB"] = job_name
            print(f"Attach file found and consumed: {attach_file} -> {job_name}")

    rs = RunStatus(run=run_id, kind="sft", phase="init")

    try:
        job = run_sft_job(dataset_path, run_id, rs, config=CONFIG,
                          job_display_name=f"chess-sft-{run_id}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    model_name = job.get("model", "")
    if not model_name:
        msg = "Fireworks SFT job completed but returned no model name."
        rs.fail(error=msg)
        raise RuntimeError(msg)

    # Register the fine-tuned model as a checkpoint (fireworks:// pointer).
    fw_path = f"fireworks://{model_name}"
    checkpoints.save_pointer(checkpoints.SFT, fw_path)
    ckpt_id = checkpoints.register_checkpoint(
        checkpoints.SFT, fw_path,
        label=f"Fireworks SFT ({run_id})",
        modes=checkpoints.modes_from_env("SFT_MODES"),
    )

    # Optionally deploy immediately (requires FIREWORKS_DEPLOY=1).
    deployed_model = None
    if os.environ.get("FIREWORKS_DEPLOY") == "1":
        print(f"[fireworks_sft] Deploying {model_name} ...")
        deployed_model = deploy_fine_tuned_model(
            model_name, display_name=f"chess-engine-{run_id}"
        )
        print(f"[fireworks_sft] Deployed model: {deployed_model}")
        # Also store the deployed path as a sampler pointer.
        deployed_fw_path = f"fireworks://{deployed_model}"
        checkpoints.save_pointer(checkpoints.SFT_SAMPLER, deployed_fw_path)
        # Update the registry entry with the deployed path.
        checkpoints.annotate_checkpoint(
            ckpt_id,
            label=f"Fireworks SFT ({run_id}) [deployed]",
            metrics={"deployed_model": deployed_model},
        )

    rs.finish(
        state_path=fw_path,
        sampler_path=f"fireworks://{deployed_model}" if deployed_model else fw_path,
        checkpoint_id=ckpt_id,
    )

    print()
    print("=" * 60)
    print("Fireworks SFT complete.")
    print(f"  Fine-tuned model : {model_name}")
    print(f"  Checkpoint id    : {ckpt_id}")
    if deployed_model:
        print(f"  Deployed model   : {deployed_model}")
        print()
        print("Set this env var to route inference through the new model:")
        print(f"  FIREWORKS_MODEL={deployed_model}")
    else:
        print()
        print("Next steps:")
        print("  1. Deploy the model:")
        print(f"       FIREWORKS_DEPLOY=1 python -m chess_trainer.fireworks_sft")
        print("  2. Or deploy via the Fireworks console and set:")
        print(f"       FIREWORKS_MODEL=<deployed-model-name>")
    print("=" * 60)


if __name__ == "__main__":
    main()
