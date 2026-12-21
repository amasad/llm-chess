"""
fireworks_value_sft -- arm-file guarded launcher for the action-value lane
===========================================================================

The Fireworks SFT launcher for **action-value distillation** (arXiv
2402.04494): fine-tune the model to answer "(position, candidate move) ->
win%-bucket letter" on data from :mod:`value_data_pipeline`, then play by
scoring all legal moves and taking the argmax (see
:func:`evaluate.value_argmax_policy`).

This is a *separate, harness-assisted policy class*. The registry entry is
labeled that way, its results must never be merged with the raw
greedy/majority-vote legality numbers, and the pinned ``default`` checkpoint
is never touched.

Usage (via the workflow launcher)::

    # 1. Build the dataset (once):
    #      VALUE_MAX_EXAMPLES=60000 PYTHONPATH=chess-trainer \
    #        python -m chess_trainer.value_data_pipeline
    # 2. Arm and start:
    touch chess-trainer/artifacts/.arm-fw-value-sft
    # 3. Restart the "Fireworks Value SFT" workflow.

Environment variables (beyond the ones :mod:`fireworks_sft` documents)
-----------------------------------------------------------------------
VALUE_DATASET_PATH   dataset JSONL (default: chess-trainer/artifacts/value_dataset.jsonl)
RUN_ID               run-status doc id (default: fw_value_sft)
FW_SFT_ATTACH_JOB    re-attach to an in-flight job after a poller death; or drop
                     the job name into chess-trainer/artifacts/.fw-value-sft-attach-job
FIREWORKS_DEPLOY     "1" to attach the model to a deployment when the job ends
                     (reuses a warm READY deployment when one exists)

The launcher always runs with an implicit ``CKPT_PREFIX=value_`` unless the
caller set another prefix -- the value lane must never overwrite the move-
prediction lane's flat pointers.
"""

from __future__ import annotations

import os
import sys

# The value lane writes its own pointer keys (value_sft / value_sft_sampler)
# unless the caller explicitly chose a prefix. Must happen before importing
# chess_trainer.checkpoints (which reads CKPT_PREFIX at import time).
os.environ.setdefault("CKPT_PREFIX", "value_")

_ARTIFACTS = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts")
)
_ARM_FILE = os.path.join(_ARTIFACTS, ".arm-fw-value-sft")

DEFAULT_VALUE_DATASET_PATH = "chess-trainer/artifacts/value_dataset.jsonl"

POLICY_CLASS = "value-argmax (harness-assisted)"


def _check_arm_file() -> bool:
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

    provider = os.environ.get("CHESS_PROVIDER", "")
    if provider.lower() != "fireworks":
        print(
            "ERROR: CHESS_PROVIDER must be 'fireworks' to run this launcher.\n"
            "Set CHESS_PROVIDER=fireworks in the workflow environment."
        )
        sys.exit(1)

    from chess_trainer import checkpoints, chess_core
    from chess_trainer.config import CONFIG
    from chess_trainer.fireworks_io import ensure_deployment, run_sft_job
    from chess_trainer.run_status import RunStatus

    print(CONFIG.summary())
    print(f"Provider: {provider}")
    print(f"Policy class: {POLICY_CLASS} -- reported separately from raw legality.")

    dataset_path = os.environ.get("VALUE_DATASET_PATH", DEFAULT_VALUE_DATASET_PATH)
    run_id = os.environ.get("RUN_ID", "fw_value_sft")

    if not os.path.exists(dataset_path):
        print(
            f"ERROR: value dataset not found at {dataset_path}.\n"
            "Build it first:  VALUE_MAX_EXAMPLES=60000 "
            "python -m chess_trainer.value_data_pipeline"
        )
        sys.exit(1)

    # One-shot attach file: lets a crashed poller re-attach to the in-flight
    # Fireworks job instead of relaunching a duplicate.
    attach_file = os.path.join(_ARTIFACTS, ".fw-value-sft-attach-job")
    if not os.environ.get("FW_SFT_ATTACH_JOB") and os.path.exists(attach_file):
        with open(attach_file) as f:
            job_name = f.read().strip()
        os.remove(attach_file)
        if job_name:
            os.environ["FW_SFT_ATTACH_JOB"] = job_name
            print(f"Attach file found and consumed: {attach_file} -> {job_name}")

    rs = RunStatus(run=run_id, kind="sft", phase="init", policy_class=POLICY_CLASS)

    try:
        job = run_sft_job(
            dataset_path,
            run_id,
            rs,
            config=CONFIG,
            job_display_name=f"chess-value-sft-{run_id}",
            system_prompt=chess_core.VALUE_SYSTEM_PROMPT,
        )

        model_name = job.get("model", "")
        if not model_name:
            raise RuntimeError("Fireworks SFT job completed but returned no model name.")

        fw_path = f"fireworks://{model_name}"
        checkpoints.save_pointer(checkpoints.SFT, fw_path)

        # Attach to a deployment (reusing a warm one when live) so the
        # value-argmax harness can score candidates immediately.
        sampler_path = fw_path
        deployment = None
        if os.environ.get("FIREWORKS_DEPLOY", "1") == "1":
            rs.update(phase="deploy", force=True)
            deployment = ensure_deployment(model_name, display_name=f"value-distill-{run_id}")
            sampler_path = f"fireworks://{model_name}#{deployment}"
        checkpoints.save_pointer(checkpoints.SFT_SAMPLER, sampler_path)

        ckpt_id = checkpoints.register_checkpoint(
            checkpoints.SFT,
            sampler_path,
            label=f"Value distillation ({run_id}) [harness-assisted]",
            modes=["value"],
            metrics={
                "policy_class": POLICY_CLASS,
                "buckets": chess_core.VALUE_BUCKETS,
                "dataset": dataset_path,
                **({"deployment": deployment} if deployment else {}),
            },
        )
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    rs.finish(
        state_path=fw_path,
        sampler_path=sampler_path,
        checkpoint_id=ckpt_id,
        policy_class=POLICY_CLASS,
    )

    print()
    print("=" * 60)
    print("Fireworks value-distillation SFT complete (harness-assisted lane).")
    print(f"  Fine-tuned model : {model_name}")
    print(f"  Sampler pointer  : {sampler_path}")
    print(f"  Checkpoint id    : {ckpt_id}")
    print()
    print("Benchmark it (separate policy class, never merged with raw legality):")
    print("  touch chess-trainer/artifacts/.arm-value-bench")
    print("  restart the 'Value Bench' workflow")
    print("=" * 60)


if __name__ == "__main__":
    main()
