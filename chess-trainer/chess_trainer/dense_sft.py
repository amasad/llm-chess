"""
dense_sft -- arm-file guarded launcher for the dense enumerate-and-score lane
=============================================================================

One-shot pipeline: build the dense-CoT corpus (cache/object-storage backed),
run a Fireworks SFT job (base model = ``FIREWORKS_BASE_MODEL``; the original
lane trained from the Qwen3-8B base, the curriculum retry warm-starts from
the full-weight merge of the best terse 10M checkpoint so legality is already
in the weights before the trace format is taught), deploy the fine-tune
(Qwen3-8B fine-tunes need a dedicated deployment), register the checkpoint
under CKPT_PREFIX pointers (the app default is never touched), then run the
dense benchmark inline and write the phase-2 gate verdict into the run doc.

Arm-file guarded (package installs reboot ALL workflows; a disarmed launcher
exits cleanly instead of relaunching a training run)::

    touch chess-trainer/artifacts/.arm-dense-sft
    # then restart the "Dense CoT Lane" workflow

Crash/reboot recovery: the Fireworks job runs server-side. If the poller is
rebooted mid-job, re-attach without retraining::

    echo "<job resource name>" > chess-trainer/artifacts/.fw-sft-attach-job
    touch chess-trainer/artifacts/.arm-dense-sft   # and restart the workflow

The corpus build resumes from its cache automatically.

Environment (set by the workflow): CHESS_PROVIDER=fireworks, CKPT_PREFIX=dense_,
RUN_ID=dense_cot, LORA_RANK, SFT_BATCH_SIZE, DENSE_MAX_POSITIONS, ...
"""

from __future__ import annotations

import os
import sys

_ART_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts")
)
_ARM_FILE = os.path.join(_ART_DIR, ".arm-dense-sft")

DENSE_SYSTEM_PROMPT = (
    "You are a chess engine. List every legal move with a score, then commit "
    "the best move in <move></move> tags."
)


def _check_arm_file() -> bool:
    if not os.path.exists(_ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            f"To launch intentionally:\n  touch {_ARM_FILE}\n"
            "  restart this workflow."
        )
        return False
    os.remove(_ARM_FILE)
    print(f"Arm file found and removed: {_ARM_FILE}")
    return True


def main() -> None:
    if not _check_arm_file():
        sys.exit(0)

    if os.environ.get("CHESS_PROVIDER", "").lower() != "fireworks":
        print("ERROR: CHESS_PROVIDER must be 'fireworks' for the dense lane.")
        sys.exit(1)

    from chess_trainer import checkpoints, dense_benchmark, dense_data_pipeline
    from chess_trainer.config import CONFIG
    from chess_trainer.fireworks_io import ensure_deployment, run_sft_job
    from chess_trainer.run_status import RunStatus

    print(CONFIG.summary())
    run_id = os.environ.get("RUN_ID", "dense_cot")
    dataset_path = os.environ.get(
        "DENSE_DATASET_PATH", dense_data_pipeline.DEFAULT_DENSE_DATASET_PATH
    )

    # One-shot attach file (crash recovery; see module docstring).
    attach_file = os.path.join(_ART_DIR, ".fw-sft-attach-job")
    if not os.environ.get("FW_SFT_ATTACH_JOB") and os.path.exists(attach_file):
        with open(attach_file) as f:
            job_name = f.read().strip()
        os.remove(attach_file)
        if job_name:
            os.environ["FW_SFT_ATTACH_JOB"] = job_name
            print(f"Attach file consumed: {job_name}")

    rs = RunStatus(run=run_id, kind="sft", phase="build_corpus")
    try:
        # ------------------------------------------------------------------
        # Phase 1: corpus (idempotent; resumes from cache / object storage)
        # ------------------------------------------------------------------
        target = CONFIG.dense_max_positions
        have = 0
        if os.path.exists(dataset_path):
            with open(dataset_path) as f:
                have = sum(1 for line in f if line.strip())
        if have >= target:
            print(f"Corpus already built: {have} rows at {dataset_path}")
        else:
            rows = dense_data_pipeline.build(dataset_path, max_examples=target)
            rs.update(phase="build_corpus", force=True,
                      metrics={"corpus_rows": rows})

        # ------------------------------------------------------------------
        # Phase 2: Fireworks SFT from the BASE model
        # ------------------------------------------------------------------
        rs.update(phase="sft", force=True)
        job = run_sft_job(
            dataset_path, run_id, rs, config=CONFIG,
            job_display_name=f"chess-dense-{run_id}",
            system_prompt=DENSE_SYSTEM_PROMPT,
        )
        model_name = job.get("model", "")
        if not model_name:
            raise RuntimeError("Fireworks SFT job returned no model name.")

        fw_path = f"fireworks://{model_name}"
        checkpoints.save_pointer(checkpoints.SFT, fw_path)
        ckpt_id = checkpoints.register_checkpoint(
            checkpoints.SFT, fw_path,
            label=f"Dense enumerate-and-score CoT SFT ({run_id})",
            modes=["dense"],
        )

        # ------------------------------------------------------------------
        # Phase 3: dedicated deployment (required for Qwen3-8B fine-tunes)
        # ------------------------------------------------------------------
        rs.update(phase="deploy", force=True)
        deployment = ensure_deployment(model_name, display_name=f"dense-cot-{run_id}")
        deployed_path = f"fireworks://{model_name}#{deployment}"
        checkpoints.save_pointer(checkpoints.SFT_SAMPLER, deployed_path)

        # ------------------------------------------------------------------
        # Phase 4: benchmark + phase-2 gate verdict (inline; owns the doc)
        # ------------------------------------------------------------------
        rs.update(phase="benchmark", force=True)
        results = dense_benchmark.run_benchmark(rs=rs)

        checkpoints.annotate_checkpoint(
            ckpt_id,
            label=(
                f"Dense enumerate-and-score CoT SFT ({run_id}) "
                f"greedy={results['greedy'].get('completion_rate', 0):.0%} "
                f"sampled={results['sampled'].get('completion_rate', 0):.0%} "
                f"enum_recall={results['enumeration'].get('list_recall', 0):.2f}"
            ),
            metrics={
                "policy_class": "dense enumerate-and-score CoT (raw text)",
                "greedy": results["greedy"],
                "sampled": results["sampled"],
                "enumeration": results["enumeration"],
                "deployment": deployment,
                "verdict": results["verdict"],
            },
        )
        rs.finish(
            state_path=fw_path,
            sampler_path=deployed_path,
            checkpoint_id=ckpt_id,
            verdict=results["verdict"],
        )
        print("=" * 60)
        print("Dense CoT lane complete.")
        print(f"  Checkpoint : {ckpt_id}")
        print(f"  Sampler    : {deployed_path}")
        print(f"  {results['verdict']}")
        print("=" * 60)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
