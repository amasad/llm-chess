"""
scale_register_live.py -- publish the in-progress scale SFT checkpoint for play
===============================================================================

One-off helper for Task #52. The user wants to *play* the scaled SFT engine
mid-run. The training loop only saves a durable *state* checkpoint (which can't
be sampled from), so this script:

  1. reads the latest durable state path + step from the status file,
  2. exports a *kept* sampler checkpoint from it (a stable snapshot; unlike the
     throwaway benchmarking sampler, this one is meant to persist),
  3. appends a registry entry pointing at that sampler.

It uses ``register_checkpoint``, which appends to the registry and NEVER touches
the pinned ``default`` -- so the deployed engine keeps playing its known-good
default. The player selects this new entry from the chess app's dropdown.

Safe to run alongside the live training workflow (same read-only pattern as
scale_bench_live: it only reads the state path the trainer already saved).

Run::

    PYTHONPATH=chess-trainer python -m chess_trainer.scale_register_live
"""

from __future__ import annotations

import json
import os
import uuid

from chess_trainer import checkpoints
from chess_trainer.tinker_io import await_future, make_service_client

STATUS_PATH = os.environ.get(
    "SFT_STATUS_PATH", "chess-trainer/artifacts/scale_sft_status.json"
)


def main() -> None:
    with open(STATUS_PATH) as f:
        status = json.load(f)
    state_path = status.get("state_path")
    step = status.get("step", "?")
    if not state_path:
        raise SystemExit(f"No durable checkpoint yet in {STATUS_PATH}.")

    print(f"Exporting a playable sampler from step {step}")
    print(f"  state: {state_path}")

    sc = make_service_client()
    tc = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "scale status state_path"))
    sampler = await_future(
        tc.save_weights_for_sampler(
            f"scale-sft-step{step}-{uuid.uuid4().hex[:8]}"
        ),
        "save_weights_for_sampler(register)",
    )
    print(f"  sampler: {sampler.path}")

    # Metrics: most recent live benchmark data point (step 2750, 6 games each).
    # Labelled with the step this entry was exported at so it's honest about the
    # gap between the exported weights and the measured numbers.
    metrics = {
        "corpus": "1M general (Lichess) + 20k endgame (Syzygy)",
        "lora_rank": 128,
        "sft_step_exported": step,
        "note": "mid-run scale SFT; metrics below from live bench @ step 2750 (6 games)",
        "greedy_completion": 0.1667,
        "greedy_median_forfeit_ply": 27,
        "sampled_completion": 0.3333,
        "sampled_median_forfeit_ply": 52.5,
    }
    cid = checkpoints.register_checkpoint(
        stage="sft",
        sampler_path=sampler.path,
        label=f"Scale SFT (1M+20k, rank 128) \u2014 step {step}",
        metrics=metrics,
        modes=["terse"],  # pure terse corpus (predates the ~8% CoT blend standard)
    )
    print(f"registered checkpoint id: {cid}")
    print(f"default is unchanged: {checkpoints.get_default_id()}")


if __name__ == "__main__":
    main()
