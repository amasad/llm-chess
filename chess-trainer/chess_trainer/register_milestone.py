"""
register_milestone -- record a training milestone in the checkpoint registry
=============================================================================

Appends a labelled entry to the append-only checkpoint **registry** in
checkpoints.json (the same registry the webapp's checkpoint dropdown reads),
without touching the pinned ``default``. This means a new milestone becomes
*selectable* in the UI immediately, while the live app keeps playing whatever
checkpoint is pinned as default until someone explicitly promotes a new one.

Usage (from workspace root with PYTHONPATH=chess-trainer)::

    CKPT_PREFIX=v2_ MILESTONE_LABEL="v2 RL (78 steps)" \\
      MILESTONE_METRICS='{"legal_rate_greedy":0.83,"avg_cp_loss":220}' \\
      python -u -m chess_trainer.register_milestone

The reproducible full config lives in the campaign outcome note; the registry
entry keeps a compact set of headline metrics for the dropdown to display.
"""

from __future__ import annotations

import json
import os

from chess_trainer import checkpoints


def register(label: str, metrics: dict | None = None,
             modes: list[str] | None = None) -> str:
    """Append a milestone to the registry (does not change the default)."""
    sampler_path = checkpoints.load_pointer(checkpoints.RL_SAMPLER)
    if not sampler_path:
        raise SystemExit(
            f"No sampler path found for key '{checkpoints.RL_SAMPLER}'. "
            "Run RL training first."
        )

    checkpoint_id = checkpoints.register_checkpoint(
        stage="rl",
        sampler_path=sampler_path,
        label=label,
        metrics=metrics or {},
        # Declared by the operator via MILESTONE_MODES (comma list); default
        # is the terse play format the RL lineage trains on.
        modes=modes if modes is not None else checkpoints.modes_from_env("MILESTONE_MODES"),
    )
    print(f"Milestone '{label}' registered as {checkpoint_id} (default unchanged).")
    return checkpoint_id


if __name__ == "__main__":
    label = os.environ.get("MILESTONE_LABEL")
    if not label:
        raise SystemExit("Set MILESTONE_LABEL env var, e.g. MILESTONE_LABEL='v2 RL (78 steps)'")
    raw = os.environ.get("MILESTONE_METRICS", "{}")
    try:
        metrics = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Bad MILESTONE_METRICS JSON: {e}")
    register(label, metrics)
