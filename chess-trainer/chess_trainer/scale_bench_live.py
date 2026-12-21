"""
scale_bench_live.py -- benchmark the *in-progress* scale SFT run
================================================================

Babysitting helper for Task #52. The training loop saves a durable *state*
checkpoint every ``SFT_CHECKPOINT_EVERY`` steps and records its path in the
status file (``SFT_STATUS_PATH``). A state checkpoint can't be sampled from
directly, so this script:

  1. reads the latest durable state path + step from the status file,
  2. exports a one-off *sampler* checkpoint from it (unique name -- these are
     throwaway, never registered, never promoted),
  3. plays a short greedy + sampled completion benchmark against Stockfish
     skill 0 and prints the numbers next to the current training step.

It never touches the registry, the pinned default, or the run's own pointers --
it only reads the state path the trainer already saved. Safe to run alongside
the live training workflow.

Run::

    LIVE_BENCH_GAMES=6 PYTHONPATH=chess-trainer python -m chess_trainer.scale_bench_live
"""

from __future__ import annotations

import json
import os
import uuid

from chess_trainer import checkpoints
from chess_trainer.config import Config
from chess_trainer import stockfish_engine as sf
from chess_trainer.tinker_io import await_future, make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report

STATUS_PATH = os.environ.get(
    "SFT_STATUS_PATH", "chess-trainer/artifacts/scale_sft_status.json"
)


def _read_status() -> dict | None:
    if not os.path.exists(STATUS_PATH):
        return None
    try:
        with open(STATUS_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def main() -> None:
    cfg = Config()
    status = _read_status()
    if not status or not status.get("state_path"):
        raise SystemExit(
            f"No durable checkpoint yet in {STATUS_PATH}; "
            f"wait for the first save (step {cfg.sft_checkpoint_every})."
        )

    step = status.get("step", "?")
    done = status.get("done", False)
    state_path = status["state_path"]
    games = int(os.environ.get("LIVE_BENCH_GAMES", "6"))

    print("=" * 60)
    print(f"LIVE BENCH  --  step={step}  done={done}")
    print(f"  state: {state_path}")
    print(f"  games: {games}  (throwaway sampler; registry untouched)")
    print("=" * 60)

    sc = make_service_client()
    # Load the saved training state and export a throwaway sampler from it.
    tc = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "live-bench status state_path"))
    sampler = await_future(
        tc.save_weights_for_sampler(f"scale-live-{uuid.uuid4().hex[:8]}"),
        "save_weights_for_sampler(live bench)",
    )
    sampling_client = sc.create_sampling_client(model_path=sampler.path)
    tokenizer = sampling_client.get_tokenizer()

    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cfg, games, skill_level=0
        )

    print_report(greedy, 0, policy_label="greedy")
    n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
    print_report(sampled, 0, policy_label=f"sampled: best-of-{n} legal @ T={t}")

    g, s = greedy.as_metrics(), sampled.as_metrics()
    print("\nLIVE_BENCH_SUMMARY " + json.dumps({
        "step": step,
        "done": done,
        "greedy_completion": g.get("completion_rate"),
        "greedy_forfeit_ply": g.get("median_forfeit_ply"),
        "sampled_completion": s.get("completion_rate"),
        "sampled_forfeit_ply": s.get("median_forfeit_ply"),
    }))


if __name__ == "__main__":
    main()
