"""
bench_ckpt -- benchmark ONE specific checkpoint by registry id or sampler path
==============================================================================

:mod:`completion_benchmark` always benchmarks whatever
:func:`evaluate.load_sampling_client` decides is "best" (RL > SFT > default). For
an A/B comparison -- baseline SFT vs a newly trained arm -- we need to point the
benchmark at an *exact* checkpoint instead. This driver does that: give it a
registry id (or a raw ``tinker://`` sampler path) and it plays the standard
completion benchmark under both the greedy and the shipped sampled policy, then
prints machine-readable headline metrics.

Usage (from workspace root, PYTHONPATH=chess-trainer)::

    BENCH_CKPT_ID=prod_div_sft-218932be BENCH_GAMES=20 \\
      python -u -m chess_trainer.bench_ckpt

Env:
  BENCH_CKPT_ID     registry id to benchmark (looked up for its sampler_path)
  BENCH_SAMPLER_PATH raw tinker:// sampler path (overrides BENCH_CKPT_ID)
  BENCH_GAMES       games per policy (default 20)
  BENCH_SKILL       Stockfish skill level for the opponent (default 0)
"""

from __future__ import annotations

import json
import os

from chess_trainer.config import CONFIG
from chess_trainer import checkpoints, stockfish_engine as sf
from chess_trainer.tinker_io import make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report


def _resolve_sampler_path() -> tuple[str, str]:
    raw = os.environ.get("BENCH_SAMPLER_PATH")
    if raw:
        return raw, "(explicit path)"
    ckpt_id = os.environ.get("BENCH_CKPT_ID")
    if not ckpt_id:
        raise SystemExit("Set BENCH_CKPT_ID=<registry id> or BENCH_SAMPLER_PATH=<tinker path>")
    entry = checkpoints.get_checkpoint(ckpt_id)
    if not entry:
        raise SystemExit(f"No registry entry with id {ckpt_id!r}")
    path = entry.get("sampler_path")
    if not path:
        raise SystemExit(f"Entry {ckpt_id!r} has no sampler_path")
    return path, f"{ckpt_id} ({entry.get('label')})"


def main() -> None:
    games = int(os.environ.get("BENCH_GAMES", "20"))
    skill = int(os.environ.get("BENCH_SKILL", "0"))
    path, label = _resolve_sampler_path()
    print(f"Benchmarking checkpoint: {label}\n  sampler: {path}")
    print(f"  policy flags: native_thinking={CONFIG.native_thinking} rl_cot={CONFIG.rl_cot}")

    sc = make_service_client()
    sampling_client = sc.create_sampling_client(model_path=path)
    tokenizer = sampling_client.get_tokenizer()

    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, CONFIG, games, skill
        )
    print_report(greedy, skill, policy_label="greedy")
    n, t = CONFIG.eval_sampled_samples, CONFIG.eval_sampled_temperature
    print_report(sampled, skill, policy_label=f"sampled: best-of-{n} legal @ T={t}")

    print("\nBENCH_RESULT " + json.dumps({
        "checkpoint": label,
        "games": games,
        "skill": skill,
        "greedy": greedy.as_metrics(),
        "sampled": sampled.as_metrics(),
    }))


if __name__ == "__main__":
    main()
