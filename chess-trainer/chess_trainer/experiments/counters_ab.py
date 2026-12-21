"""
counters_ab -- does normalising move counters in training FENs cost strength?
=============================================================================

Task #155. Every lane trained on the public Lichess-eval corpus (including the
shipped terse 10M engine) saw FENs whose halfmove/fullmove counters are
normalised ("0 1" on every row), while play-time FENs count up to 90+ -- a
token pattern never seen in training (docs/research/PICK_OFFLIST_NOTE.md).
This experiment measures whether that distribution gap matters:

* **Arm "norm"** -- N public-corpus rows exactly as always rendered
  (counters normalised).
* **Arm "real"** -- the *same rows in the same order*, re-rendered with
  plausible counters (``public_data_pipeline.resample_counters``; deterministic
  per FEN). The two datasets differ ONLY in the counter tokens.

Each arm trains a fresh LoRA from base with identical hyperparameters, then
plays the standard 20+20 decision bench (greedy + shipped sampled policy).
Results land in ``artifacts/counters_ab_results.json`` and each arm's standard
run doc / bench history (``python -m chess_trainer.status``).

Launch (disarmed-launcher pattern -- the workflow refuses to start a run on a
platform reboot)::

    touch chess-trainer/artifacts/.arm-counters-ab
    # then restart the "Counters A/B" workflow

Env:
  COUNTERS_AB_ROWS    120000   rows per arm (same rows in both arms)
  BENCH_GAMES         20       games per policy in the final bench
  BENCH_SKILL         0        Stockfish skill of the bench opponent
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

ART = "chess-trainer/artifacts"
ARM_FILE = f"{ART}/.arm-counters-ab"
RESULTS_PATH = f"{ART}/counters_ab_results.json"

ARMS = ("norm", "real")


def _dataset_path(arm: str) -> str:
    return f"{ART}/counters_ab_{arm}_dataset.jsonl"


def _status_path(arm: str) -> str:
    return f"{ART}/counters_ab_{arm}_status.json"


def _run_id(arm: str) -> str:
    return f"counters_ab_{arm}"


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _count_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


# --------------------------------------------------------------------------- #
# Phase 1: the controlled dataset pair
# --------------------------------------------------------------------------- #
def _build_pair(rows: int) -> None:
    """Build the norm arm from the (cached) public corpus, then DERIVE the real
    arm row-by-row from it, so both arms hold the identical positions, labels
    and row order -- the counter tokens are the only difference."""
    from chess_trainer import public_data_pipeline as pdp

    norm_path, real_path = _dataset_path("norm"), _dataset_path("real")
    if _count_rows(norm_path) == rows and _count_rows(real_path) == rows:
        print(f"[1/3] Dataset pair already built ({rows:,} rows each); skipping.")
        return

    print(f"[1/3] Building norm arm ({rows:,} rows from the public corpus cache) ...")
    examples = list(pdp.generate_examples(max_positions=rows, realistic_counters=False))
    if len(examples) < rows:
        raise SystemExit(
            f"public corpus yielded only {len(examples):,}/{rows:,} rows; "
            "refusing to run the A/B on a short arm."
        )
    random.Random(155).shuffle(examples)  # seeded: rebuild reproduces the order
    with open(norm_path, "w") as f:
        for ex in examples:
            f.write(ex.to_json() + "\n")

    print(f"[1/3] Deriving real arm (same rows, resampled counters) ...")
    with open(real_path, "w") as f:
        for ex in examples:
            f.write(pdp.realistic_counter_example(ex).to_json() + "\n")
    print(f"[1/3] Pair built: {norm_path} / {real_path}")


# --------------------------------------------------------------------------- #
# Phase 2: train both arms (sequentially -- one training run at a time)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str) -> dict:
    status = _read_json(_status_path(arm))
    if status and status.get("done") and status.get("sampler_path"):
        print(f"[2/3] Arm {arm!r} already trained "
              f"(ckpt {status.get('checkpoint_id')}); skipping.")
        return status

    print(f"[2/3] Training arm {arm!r} ...")
    env = dict(os.environ)
    env.update({
        "SFT_DATASET_PATH": _dataset_path(arm),
        "SFT_STATUS_PATH": _status_path(arm),
        "SFT_CHECKPOINT_EVERY": env.get("SFT_CHECKPOINT_EVERY", "500"),
        "RUN_ID": _run_id(arm),
        # Isolated pointer namespace: the A/B must never touch the shipped
        # engine's pointers. CKPT_PREFIX is read at import, hence subprocess.
        "CKPT_PREFIX": f"ctrab_{arm}_",
        # No in-run bench cadence: the end-of-run 20+20 is the decision bench.
        "SFT_BENCH_EVERY": env.get("SFT_BENCH_EVERY", "0"),
    })
    env.pop("DATASET_PATH", None)
    env.pop("SFT_RESUME", None)
    env.pop("SFT_INIT_FROM", None)  # both arms start from base
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm!r} trainer exited with {proc.returncode}")
    status = _read_json(_status_path(arm))
    if not (status and status.get("done") and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm!r} trainer returned 0 but {_status_path(arm)} is not "
            "marked done with a sampler path; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 3: the standard 20+20 decision bench per arm
# --------------------------------------------------------------------------- #
def _bench_arm(arm: str, sampler_path: str, results: dict) -> None:
    if results.get("arms", {}).get(arm, {}).get("bench"):
        print(f"[3/3] Arm {arm!r} already benched; skipping.")
        return

    from chess_trainer.config import CONFIG
    from chess_trainer import run_status, stockfish_engine as sf
    from chess_trainer.completion_benchmark import run_both_policies, print_report
    from chess_trainer.tinker_io import make_service_client

    games = int(os.environ.get("BENCH_GAMES", "20"))
    skill = int(os.environ.get("BENCH_SKILL", "0"))
    print(f"[3/3] Benching arm {arm!r} ({games}+{games} games, skill {skill}) ...")
    sc = make_service_client()
    sampling_client = sc.create_sampling_client(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, CONFIG, games, skill
        )
    print_report(greedy, skill, policy_label=f"{arm}: greedy")
    print_report(sampled, skill, policy_label=f"{arm}: sampled")
    bench = {"greedy": greedy.as_metrics(), "sampled": sampled.as_metrics(),
             "games": games, "skill": skill}
    # Also into the arm's standard bench history (annotates suspect legality).
    status = _read_json(_status_path(arm)) or {}
    run_status.append_bench(_run_id(arm), {
        "step": status.get("step"), "source": "counters_ab_final", **bench,
    })
    results.setdefault("arms", {}).setdefault(arm, {})
    results["arms"][arm].update({
        "sampler_path": sampler_path,
        "checkpoint_id": status.get("checkpoint_id"),
        "bench": bench,
    })
    _write_json(RESULTS_PATH, results)


def main() -> None:
    rows = int(os.environ.get("COUNTERS_AB_ROWS", "120000"))
    print("=" * 65)
    print(f"COUNTERS A/B  rows/arm={rows:,}  arms={ARMS}")
    print("=" * 65)

    _build_pair(rows)

    results = _read_json(RESULTS_PATH) or {"rows_per_arm": rows}
    for arm in ARMS:
        status = _train_arm(arm)
        _bench_arm(arm, status["sampler_path"], results)

    print("\nCOUNTERS_AB_COMPLETE " + json.dumps(results.get("arms", {}), indent=2))
    print(f"Results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
