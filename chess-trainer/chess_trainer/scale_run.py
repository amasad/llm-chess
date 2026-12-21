"""
scale_run.py -- end-to-end orchestration for Task #52 (scale corpus + raise rank)
==================================================================================

Runs as a single long-lived console workflow so the whole pipeline survives the
shell timeout.  Phases:

  1. Build corpus  -- PUBLIC_MAX_POSITIONS Lichess-eval general rows +
                      ENDGAME_POSITIONS Syzygy endgame rows (cache-served when
                      already built; tops the cache up when asked for more)
  2. SFT training  -- LoRA rank / batch size / epochs from env
  3. Benchmark     -- greedy + sampled (best-of-8 @ T=0.5) vs Stockfish skill-0
  4. Register      -- one clean milestone entry; never touches the pinned default

Env vars (set in the workflow command; all have sensible defaults):

  CKPT_PREFIX              isolated pointer namespace (default "scale_")
  LORA_RANK                adapter rank (default 128)
  PUBLIC_MAX_POSITIONS     general-corpus rows (default 1_000_000)
  ENDGAME_POSITIONS        endgame rows (default 20_000; held flat)
  COT_FRACTION             ~fraction of rows swapped for grounded CoT rows at a
                           FIXED budget (default 0.08 -- the task-#242 proven
                           standard; COT_FRACTION=0 is the explicit opt-out)
  COT_KEY                  registry CoT slice (default cot_blend.DEFAULT_COT_KEY)
  CORPUS_OUT               output JSONL (default artifacts/scale_sft_dataset.jsonl)
  SFT_DATASET_PATH         same as CORPUS_OUT (read by sft_train)
  SFT_BATCH_SIZE           (default 128)
  SFT_EPOCHS               (default 1)
  BENCH_GAMES              games per policy for benchmark (default 20)
  SFT_STATUS_PATH          durable-resume status file -- MUST be unique per run
  SCALE_RESULTS_PATH       results JSON -- MUST be unique per run

Several runs (ablation arms, bigger-corpus bets) can share this module
concurrently as long as CKPT_PREFIX, CORPUS_OUT, SFT_STATUS_PATH and
SCALE_RESULTS_PATH are all distinct; the registry label is derived from the
actual corpus composition + rank, so each arm self-describes.

IMPORTANT: CKPT_PREFIX must be in the *process environment* before this module
is imported, because chess_trainer.checkpoints reads it at module load time.
"""

from __future__ import annotations

import json
import os
import time

# ── sanity-check the required env vars ──────────────────────────────────────
_DEFAULTS = {
    "CKPT_PREFIX":           "scale_",
    "LORA_RANK":             "128",
    "PUBLIC_MAX_POSITIONS":  "1000000",
    "ENDGAME_POSITIONS":     "20000",
    "CORPUS_OUT":            "chess-trainer/artifacts/scale_sft_dataset.jsonl",
    "SFT_BATCH_SIZE":        "128",
    "SFT_EPOCHS":            "1",
    "BENCH_GAMES":           "20",
    # Durable checkpointing: save resumable training state every N steps and track
    # it in a status file so a reaped workflow resumes instead of restarting from
    # step 0. This run is ~8k steps / several hours -- exactly the case this guards.
    "SFT_CHECKPOINT_EVERY":  "250",
    "SFT_STATUS_PATH":       "chess-trainer/artifacts/scale_sft_status.json",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

CORPUS_OUT   = os.environ["CORPUS_OUT"]
BENCH_GAMES  = int(os.environ["BENCH_GAMES"])
STATUS_PATH  = os.environ["SFT_STATUS_PATH"]
RESULTS_PATH = os.environ.get(
    "SCALE_RESULTS_PATH", "chess-trainer/artifacts/scale_run_results.json"
)


def _read_status() -> dict | None:
    """Read the SFT durable-status file (written by sft_train), if present."""
    if not os.path.exists(STATUS_PATH):
        return None
    try:
        with open(STATUS_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

os.environ["SFT_DATASET_PATH"] = CORPUS_OUT   # sft_train reads this key

# ── late imports (after env is configured) ────────────────────────────────────
from chess_trainer import checkpoints
from chess_trainer import build_public_corpus
from chess_trainer import cot_blend
from chess_trainer import sft_train
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config
from chess_trainer.tinker_io import make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report


def main() -> None:
    cfg = Config()  # reads LORA_RANK, SFT_BATCH_SIZE, SFT_EPOCHS from env

    n_gen = int(os.environ["PUBLIC_MAX_POSITIONS"])
    n_end = int(os.environ["ENDGAME_POSITIONS"])
    print("=" * 65)
    print(f"SCALE RUN  --  corpus={n_gen:,}_general+{n_end:,}_endgame"
          f"  lora_rank={cfg.lora_rank}")
    print("=" * 65)
    print(f"  lora_rank={cfg.lora_rank}  batch={cfg.sft_batch_size}"
          f"  epochs={cfg.sft_epochs}  lr={cfg.sft_learning_rate}")
    print(f"  corpus_out: {CORPUS_OUT}")
    print(f"  ckpt_prefix: {os.environ.get('CKPT_PREFIX','')!r}")
    print()

    # ── Phase 1: build corpus ──────────────────────────────────────────────
    print("[1/4] Building corpus  (Syzygy download included if not cached) ...")
    t0 = time.time()
    corpus_report = build_public_corpus.build()
    # Standard: blend ~8% grounded CoT rows at the same row budget (proven to
    # strengthen the TERSE engine -- docs/research/COT_AB_VERDICT.md). Pure
    # terse now requires an EXPLICIT COT_FRACTION=0 opt-out.
    corpus_report["cot"] = cot_blend.blend_cot_slice(CORPUS_OUT)
    # Declare the corpus's formats to the trainer: sft_train registers the
    # checkpoint with these modes, so a blend run lands in the explain picker
    # automatically (an explicit COT_FRACTION=0 opt-out registers pure terse).
    os.environ["SFT_MODES"] = ",".join(corpus_report["cot"]["modes"])
    corpus_secs = time.time() - t0
    print(f"  corpus ready in {corpus_secs/60:.1f} min"
          f"  ({corpus_report['total_rows']:,} rows,"
          f"  {corpus_report['endgame_fraction']*100:.1f}% endgame)")

    # ── Phase 2: SFT training ─────────────────────────────────────────────
    # Resume-aware: if a previous invocation already finished training (status
    # file marked done), skip straight to benchmarking with the checkpoint it
    # registered. Otherwise train -- sft_train itself resumes mid-run from the
    # last saved step if the process was reaped partway through.
    status = _read_status()
    if status and status.get("done") and status.get("checkpoint_id"):
        ckpt_id = status["checkpoint_id"]
        sampler_path = status["sampler_path"]
        # Sanity: the claimed checkpoint must actually exist in the registry.
        # A stale or foreign status file (SFT_STATUS_PATH reused across runs)
        # would otherwise skip training AND relabel someone else's checkpoint
        # in phase 4.
        if not checkpoints.get_checkpoint(ckpt_id):
            raise SystemExit(
                f"Status file says training finished with checkpoint {ckpt_id!r}, "
                "but no such registry entry exists. Refusing to continue -- is "
                "SFT_STATUS_PATH unique to this run?"
            )
        print(f"\n[2/4] SFT already complete; skipping to benchmark.")
        print(f"  registered: {ckpt_id}  sampler: {sampler_path}")
        # Honest timing: sft_train persists a cumulative wall-clock total in the
        # status file, surviving crash-resumes -- use it instead of guessing 0.
        train_secs = float(status.get("train_seconds_total") or 0.0)
    else:
        print("\n[2/4] SFT training ...")
        t1 = time.time()
        _sft_path = sft_train.main(cfg)
        train_secs = time.time() - t1
        print(f"  training complete in {train_secs/3600:.2f} h (this process)")

        # Bind to the exact checkpoint THIS run registered: sft_train records
        # checkpoint_id + sampler_path in the status file when it finishes.
        # (Reading the registry tail instead would race with concurrent lanes
        # appending their own entries between our return and our read.)
        done_status = _read_status()
        if not (done_status and done_status.get("done")
                and done_status.get("checkpoint_id")
                and done_status.get("sampler_path")):
            raise SystemExit(
                "sft_train returned but the status file has no checkpoint_id/"
                "sampler_path; refusing to guess which registry entry is ours."
            )
        ckpt_id = done_status["checkpoint_id"]
        sampler_path = done_status["sampler_path"]
        # Prefer the cumulative total persisted across crash-resumes; the local
        # timer only covers THIS process and under-reports a resumed run.
        cumulative = float(done_status.get("train_seconds_total") or 0.0)
        if cumulative:
            train_secs = cumulative
        print(f"  registered: {ckpt_id}  sampler: {sampler_path}")
        print(f"  cumulative training time: {train_secs/3600:.2f} h")

    # ── Phase 3: benchmark ────────────────────────────────────────────────
    print("\n[3/4] Benchmarking (greedy + sampled) ...")
    sc = make_service_client()
    sampling_client = sc.create_sampling_client(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()

    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cfg, BENCH_GAMES, skill_level=0
        )

    print_report(greedy, 0, policy_label="greedy")
    n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
    print_report(sampled, 0, policy_label=f"sampled: best-of-{n} legal @ T={t}")

    g = greedy.as_metrics()
    s = sampled.as_metrics()

    # ── Phase 4: annotate registry entry with full metrics ────────────────
    print("\n[4/4] Annotating milestone ...")
    def _rows(n: int) -> str:
        return f"{n / 1e6:.1f}M" if n >= 1_000_000 else f"{n // 1000}k"

    cot_rows = (corpus_report.get("cot") or {}).get("cot_rows", 0)
    label = (
        f"SFT ({_rows(corpus_report['general_rows'])} Lichess-eval + "
        f"{_rows(corpus_report['endgame_rows'])} Syzygy"
        + (f" + {_rows(cot_rows)} CoT" if cot_rows else "")
        + f", rank-{cfg.lora_rank}) "
        f"greedy={g.get('completion_rate',0)*100:.0f}% "
        f"sampled={s.get('completion_rate',0)*100:.0f}%"
    )
    metrics = {
        "corpus": {
            "general_rows":      corpus_report["general_rows"],
            "endgame_rows":      corpus_report["endgame_rows"],
            "total_rows":        corpus_report["total_rows"],
            "endgame_fraction":  corpus_report["endgame_fraction"],
            "cot":               corpus_report.get("cot"),
        },
        "lora_rank":        cfg.lora_rank,
        "epochs":           cfg.sft_epochs,
        "batch":            cfg.sft_batch_size,
        "learning_rate":    cfg.sft_learning_rate,
        "train_time_hours": round(train_secs / 3600, 2) if train_secs else None,
        "vs_stockfish_skill": 0,
        "games": BENCH_GAMES,
        "greedy":  g,
        "sampled": s,
        "baseline_pub_sft": {
            "corpus":             "60k Lichess-eval general + 20k Syzygy endgame",
            "lora_rank":          64,
            "greedy_completion":  0.0,
            "greedy_forfeit_ply": 13.5,
            "sampled_completion": 0.2,
            "sampled_forfeit_ply": 30.5,
        },
    }
    checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics=metrics)
    print(f"  milestone: {ckpt_id}")
    print(f"  label:     {label}")

    # ── Persist results JSON (read by the agent to mark task complete) ─────
    results = {
        "checkpoint_id":  ckpt_id,
        "sampler_path":   sampler_path,
        "corpus_report":  corpus_report,
        "train_time_h":   round(train_secs / 3600, 2) if train_secs else None,
        "bench_games":    BENCH_GAMES,
        "greedy":         g,
        "sampled":        s,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSCALE_RUN_COMPLETE  results → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
