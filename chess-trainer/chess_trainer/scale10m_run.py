"""
scale10m_run.py -- end-to-end orchestration for the 10M-row SFT scale point
===========================================================================

The next point on the data-scale curve (80k -> 1M -> 2M -> **10M**). Same
recipe as :mod:`scale_run` (full epoch, rank 128, batch 128), but 10M rows do
not fit the single-process path: loading + pre-tokenizing 10M rows OOMs this
box (the 2M run was already near the memory ceiling). So this campaign:

  1. Builds the corpus (10M general Lichess-eval rows + 200k Syzygy endgame,
     cache-topped-up, hard-fail rules from build_public_corpus unchanged).
  2. Globally shuffles and splits it into ~2M-row **shards** (a proven size).
  3. Trains the shards sequentially as sft_train subprocesses chained with
     SFT_RESUME=1 -- each shard resumes the full training state (adapter +
     optimizer) the previous shard saved, so the result is one continuous
     epoch over the whole corpus.
  4. All shards report into ONE campaign run doc (RUN_ID/RUN_STEP_OFFSET/
     RUN_FINISH=0 contract), so `python -m chess_trainer.status` and the
     Bench Watcher see a single (step -> strength) trajectory across the run.
  5. Final 20+20-game benchmark: greedy + the shipped best-of-N legal
     majority-vote policy (`sampled` IS the app's policy), then annotates the
     milestone registry entry and prunes the intermediate per-shard
     auto-entries. The pinned `default` is never touched.

Every phase is resume-aware: corpus report, shard manifest and per-shard
status files let a reaped/rebooted process pick up exactly where it stopped.

Launch (arm-file guarded workflow "Scale 10M SFT Run")::

    touch chess-trainer/artifacts/.arm-scale10m
    # then restart the workflow

Resume-after-reboot: once a campaign is in flight (campaign file says
in_progress), a restart resumes WITHOUT the arm file -- resuming an
interrupted run is exactly what a reboot should do; only *starting a fresh
campaign* requires arming.

Env (all defaulted; override in the workflow command):
  CKPT_PREFIX            scale10m_        pointer namespace (set before import!)
  LORA_RANK              128
  PUBLIC_MAX_POSITIONS   10000000
  ENDGAME_POSITIONS      200000
  CORPUS_OUT             artifacts/scale10m_sft_dataset.jsonl
  SHARD_ROWS             2100000          max rows per training shard
  SFT_BATCH_SIZE         128
  SFT_EPOCHS             1                (per shard; shards chain into 1 epoch)
  SFT_BENCH_EVERY        3000             bench-watcher cadence (campaign steps)
  SFT_CHECKPOINT_EVERY   250              durable-resume cadence (per shard)
  SFT_CHECKPOINT_MAX_SECONDS 1800         wall-clock checkpoint ceiling
  BENCH_GAMES            20               final benchmark games per policy
  RUN_ID                 scale10m_sft     the shared campaign run doc
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "CKPT_PREFIX":          "scale10m_",
    "LORA_RANK":            "128",
    "PUBLIC_MAX_POSITIONS": "10000000",
    "ENDGAME_POSITIONS":    "200000",
    "CORPUS_OUT":           "chess-trainer/artifacts/scale10m_sft_dataset.jsonl",
    "SHARD_ROWS":           "2100000",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "3000",
    "SFT_CHECKPOINT_EVERY": "250",
    # Wall-clock ceiling between durable checkpoints (task #504): 250 steps
    # is 13 minutes on a fast pool and 3+ hours on a congested one, and a
    # box that reboots more often than the step interval makes the run
    # immortal-but-frozen. Pinned here so the campaign env states it even if
    # the config default drifts.
    "SFT_CHECKPOINT_MAX_SECONDS": "1800",
    "BENCH_GAMES":          "20",
    "RUN_ID":               "scale10m_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

# Pin the pre-#183 counter behavior: the 10M corpus/shards were built with
# normalised "0 1" counters, and every phase here skip-checks against row
# counts of files that a resume may rebuild. Realistic counters are now the
# pipeline default, so we opt out explicitly to keep any rebuild byte-identical
# with the original run. Override deliberately with PUBLIC_REALISTIC_COUNTERS=1
# only for a fresh campaign that never resumes old artifacts.
os.environ.setdefault("PUBLIC_REALISTIC_COUNTERS", "0")

ART          = "chess-trainer/artifacts"
ARM_FILE     = f"{ART}/.arm-scale10m"
CORPUS_OUT   = os.environ["CORPUS_OUT"]
SHARD_ROWS   = int(os.environ["SHARD_ROWS"])
BENCH_GAMES  = int(os.environ["BENCH_GAMES"])
RUN_ID       = os.environ["RUN_ID"]
BATCH        = int(os.environ["SFT_BATCH_SIZE"])

CAMPAIGN_PATH = f"{ART}/scale10m_campaign.json"      # phase/resume bookkeeping
REPORT_PATH   = f"{ART}/scale10m_corpus_report.json" # phase-1 output (skip key)
MANIFEST_PATH = f"{ART}/scale10m_shards.json"        # phase-2 output (skip key)
RESULTS_PATH  = os.environ.get("SCALE_RESULTS_PATH", f"{ART}/scale10m_results.json")

# late imports after env is pinned (checkpoints reads CKPT_PREFIX at import)
from chess_trainer import checkpoints
from chess_trainer import build_public_corpus
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report


# --------------------------------------------------------------------------- #
# small JSON helpers (atomic write; tolerant read)
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


# --------------------------------------------------------------------------- #
# Arm-file gate (fresh launch) / campaign resume (reboot mid-run)
# --------------------------------------------------------------------------- #
def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        # A stale arm file must not survive into the next fresh-launch decision.
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 1: corpus
# --------------------------------------------------------------------------- #
def _build_corpus(n_gen: int, n_end: int) -> dict:
    report = _read_json(REPORT_PATH)
    if (
        report
        and report.get("general_rows") == n_gen
        and report.get("endgame_rows") == n_end
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[1/5] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report
    print("[1/5] Building corpus (cache top-up; may stream the public DB) ...")
    t0 = time.time()
    report = build_public_corpus.build()
    # The hard-fail rules live inside build(): empty endgame slice raises.
    # A short *general* corpus (public DB ran dry) must also refuse -- a "10M"
    # milestone that is silently 6M would poison the scale curve.
    if report["general_rows"] < n_gen:
        raise SystemExit(
            f"General corpus came up short: {report['general_rows']:,} < {n_gen:,} "
            "(public DB exhausted at this depth?). Refusing to train a mislabeled "
            "scale point."
        )
    report["build_minutes"] = round((time.time() - t0) / 60, 1)
    _write_json(REPORT_PATH, report)
    print(f"  corpus ready in {report['build_minutes']:.1f} min "
          f"({report['total_rows']:,} rows, {report['endgame_fraction']*100:.1f}% endgame)")
    return report


# --------------------------------------------------------------------------- #
# Phase 2: shuffle + shard
# --------------------------------------------------------------------------- #
def _shard_corpus(total_rows: int) -> dict:
    manifest = _read_json(MANIFEST_PATH)
    if manifest and manifest.get("total_rows") == total_rows and all(
        os.path.exists(s["path"]) and _count_rows(s["path"]) == s["rows"]
        for s in manifest["shards"]
    ):
        print(f"[2/5] Shards already built ({len(manifest['shards'])}); skipping.")
        return manifest

    n_shards = max(1, math.ceil(total_rows / SHARD_ROWS))
    print(f"[2/5] Shuffling + sharding {total_rows:,} rows into {n_shards} shards ...")
    # Pass 1: stream the corpus, dealing each row to a random shard (seeded, so
    # a re-run reproduces the same split). This is the cross-shard component of
    # a global shuffle -- crucial because the corpus file is ordered
    # general-then-endgame and each shard is trained to completion in turn.
    rng = random.Random(0)
    paths = [CORPUS_OUT + f".shard{i}" for i in range(n_shards)]
    files = [open(p + ".tmp", "w") for p in paths]
    try:
        with open(CORPUS_OUT) as f:
            for line in f:
                if line.strip():
                    files[rng.randrange(n_shards)].write(line)
    finally:
        for fh in files:
            fh.close()
    # Pass 2: shuffle each shard in memory (~2M lines fits comfortably); the
    # trainer's own seeded shuffle then only permutes within the shard.
    shards = []
    for i, p in enumerate(paths):
        with open(p + ".tmp") as f:
            lines = [l for l in f if l.strip()]
        rng2 = random.Random(1000 + i)
        rng2.shuffle(lines)
        with open(p, "w") as f:
            f.writelines(lines)
        os.remove(p + ".tmp")
        rows = len(lines)
        del lines
        shards.append({
            "index": i,
            "path": p,
            "rows": rows,
            "steps": (rows + BATCH - 1) // BATCH,
            "status_path": f"{ART}/scale10m_shard{i}_status.json",
        })
        print(f"  shard {i}: {rows:,} rows -> {p}")
    manifest = {
        "total_rows": total_rows,
        "shard_rows_max": SHARD_ROWS,
        "batch": BATCH,
        "total_steps": sum(s["steps"] for s in shards),
        "shards": shards,
    }
    _write_json(MANIFEST_PATH, manifest)
    return manifest


# --------------------------------------------------------------------------- #
# Phase 3: chained shard training
# --------------------------------------------------------------------------- #
def _train_shards(manifest: dict, rs: RunStatus) -> dict:
    """Run each shard's sft_train subprocess; return the final shard's status."""
    total_steps = manifest["total_steps"]
    offset = 0
    last_status: dict | None = None
    for shard in manifest["shards"]:
        i = shard["index"]
        status = _read_json(shard["status_path"])
        if status and status.get("done") and status.get("checkpoint_id"):
            print(f"[3/5] shard {i} already trained "
                  f"(ckpt {status['checkpoint_id']}); skipping.")
            offset += shard["steps"]
            last_status = status
            continue

        print(f"[3/5] Training shard {i} "
              f"({shard['rows']:,} rows, {shard['steps']:,} steps, "
              f"campaign offset {offset:,}/{total_steps:,}) ...")
        env = dict(os.environ)
        env.update({
            "SFT_DATASET_PATH": shard["path"],
            "SFT_STATUS_PATH":  shard["status_path"],
            "RUN_ID":           RUN_ID,
            "RUN_TOTAL_STEPS":  str(total_steps),
            "RUN_STEP_OFFSET":  str(offset),
            "RUN_FINISH":       "0",   # the campaign doc is finished by US
        })
        env.pop("DATASET_PATH", None)  # legacy knob must never clobber the shard
        if i > 0:
            env["SFT_RESUME"] = "1"    # chain full state from the previous shard
        else:
            env.pop("SFT_RESUME", None)
        rs.update(phase=f"train_shard_{i}", force=True)
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
        )
        if proc.returncode != 0:
            raise SystemExit(f"shard {i} trainer exited with {proc.returncode}")
        status = _read_json(shard["status_path"])
        if not (status and status.get("done") and status.get("checkpoint_id")
                and status.get("sampler_path")):
            raise SystemExit(
                f"shard {i} trainer returned 0 but its status file "
                f"({shard['status_path']}) is not marked done with a checkpoint; "
                "refusing to guess."
            )
        offset += shard["steps"]
        last_status = status
    assert last_status is not None
    return last_status


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    n_gen = int(os.environ["PUBLIC_MAX_POSITIONS"])
    n_end = int(os.environ["ENDGAME_POSITIONS"])
    print("=" * 65)
    print(f"SCALE-10M CAMPAIGN  corpus={n_gen:,}+{n_end:,}  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate}")
    print("=" * 65)

    _write_json(CAMPAIGN_PATH, {"state": "in_progress",
                                "started": _read_json(CAMPAIGN_PATH) is None and
                                           time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                                           or (_read_json(CAMPAIGN_PATH) or {}).get("started")})

    # The campaign doc: created here, shared by every shard trainer.
    rs = RunStatus(RUN_ID, kind="sft", phase="corpus",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        corpus = _build_corpus(n_gen, n_end)
        manifest = _shard_corpus(corpus["total_rows"])
        rs.update(total_steps=manifest["total_steps"], phase="train", force=True)

        final = _train_shards(manifest, rs)
        ckpt_id = final["checkpoint_id"]
        sampler_path = final["sampler_path"]
        train_secs = sum(
            float((_read_json(s["status_path"]) or {}).get("train_seconds_total") or 0.0)
            for s in manifest["shards"]
        )
        print(f"  campaign training complete: {train_secs/3600:.1f} h cumulative; "
              f"final ckpt {ckpt_id}")

        # ── Phase 4: final 20+20 benchmark (greedy + shipped vote policy) ──
        print(f"\n[4/5] Final benchmark ({BENCH_GAMES}+{BENCH_GAMES} games) ...")
        rs.update(phase="benchmark", force=True)
        sc = make_service_client()
        sampling_client = sc.create_sampling_client(model_path=sampler_path)
        tokenizer = sampling_client.get_tokenizer()
        with sf.open_engine() as engine:
            greedy, sampled = run_both_policies(
                sampling_client, tokenizer, engine, cfg, BENCH_GAMES, skill_level=0
            )
        print_report(greedy, 0, policy_label="greedy")
        n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
        print_report(sampled, 0,
                     policy_label=f"shipped: best-of-{n} legal vote @ T={t}")
        g, s = greedy.as_metrics(), sampled.as_metrics()

        # ── Phase 5: milestone annotation + prune per-shard auto-entries ──
        print("\n[5/5] Annotating milestone + pruning shard auto-entries ...")
        label = (
            f"SFT (10.0M Lichess-eval + {corpus['endgame_rows']//1000}k Syzygy, "
            f"rank-{cfg.lora_rank}) "
            f"greedy={g.get('completion_rate',0)*100:.0f}% "
            f"sampled={s.get('completion_rate',0)*100:.0f}%"
        )
        metrics = {
            "corpus": {k: corpus[k] for k in
                       ("general_rows", "endgame_rows", "total_rows",
                        "endgame_fraction")},
            "lora_rank": cfg.lora_rank,
            "epochs": 1,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "shards": len(manifest["shards"]),
            "train_time_hours": round(train_secs / 3600, 2),
            "vs_stockfish_skill": 0,
            "games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "baseline_scale2m": {
                "corpus": "2M Lichess-eval + 40k Syzygy, rank-128",
                "greedy_completion": 0.10,
                "sampled_completion": 0.70,
            },
        }
        checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics=metrics)
        # Intermediate shards each auto-registered a checkpoint; only the final
        # one is the milestone. Prune the rest (their weights remain on Tinker).
        pruned = []
        for shard in manifest["shards"]:
            st = _read_json(shard["status_path"]) or {}
            cid = st.get("checkpoint_id")
            if cid and cid != ckpt_id and checkpoints.get_checkpoint(cid):
                checkpoints.remove_checkpoint(cid)
                pruned.append(cid)
        print(f"  milestone: {ckpt_id}\n  label:     {label}\n  pruned:    {pruned}")

        results = {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler_path,
            "corpus_report": corpus,
            "shards": manifest["shards"],
            "train_time_h": round(train_secs / 3600, 2),
            "bench_games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "pruned_shard_checkpoints": pruned,
        }
        _write_json(RESULTS_PATH, results)
        _write_json(CAMPAIGN_PATH, {"state": "done", "checkpoint_id": ckpt_id})
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nSCALE10M_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        # Leave campaign state in_progress (resumable) but mark the doc failed
        # so the status CLI shows the crash; a restart resumes automatically.
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
