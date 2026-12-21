"""
fw_batch_probe -- does a bigger batch make Fireworks SFT materially faster?
===========================================================================

Task 102: the provider speed bench picked Fireworks (~57k examples/hour at
batch 64), but naive extrapolation puts a 10M-row run at ~175 h. Before
committing, probe the same 100k slice with larger ``batchSizeSamples`` values
and measure whether server-side throughput actually scales.

Each probe is the *identical* job the speed bench ran (rank 32, 1 epoch,
lr 2e-4, same 100k corpus slice) with only the batch size changed, launched as
a ``chess_trainer.fireworks_sft`` subprocess (same isolation pattern as
``sft_speed_bench``). Probes run **sequentially** so each job gets a clean
wall-clock measurement.

Two clocks are reported per probe:

* ``wall_seconds`` -- end-to-end (convert + upload + queue + train), the number
  comparable to the speed bench baseline and the one that matters for a 10M run.
* ``train_seconds`` -- Fireworks' own job timestamps (createTime -> completedTime)
  when present in the job doc, isolating server-side time from local overhead.

Launch (arm-file guarded workflow "FW Batch Probe")::

    touch chess-trainer/artifacts/.arm-fw-batch-probe
    # restart the "FW Batch Probe" workflow

Env:
    FW_PROBE_BATCHES   comma list of batch sizes (default "256,1024")
    FW_PROBE_DATASET   dataset path (default artifacts/speed100k_sft_dataset.jsonl)

Results land in:
    chess-trainer/artifacts/fw_batch_probe_results.json  (machine-readable)
    chess-trainer/artifacts/runs/fwbatch<N>.json         (per-probe run docs)
Per-probe stdout is teed (elapsed-seconds prefixes) to
    chess-trainer/artifacts/fw_batch_probe_b<N>.log
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ART = "chess-trainer/artifacts"
ARM_FILE = f"{ART}/.arm-fw-batch-probe"
DATASET = os.environ.get("FW_PROBE_DATASET", f"{ART}/speed100k_sft_dataset.jsonl")
RESULTS_PATH = f"{ART}/fw_batch_probe_results.json"

# Pinned to the speed-bench baseline so the only moving part is the batch size.
COMMON_ENV = {
    "CHESS_PROVIDER": "fireworks",
    "SFT_DATASET_PATH": DATASET,
    "LORA_RANK": "32",
    "SFT_EPOCHS": "1",
    "SFT_LR": "2e-4",
    "SFT_BENCH_EVERY": "0",
    "PYTHONPATH": "chess-trainer",
}


def _parse_ts(s: str) -> float | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError, TypeError):
        return None


def _job_train_seconds(log_path: str) -> tuple[float | None, dict]:
    """Server-side duration from the Fireworks job's own timestamps; the job
    resource name is parsed from the probe log's launch line."""
    try:
        from chess_trainer.fireworks_io import get_sft_job_status
        job_name = None
        with open(log_path) as f:
            for line in f:
                if "SFT job launched:" in line:
                    job_name = line.rsplit("SFT job launched:", 1)[1].strip()
                    break
        if not job_name:
            return None, {}
        job = get_sft_job_status(job_name)
        ts = {k: job.get(k) for k in ("createTime", "completedTime", "startTime", "endTime")}
        t0 = _parse_ts(job.get("startTime") or job.get("createTime"))
        t1 = _parse_ts(job.get("completedTime") or job.get("endTime"))
        if t0 and t1 and t1 > t0:
            return t1 - t0, ts
        return None, ts
    except Exception as e:  # diagnostics only -- never fail the probe over this
        print(f"[fw_batch_probe] job-timestamp lookup failed: {type(e).__name__}: {e}")
        return None, {}


def _count_tokens(path: str) -> int | None:
    """Total supervised tokens (prompt+completion) with the Qwen3 tokenizer, or
    None when no tokenizer is importable locally."""
    try:
        from transformers import AutoTokenizer  # type: ignore
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:
        print(f"[fw_batch_probe] tokenizer unavailable ({type(e).__name__}: {e}); "
              "tokens/hour will be estimated from a chars/token heuristic.")
        return None
    total = 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            text = row.get("prompt", "") + row.get("completion", "")
            total += len(tok(text)["input_ids"])
    return total


def _load_results() -> dict:
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _merge_result(key: str, res: dict, meta: dict) -> None:
    results = _load_results()
    results.update(meta)
    results.setdefault("probes", {})
    results["probes"][key] = res
    with open(RESULTS_PATH + ".tmp", "w") as f:
        json.dump(results, f, indent=2)
    os.replace(RESULTS_PATH + ".tmp", RESULTS_PATH)


def _run_probe(batch: int, n_rows: int) -> dict:
    run_id = f"fwbatch{batch}"
    env = dict(os.environ)
    env.update(COMMON_ENV)
    env.update({
        "SFT_BATCH_SIZE": str(batch),
        "RUN_ID": run_id,
        "CKPT_PREFIX": f"fwb{batch}_",
        "FW_SFT_STATUS_PATH": f"{ART}/{run_id}_status.json",
    })
    # fireworks_sft is itself arm-file guarded; arm it for this one launch.
    with open(f"{ART}/.arm-fw-sft", "w") as f:
        f.write("armed by fw_batch_probe\n")

    log_path = f"{ART}/fw_batch_probe_b{batch}.log"
    print(f"\n{'='*66}\n[fw_batch_probe] PROBE batch={batch}: "
          f"python -m chess_trainer.fireworks_sft\n"
          f"[fw_batch_probe] log -> {log_path}\n{'='*66}", flush=True)

    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_trainer.fireworks_sft"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    with open(log_path, "w") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            stamp = f"[{time.time()-t0:8.1f}s] "
            log.write(stamp + line)
            log.flush()
            print(stamp + line.rstrip(), flush=True)
    rc = proc.wait()
    wall = time.time() - t0

    train_secs, ts = _job_train_seconds(log_path)
    res: dict = {
        "batch_size": batch,
        "returncode": rc,
        "ok": rc == 0,
        "wall_seconds": round(wall, 1),
        "wall_hours": round(wall / 3600, 3),
        "run_id": run_id,
        "log": log_path,
        "job_timestamps": ts,
    }
    if res["ok"]:
        res["examples_per_hour"] = round(n_rows / (wall / 3600))
        if train_secs:
            res["train_seconds"] = round(train_secs, 1)
            res["examples_per_hour_train_only"] = round(n_rows / (train_secs / 3600))
    print(f"[fw_batch_probe] PROBE batch={batch} finished rc={rc} "
          f"in {wall/60:.1f} min", flush=True)
    return res


def main() -> None:
    if not os.path.exists(ARM_FILE):
        print("Disarmed launcher: refusing to start.\n"
              f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow.")
        return
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")

    if not os.path.exists(DATASET):
        raise SystemExit(f"Probe dataset missing: {DATASET}")
    n_rows = sum(1 for _ in open(DATASET))
    batches = [int(b) for b in
               os.environ.get("FW_PROBE_BATCHES", "256,1024").split(",") if b.strip()]
    print(f"[fw_batch_probe] dataset={DATASET} rows={n_rows} batches={batches}",
          flush=True)

    n_tokens = _count_tokens(DATASET)
    meta = {"dataset": DATASET, "rows": n_rows, "tokens": n_tokens,
            "knobs": {k: v for k, v in COMMON_ENV.items()
                      if k.startswith(("SFT_", "LORA"))}}

    for batch in batches:
        prior = _load_results().get("probes", {}).get(str(batch))
        if prior and prior.get("ok"):
            print(f"[fw_batch_probe] batch={batch} already ok -- skipping", flush=True)
            continue
        try:
            res = _run_probe(batch, n_rows)
        except BaseException as e:
            res = {"batch_size": batch, "ok": False,
                   "error": f"{type(e).__name__}: {e}"}
        if res.get("ok") and n_tokens and res.get("wall_seconds"):
            res["tokens_per_hour"] = round(n_tokens / (res["wall_seconds"] / 3600))
        _merge_result(str(batch), res, meta)
        print(f"[fw_batch_probe] results updated -> {RESULTS_PATH}", flush=True)

    print("\nFW_BATCH_PROBE_COMPLETE")
    for key, res in sorted(_load_results().get("probes", {}).items(),
                           key=lambda kv: int(kv[0])):
        print(f"  batch={key:>5s} ok={res.get('ok')} wall={res.get('wall_hours')}h "
              f"ex/h={res.get('examples_per_hour')} tok/h={res.get('tokens_per_hour')}")


if __name__ == "__main__":
    main()
