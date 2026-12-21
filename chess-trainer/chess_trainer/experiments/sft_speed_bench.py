"""
sft_speed_bench -- one identical SFT job on Tinker, Fireworks and River
=======================================================================

Task: before committing to a 10M-row SFT run, measure which provider trains
fastest end-to-end. Runs the SAME job (same 100k-row corpus slice, rank 32,
batch 64, 1 epoch, lr 2e-4) on each provider **sequentially** (one training
run at a time -- the project rule), timing each arm wall-clock end-to-end
(including dataset upload / job-queue time for managed providers).

Each arm runs as a *subprocess* so CKPT_PREFIX (read at checkpoints import
time) can differ per arm and a crash in one arm cannot corrupt another.

Launch (arm-file guarded workflow "SFT Speed Bench")::

    touch chess-trainer/artifacts/.arm-speed-bench
    # restart the "SFT Speed Bench" workflow

Env:
    SPEED_BENCH_ARMS      comma list of arms to run (default "tinker,fireworks,river")
    SPEED_BENCH_DATASET   dataset path (default artifacts/speed100k_sft_dataset.jsonl)

Results land in:
    chess-trainer/artifacts/speed_bench_results.json   (machine-readable)
    chess-trainer/artifacts/runs/speed_bench_<arm>.json (per-arm run docs)
Per-arm stdout is teed (with elapsed-seconds prefixes) to
    chess-trainer/artifacts/speed_bench_<arm>.log
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ART = "chess-trainer/artifacts"
DATASET = os.environ.get("SPEED_BENCH_DATASET", f"{ART}/speed100k_sft_dataset.jsonl")
RESULTS_PATH = f"{ART}/speed_bench_results.json"

# The pinned, identical knobs (the whole point of the benchmark).
COMMON_ENV = {
    "SFT_DATASET_PATH": DATASET,
    "LORA_RANK": "32",
    "SFT_BATCH_SIZE": "64",
    "SFT_EPOCHS": "1",
    "SFT_LR": "2e-4",
    # Mid-run checkpoints every 250 steps: the workspace environment reboots
    # every few hours and reaps the whole process tree, so an arm that cannot
    # resume never finishes (two tinker attempts died at ~40%). Identical for
    # every arm, so the (small) checkpoint overhead stays comparable; noted in
    # the report.
    "SFT_CHECKPOINT_EVERY": "250",
    "SFT_BENCH_EVERY": "0",        # no in-run benches for a speed test
    "PYTHONPATH": "chess-trainer",
}

ARMS: dict[str, dict] = {
    "tinker": {
        "module": "chess_trainer.sft_train",
        "env": {
            "RUN_ID": "speed100k_tinker",
            "CKPT_PREFIX": "spdtk_",
            "SFT_STATUS_PATH": f"{ART}/speed100k_tinker_status.json",
        },
        "arm_file": None,
    },
    "fireworks": {
        "module": "chess_trainer.fireworks_sft",
        "env": {
            "CHESS_PROVIDER": "fireworks",
            "RUN_ID": "speed100k_fw",
            "CKPT_PREFIX": "spdfw_",
            "FW_SFT_STATUS_PATH": f"{ART}/speed100k_fw_status.json",
            # No dedicated deployment: this is a speed benchmark, and a B200
            # deployment bills hourly. The checkpoint is registered undeployed.
        },
        "arm_file": f"{ART}/.arm-fw-sft",
    },
    "river": {
        "module": "chess_trainer.river_sft",
        "env": {
            "CHESS_PROVIDER": "river",
            "RUN_ID": "speed100k_river",
            "CKPT_PREFIX": "spdrv_",
        },
        "arm_file": f"{ART}/.arm-river-sft",
    },
}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _arm_lock_path(name: str) -> str:
    return f"{ART}/.speed_bench_{name}.pid"


def _arm_running_elsewhere(name: str) -> bool:
    """True if another orchestrator process is currently running this arm
    (arms may run in parallel across providers -- remote jobs don't contend)."""
    try:
        pid = int(open(_arm_lock_path(name)).read().strip())
    except (OSError, ValueError):
        return False
    return _pid_alive(pid)


def _load_results() -> dict:
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _merge_result(name: str, res: dict, n_rows: int) -> None:
    """Reload-merge-write so parallel arm runners never clobber each other."""
    results = _load_results()
    results.setdefault("dataset", DATASET)
    results["rows"] = n_rows
    results.setdefault("knobs", {k: v for k, v in COMMON_ENV.items()
                                 if k.startswith(("SFT_", "LORA"))})
    results.setdefault("arms", {})
    results["arms"][name] = res
    with open(RESULTS_PATH + ".tmp", "w") as f:
        json.dump(results, f, indent=2)
    os.replace(RESULTS_PATH + ".tmp", RESULTS_PATH)


def _run_arm(name: str) -> dict:
    spec = ARMS[name]
    env = dict(os.environ)
    env.update(COMMON_ENV)
    env.update(spec["env"])
    if spec["arm_file"]:
        with open(spec["arm_file"], "w") as f:
            f.write("armed by sft_speed_bench\n")

    log_path = f"{ART}/speed_bench_{name}.log"
    print(f"\n{'='*66}\n[speed_bench] ARM {name}: python -m {spec['module']}"
          f"\n[speed_bench] log -> {log_path}\n{'='*66}", flush=True)

    with open(_arm_lock_path(name), "w") as f:
        f.write(str(os.getpid()))
    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", spec["module"]],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    with open(log_path, "w") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            stamp = f"[{time.time()-t0:8.1f}s] "
            log.write(stamp + line)
            log.flush()
            # Keep the workflow console alive but not flooded: echo phase-ish
            # lines and every ~50th step line.
            if ("step" not in line) or ("step 0 " in line) or ("00 |" in line):
                print(stamp + line.rstrip(), flush=True)
    rc = proc.wait()
    wall = time.time() - t0
    try:
        os.remove(_arm_lock_path(name))
    except OSError:
        pass

    result = {
        "arm": name,
        "returncode": rc,
        "ok": rc == 0,
        "wall_seconds": round(wall, 1),
        "wall_hours": round(wall / 3600, 3),
        "log": log_path,
        "run_id": spec["env"]["RUN_ID"],
    }
    print(f"[speed_bench] ARM {name} finished rc={rc} in {wall/60:.1f} min", flush=True)
    return result


def main() -> None:
    if not os.path.exists(DATASET):
        raise SystemExit(f"Benchmark dataset missing: {DATASET}")
    n_rows = sum(1 for _ in open(DATASET))
    arms = [a.strip() for a in
            os.environ.get("SPEED_BENCH_ARMS", "tinker,fireworks,river").split(",")
            if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"Unknown arm {a!r}; valid: {sorted(ARMS)}")

    print(f"[speed_bench] dataset={DATASET} rows={n_rows} arms={arms}", flush=True)

    for name in arms:
        # Re-read from disk each iteration: arms may run in parallel across
        # orchestrator processes (remote providers don't contend), and a
        # relaunch after an environment reboot must skip finished arms.
        prior = _load_results().get("arms", {}).get(name)
        if prior and prior.get("ok"):
            print(f"[speed_bench] ARM {name} already ok -- skipping", flush=True)
            continue
        if _arm_running_elsewhere(name):
            print(f"[speed_bench] ARM {name} running in another process -- skipping",
                  flush=True)
            continue
        try:
            res = _run_arm(name)
        except BaseException as e:
            res = {"arm": name, "ok": False, "error": f"{type(e).__name__}: {e}"}
        # examples/hour and tokens/hour from end-to-end wall time (the number
        # that matters for a 10M run); per the run-status contract, never steps/h.
        if res.get("ok") and res.get("wall_seconds"):
            res["examples_per_hour"] = round(n_rows / (res["wall_seconds"] / 3600))
        _merge_result(name, res, n_rows)
        print(f"[speed_bench] results updated -> {RESULTS_PATH}", flush=True)

    print("\nSPEED_BENCH_COMPLETE")
    for name, res in _load_results().get("arms", {}).items():
        print(f"  {name:10s} ok={res.get('ok')} wall={res.get('wall_hours')}h "
              f"ex/h={res.get('examples_per_hour')}")


if __name__ == "__main__":
    main()
