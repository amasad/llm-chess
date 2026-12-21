"""Pre-warm future endgame chunk caches for the scale-30M run.

The scale30m orchestrator consumes ~250k-row endgame chunks bottom-up
(seed 1000, 1001, ...). Tablebase probing is single-threaded and the box has
2 cores, so this warmer runs as a second process alongside the orchestrator.

Parallel-worker mode: when ``artifacts/endgame_worker_seeds.json`` exists it
lists chunk seeds that remote worker tasks are generating on their own
machines (each worker pushes its finished chunk to object storage via the
normal cache push). For those seeds this process only *pulls*; it generates
locally just the seeds nobody else owns, ascending so the orchestrator finds
its next chunk ready. It keeps polling until every remaining seed has a
sealed cache (meta sidecar present), acting as the download side of the
worker fan-out.

A seed is skipped when its meta sidecar exists (sealed) or when a cache file
without a sidecar exists for a non-worker seed (in flight by the orchestrator).
Safe to restart -- completed caches are durable, a partial one is regenerated
by whoever owns the seed.
"""
from __future__ import annotations

import json
import os
import time

from chess_trainer import dataset_registry
from chess_trainer import tablebase_pipeline as tp

WIN_BIAS = 0.75
SEED_BASE = 1000
TOTAL_ROWS = int(os.environ.get("ENDGAME_TOTAL_ROWS", "6300000"))
CHUNK_ROWS = int(os.environ.get("ENDGAME_CHUNK_ROWS", "250000"))
# Small headroom over the orchestrator's per-chunk request so dedupe losses
# at assembly time don't force a cache regrow.
HEADROOM = 8000
WORKER_SEEDS_FILE = os.path.join("chess-trainer", "artifacts", "endgame_worker_seeds.json")
POLL_SECONDS = 120


def _worker_seeds() -> set[int]:
    try:
        with open(WORKER_SEEDS_FILE) as f:
            return set(int(s) for s in json.load(f)["seeds"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return set()


def _pull_worker_chunk(seed: int) -> bool:
    """Pull one worker-owned chunk, discarding any unsealed local body first."""
    cache_path, meta_path = tp._cache_paths(seed, WIN_BIAS)
    if os.path.exists(meta_path):
        return True
    if os.path.exists(cache_path):
        # dataset_registry.pull() deliberately treats any local body as
        # authoritative. For a worker-owned seed, a body without its sealing
        # sidecar can only be a torn download left by an interrupted pull.
        print(f"seed={seed}: removing unsealed worker chunk before retry", flush=True)
        os.remove(cache_path)
    return dataset_registry.pull(tp._cache_key(seed, WIN_BIAS), cache_path, meta_path)


def main() -> None:
    syzygy_path = os.environ.get("SYZYGY_PATH", tp.DEFAULT_SYZYGY_PATH)
    tp.ensure_tablebases(syzygy_path)

    # Per-chunk request sizes exactly as the orchestrator will issue them.
    wants = []
    remaining = TOTAL_ROWS
    while remaining > 0:
        w = min(CHUNK_ROWS, remaining)
        wants.append(w)
        remaining -= w

    worker_seeds = _worker_seeds()
    if worker_seeds:
        print(f"worker seeds (pull-only here): {sorted(worker_seeds)}", flush=True)

    # Tail seeds this warmer generates itself on the second core, OVERSIZED so
    # assembly-time dedupe (which rejects ~50% of tail-chunk rows) never forces
    # a regrow. Ascending, and only seeds no remote worker owns; each finishes
    # hours before the orchestrator can arrive at it, so no writer collision.
    local_env = os.environ.get("WARMER_LOCAL_SEEDS", "1023,1024,1025")
    local_rows = int(os.environ.get("WARMER_LOCAL_ROWS", "800000"))
    for seed in [int(s) for s in local_env.split(",") if s.strip()]:
        if seed in worker_seeds:
            continue
        cache_path, meta_path = tp._cache_paths(seed, WIN_BIAS)
        if os.path.exists(meta_path) or os.path.exists(cache_path):
            continue
        if dataset_registry.pull(tp._cache_key(seed, WIN_BIAS), cache_path, meta_path):
            print(f"seed={seed}: pulled worker chunk", flush=True)
            continue
        print(f"warming seed={seed} locally ({local_rows:,} rows, oversized) ...", flush=True)
        n = 0
        for _ in tp.generate_examples(
            num_positions=local_rows, syzygy_path=syzygy_path,
            seed=seed, seen_fens=set(),
        ):
            n += 1
        print(f"seed={seed}: cache ready ({n:,} rows served)", flush=True)

    while True:
        pending = 0
        for idx in range(len(wants)):  # ascending: stay just ahead of the orchestrator
            seed = SEED_BASE + idx
            cache_path, meta_path = tp._cache_paths(seed, WIN_BIAS)
            if os.path.exists(meta_path):
                continue  # sealed
            if seed in worker_seeds:
                # A remote worker owns this seed: never generate, only pull.
                if _pull_worker_chunk(seed):
                    print(f"seed={seed}: pulled worker chunk", flush=True)
                else:
                    pending += 1
                continue
            # Non-worker seed: the orchestrator owns it. NEVER generate here --
            # two writers on one cache file corrupt it (learned the hard way on
            # seed 1006 when the orchestrator caught up to an in-flight warm).
            continue
        if pending == 0:
            break
        print(f"{pending} worker chunk(s) still pending; polling again in {POLL_SECONDS}s", flush=True)
        time.sleep(POLL_SECONDS)
    print("warmer done (all remaining chunks sealed or in flight locally)", flush=True)


if __name__ == "__main__":
    main()
