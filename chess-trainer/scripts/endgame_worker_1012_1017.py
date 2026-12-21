"""One-shot parallel worker for the 30M corpus build: endgame seeds 1012 & 1017.

Requests ROWS = 268,000 rows per seed (the chunk size the main run consumes).
The cache machinery in `tablebase_pipeline` deliberately overshoots by a small
headroom when it (re)generates a cache (`gen_target = target + max(10_000,
target // 50)`), so the on-disk cache/meta/object-storage copies legitimately
hold 278,000 rows per seed. That is expected and deterministic: rerunning this
script reproduces byte-identical caches, and any consumer asking for 268,000
rows gets the identical leading slice. Each finished chunk is auto-pushed to
Object Storage by `dataset_registry.push` inside the cache writer.
"""
import json
import multiprocessing as mp
import os

from chess_trainer import tablebase_pipeline as tp

SEEDS = (1012, 1017)
ROWS = 268000  # rows served per seed; cache overshoots to 278,000 by design


def go(seed):
    sp = os.environ.get("SYZYGY_PATH", tp.DEFAULT_SYZYGY_PATH)
    n = sum(1 for _ in tp.generate_examples(
        num_positions=ROWS, syzygy_path=sp, seed=seed, seen_fens=set()))
    print("done seed", seed, n, flush=True)


def verify(seed):
    """Post-run check: cache, meta sidecar, and registry pointer all agree."""
    from chess_trainer import dataset_registry
    cache_path, meta_path = tp._cache_paths(seed, 0.75)
    key = tp._cache_key(seed, 0.75)
    assert os.path.exists(cache_path), f"missing cache {cache_path}"
    assert os.path.exists(meta_path), f"missing meta sidecar {meta_path}"
    with open(meta_path) as f:
        meta_rows = json.load(f)["rows"]
    cache_rows = tp._count_cache_rows(cache_path)
    assert cache_rows == meta_rows, (
        f"seed {seed}: cache rows {cache_rows} != meta rows {meta_rows}")
    assert cache_rows >= ROWS, (
        f"seed {seed}: cache rows {cache_rows} < required {ROWS}")
    entry = dataset_registry.get_entry(key)
    assert entry is not None, f"seed {seed}: no datasets.json entry for {key}"
    assert entry["rows"] == cache_rows, (
        f"seed {seed}: registry rows {entry['rows']} != cache rows {cache_rows}")
    print(f"verified seed {seed}: {cache_rows} rows "
          f"(meta + registry consistent, >= {ROWS})", flush=True)


if __name__ == "__main__":
    sp = os.environ.get("SYZYGY_PATH", tp.DEFAULT_SYZYGY_PATH)
    tp.ensure_tablebases(sp)
    ps = [mp.Process(target=go, args=(s,)) for s in SEEDS]
    [p.start() for p in ps]
    [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps), "a seed worker failed"
    for s in SEEDS:
        verify(s)
    print("worker done", flush=True)
