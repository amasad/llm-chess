"""Token-id cache for SFT pre-tokenization -- hit, miss, and invalidation.

The SFT trainer pre-tokenizes its whole dataset once; on a durable resume the
encoded ids are reloaded from a disk cache instead of re-running the tokenizer.
The cache must be invalidated when the dataset file changes (mtime/size) or
when the model (hence tokenizer) changes, and any corruption must degrade to a
silent miss -- never an exception.
"""

from __future__ import annotations

import os

from chess_trainer.sft_train import (
    _token_cache_path,
    load_token_cache,
    prune_stale_token_caches,
    save_token_cache,
)

ENCODED = [([1, 2, 3], [4]), ([5], [6, 7])]
MODEL = "Qwen/Qwen3-8B"


def _write_dataset(tmp_path, content="line1\nline2\n"):
    p = tmp_path / "ds.jsonl"
    p.write_text(content)
    return str(p)


def test_cache_miss_when_absent(tmp_path):
    ds = _write_dataset(tmp_path)
    assert load_token_cache(ds, MODEL) is None


def test_cache_round_trip_hit(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    assert load_token_cache(ds, MODEL) == ENCODED
    assert os.path.exists(_token_cache_path(ds, MODEL))


def test_cache_invalidated_by_model_change(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    assert load_token_cache(ds, "some/other-model") is None


def test_cache_invalidated_by_dataset_change(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    # Rewrite the dataset with different content (size changes; mtime too).
    with open(ds, "w") as f:
        f.write("completely different rows\n" * 3)
    assert load_token_cache(ds, MODEL) is None


def test_cache_invalidated_by_mtime_only_change(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    # Same size, different mtime (a rebuilt file of identical length).
    st = os.stat(ds)
    os.utime(ds, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert load_token_cache(ds, MODEL) is None


def test_corrupt_cache_is_a_miss_not_an_error(tmp_path):
    ds = _write_dataset(tmp_path)
    with open(_token_cache_path(ds, MODEL), "wb") as f:
        f.write(b"not a pickle")
    assert load_token_cache(ds, MODEL) is None


# ---------------------------------------------------------------------------
# Stale-cache removal: an invalid cache must be deleted (not left to pile up),
# and re-saving must replace it in place -- never duplicate.
# ---------------------------------------------------------------------------

def test_stale_cache_removed_on_detection(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    with open(ds, "w") as f:
        f.write("rebuilt dataset -- old ids are dead\n")
    assert load_token_cache(ds, MODEL) is None
    assert not os.path.exists(_token_cache_path(ds, MODEL))  # dead file gone


def test_corrupt_cache_removed_on_detection(tmp_path):
    ds = _write_dataset(tmp_path)
    path = _token_cache_path(ds, MODEL)
    with open(path, "wb") as f:
        f.write(b"not a pickle")
    assert load_token_cache(ds, MODEL) is None
    assert not os.path.exists(path)


def test_invalidated_cache_replaced_not_duplicated(tmp_path):
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    # Rebuild the dataset, then save a fresh cache: exactly one cache file
    # (and no .tmp leftovers) may exist afterwards, and it must hit.
    with open(ds, "w") as f:
        f.write("rebuilt rows\n" * 2)
    assert load_token_cache(ds, MODEL) is None
    new_encoded = [([9], [10, 11])]
    save_token_cache(ds, MODEL, new_encoded)
    cache_files = [n for n in os.listdir(tmp_path) if ".tokcache-" in n]
    assert cache_files == [os.path.basename(_token_cache_path(ds, MODEL))]
    assert load_token_cache(ds, MODEL) == new_encoded


def test_prune_removes_only_stale_caches(tmp_path):
    # Valid cache: must survive.
    ds_ok = _write_dataset(tmp_path)
    save_token_cache(ds_ok, MODEL, ENCODED)
    # Stale cache: dataset rebuilt after the cache was written.
    ds_stale = str(tmp_path / "stale.jsonl")
    with open(ds_stale, "w") as f:
        f.write("v1\n")
    save_token_cache(ds_stale, MODEL, ENCODED)
    with open(ds_stale, "w") as f:
        f.write("v2 rebuilt\n")
    # Orphan cache: dataset deleted entirely.
    ds_gone = str(tmp_path / "gone.jsonl")
    with open(ds_gone, "w") as f:
        f.write("x\n")
    save_token_cache(ds_gone, MODEL, ENCODED)
    os.remove(ds_gone)
    # Crash leftover from an interrupted save.
    tmp_leftover = _token_cache_path(str(tmp_path / "crashed.jsonl"), MODEL) + ".tmp"
    with open(tmp_leftover, "wb") as f:
        f.write(b"partial")

    removed = prune_stale_token_caches(str(tmp_path))

    assert os.path.exists(_token_cache_path(ds_ok, MODEL))  # valid cache untouched
    assert load_token_cache(ds_ok, MODEL) == ENCODED
    assert set(removed) == {
        _token_cache_path(ds_stale, MODEL),
        _token_cache_path(ds_gone, MODEL),
        tmp_leftover,
    }
    for p in removed:
        assert not os.path.exists(p)


def test_prune_on_missing_directory_is_a_noop(tmp_path):
    assert prune_stale_token_caches(str(tmp_path / "nope")) == []


# --- concurrent arms: two base models, one corpus ------------------------
# A capacity A/B trains two base models on the SAME corpus file at the same
# time. Their token ids are different (different tokenizers), so the caches
# must be separate files, and neither trainer's housekeeping may delete the
# other's multi-GB encode.

OTHER_MODEL = "thinkingmachines/Inkling-Small"


def test_two_models_get_separate_cache_files(tmp_path):
    ds = _write_dataset(tmp_path)
    assert _token_cache_path(ds, MODEL) != _token_cache_path(ds, OTHER_MODEL)


def test_concurrent_model_caches_both_hit(tmp_path):
    ds = _write_dataset(tmp_path)
    other_encoded = [([99], [98])]
    save_token_cache(ds, MODEL, ENCODED)
    save_token_cache(ds, OTHER_MODEL, other_encoded)
    # Saving the second must not have clobbered the first.
    assert load_token_cache(ds, MODEL) == ENCODED
    assert load_token_cache(ds, OTHER_MODEL) == other_encoded


def test_prune_keeps_a_sibling_models_cache(tmp_path):
    """The live-lock regression: pruning must judge each cache against its own
    recorded model, not the caller's, or two concurrent arms delete each
    other's cache on every restart and never finish."""
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    save_token_cache(ds, OTHER_MODEL, ENCODED)

    assert prune_stale_token_caches(str(tmp_path)) == []

    assert load_token_cache(ds, MODEL) == ENCODED
    assert load_token_cache(ds, OTHER_MODEL) == ENCODED


def test_prune_still_removes_stale_sibling_cache(tmp_path):
    """...but a cache whose dataset was rebuilt is still dead, whatever model
    it belongs to."""
    ds = _write_dataset(tmp_path)
    save_token_cache(ds, MODEL, ENCODED)
    save_token_cache(ds, OTHER_MODEL, ENCODED)
    with open(ds, "w") as f:
        f.write("rebuilt corpus\n" * 5)

    removed = prune_stale_token_caches(str(tmp_path))

    assert set(removed) == {
        _token_cache_path(ds, MODEL),
        _token_cache_path(ds, OTHER_MODEL),
    }


def test_prune_removes_legacy_shared_cache(tmp_path):
    """The old scheme wrote one model-independent `<ds>.tokcache.pkl`. It can
    never be read again; sweep it so it stops occupying gigabytes."""
    ds = _write_dataset(tmp_path)
    legacy = ds + ".tokcache.pkl"
    with open(legacy, "wb") as f:
        f.write(b"old shared cache")

    removed = prune_stale_token_caches(str(tmp_path))

    assert removed == [legacy]
    assert not os.path.exists(legacy)


def test_tokenize_lock_is_reentrant_across_sequential_uses(tmp_path):
    """The lock must release cleanly -- a leaked flock would hang every later
    trainer on this corpus forever."""
    from chess_trainer.sft_train import _tokenize_lock

    ds = _write_dataset(tmp_path)
    for _ in range(3):
        with _tokenize_lock(ds):
            pass
