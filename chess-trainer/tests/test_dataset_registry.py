"""Tests for the object-storage-backed dataset pointer layer.

The dataset caches are keyed local files; :mod:`dataset_registry` mirrors them to
object storage (with a small ``datasets.json`` pointer file) so a *fresh
workspace* can pull a built slice back instead of re-streaming the ~20GB public
DB or re-probing the Syzygy tablebases. These tests use a fake in-memory client
(never the real bucket) to pin: push uploads + records the pointer, pull restores
a slice into a clean cache, a build with an empty local cache but a populated
bucket reuses the slice without any streaming/generation, and the whole thing
stays inert when the backend is disabled.
"""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import dataset_registry
from chess_trainer import object_store
from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame


class _FakeBucket:
    """A minimal in-memory stand-in for the Replit object-storage client."""

    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def exists(self, key):
        return key in self.blobs

    def upload_from_filename(self, key, src):
        with open(src, "rb") as f:
            self.blobs[key] = f.read()

    def download_to_filename(self, key, dst):
        with open(dst, "wb") as f:
            f.write(self.blobs[key])


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Enable the backend against a fresh fake bucket + tmp cache/registry dirs."""
    bucket = _FakeBucket()
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setenv("PUBLIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ENDGAME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.json"))
    return bucket


def _eval_rows(n: int, depth: int = 25) -> list[str]:
    lines: list[str] = []
    board = chess.Board()
    for _ in range(n):
        legal = list(board.legal_moves)
        if not legal:
            board = chess.Board()
            legal = list(board.legal_moves)
        move = legal[0]
        lines.append(
            json.dumps(
                {
                    "fen": board.fen(),
                    "evals": [{"depth": depth, "pvs": [{"cp": 5, "line": move.uci()}]}],
                }
            )
            + "\n"
        )
        board.push(move)
    return lines


def _counting_stream(rows, calls):
    def _stream(url_or_path):
        calls["n"] = calls.get("n", 0) + 1
        yield from rows

    return _stream


# --------------------------------------------------------------------------- #
# Registry primitives
# --------------------------------------------------------------------------- #
def test_push_uploads_and_records_pointer(store, tmp_path):
    slice_path = tmp_path / "cache" / "slice.jsonl"
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    slice_path.write_text('{"fen": "x", "prompt": "p", "completion": "c", "best_move": "e2e4"}\n')
    meta_path = tmp_path / "cache" / "slice.meta.json"
    meta_path.write_text(json.dumps({"rows": 1, "exhausted": True}))

    ok = dataset_registry.push(
        "public_eval_d20_abc", str(slice_path), str(meta_path),
        rows=1, exhausted=True, params={"min_depth": 20},
    )
    assert ok
    assert "chess-trainer/datasets/public_eval_d20_abc.jsonl" in store.blobs
    assert "chess-trainer/datasets/public_eval_d20_abc.meta.json" in store.blobs

    entry = dataset_registry.get_entry("public_eval_d20_abc")
    assert entry is not None
    assert entry["rows"] == 1
    assert entry["exhausted"] is True
    assert entry["object_key"] == "chess-trainer/datasets/public_eval_d20_abc.jsonl"


def test_pull_restores_into_clean_cache(store, tmp_path):
    # Seed the bucket via push, then pull into a *different* (empty) cache path.
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n{"fen": "y"}\n')
    meta = tmp_path / "src.meta.json"
    meta.write_text(json.dumps({"rows": 2, "exhausted": False}))
    dataset_registry.push("k1", str(src), str(meta), rows=2, exhausted=False, params={})

    dst = tmp_path / "fresh" / "k1.jsonl"
    dst_meta = tmp_path / "fresh" / "k1.meta.json"
    assert dataset_registry.pull("k1", str(dst), str(dst_meta)) is True
    assert dst.exists() and dst.read_text().count("\n") == 2
    assert dst_meta.exists()


def test_pull_skips_when_local_cache_present(store, tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n')
    dataset_registry.push("k2", str(src), str(tmp_path / "none.meta.json"),
                          rows=1, exhausted=False, params={})
    # A local file already exists -> pull must not clobber it.
    local = tmp_path / "local.jsonl"
    local.write_text("KEEP\n")
    assert dataset_registry.pull("k2", str(local), str(tmp_path / "l.meta.json")) is False
    assert local.read_text() == "KEEP\n"


def test_pull_missing_object_is_noop(store, tmp_path):
    dst = tmp_path / "x.jsonl"
    assert dataset_registry.pull("never-pushed", str(dst), str(tmp_path / "x.meta.json")) is False
    assert not dst.exists()


def test_disabled_backend_is_inert(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.json"))
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n')
    assert dataset_registry.push("k", str(src), str(tmp_path / "m.json"),
                                 rows=1, exhausted=False, params={}) is False
    assert dataset_registry.pull("k", str(tmp_path / "dst.jsonl"), str(tmp_path / "m2.json")) is False


def test_ensure_pushed_uploads_missing_slice(store, tmp_path):
    src = tmp_path / "cache" / "k3.jsonl"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text('{"fen": "a"}\n{"fen": "b"}\n')
    meta = tmp_path / "cache" / "k3.meta.json"
    meta.write_text(json.dumps({"rows": 2, "exhausted": False}))

    assert dataset_registry.ensure_pushed("k3", str(src), str(meta), params={}) is True
    assert "chess-trainer/datasets/k3.jsonl" in store.blobs
    assert dataset_registry.get_entry("k3")["rows"] == 2


def test_ensure_pushed_noop_when_already_synced(store, tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n')
    meta = tmp_path / "src.meta.json"
    meta.write_text(json.dumps({"rows": 1, "exhausted": False}))
    dataset_registry.push("k4", str(src), str(meta), rows=1, exhausted=False, params={})
    uploads_before = dict(store.blobs)

    assert dataset_registry.ensure_pushed("k4", str(src), str(meta), params={}) is True
    assert store.blobs == uploads_before  # no re-upload


def test_ensure_pushed_repushes_stale_remote(store, tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n')
    meta = tmp_path / "src.meta.json"
    meta.write_text(json.dumps({"rows": 1, "exhausted": False}))
    dataset_registry.push("k5", str(src), str(meta), rows=1, exhausted=False, params={})
    # Local slice grows (e.g. cache extended) but push was interrupted.
    src.write_text('{"fen": "x"}\n{"fen": "y"}\n')
    meta.write_text(json.dumps({"rows": 2, "exhausted": False}))

    assert dataset_registry.ensure_pushed("k5", str(src), str(meta), params={}) is True
    assert store.blobs["chess-trainer/datasets/k5.jsonl"].count(b"\n") == 2
    assert dataset_registry.get_entry("k5")["rows"] == 2


def test_pull_refuses_truncated_remote(store, tmp_path):
    """A remote body truncated during an earlier upload (pointer/meta still
    record the full row count) must be refused, not trained on."""
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "a"}\n{"fen": "b"}\n{"fen": "c"}\n')
    meta = tmp_path / "src.meta.json"
    meta.write_text(json.dumps({"rows": 3, "exhausted": False}))
    dataset_registry.push("k6", str(src), str(meta), rows=3, exhausted=False, params={})

    # Corrupt the remote body: drop the last row, keep meta + pointer intact.
    store.blobs["chess-trainer/datasets/k6.jsonl"] = b'{"fen": "a"}\n{"fen": "b"}\n'

    dst = tmp_path / "fresh" / "k6.jsonl"
    dst_meta = tmp_path / "fresh" / "k6.meta.json"
    assert dataset_registry.pull("k6", str(dst), str(dst_meta)) is False
    assert not dst.exists(), "corrupted download must be deleted, not left behind"
    assert not dst_meta.exists()


def test_pull_refuses_truncated_remote_via_registry_pointer(store, tmp_path):
    """No meta sidecar in the bucket: the registry pointer's row count still
    catches the truncated body. (Push now synthesizes a meta when the caller
    has none, so drop it from the bucket to model a legacy pre-#503 slice.)"""
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "a"}\n{"fen": "b"}\n')
    dataset_registry.push("k7", str(src), str(tmp_path / "no.meta.json"),
                          rows=2, exhausted=False, params={})
    store.blobs.pop("chess-trainer/datasets/k7.meta.json", None)
    store.blobs["chess-trainer/datasets/k7.jsonl"] = b'{"fen": "a"}\n'

    dst = tmp_path / "fresh" / "k7.jsonl"
    assert dataset_registry.pull("k7", str(dst), str(tmp_path / "fresh" / "k7.meta.json")) is False
    assert not dst.exists()


def test_ensure_pushed_repushes_truncated_remote(store, tmp_path):
    """Pointer rows match the local slice, the remote key exists, but the
    remote body is short: ensure_pushed must treat it as stale and re-push."""
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "a"}\n{"fen": "b"}\n{"fen": "c"}\n')
    meta = tmp_path / "src.meta.json"
    meta.write_text(json.dumps({"rows": 3, "exhausted": False}))
    dataset_registry.push("k8", str(src), str(meta), rows=3, exhausted=False, params={})

    store.blobs["chess-trainer/datasets/k8.jsonl"] = b'{"fen": "a"}\n'

    assert dataset_registry.ensure_pushed("k8", str(src), str(meta), params={}) is True
    assert store.blobs["chess-trainer/datasets/k8.jsonl"].count(b"\n") == 3, (
        "truncated remote body must be replaced by a full re-push"
    )
    assert dataset_registry.get_entry("k8")["rows"] == 3


def test_ensure_pushed_inert_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.json"))
    src = tmp_path / "src.jsonl"
    src.write_text('{"fen": "x"}\n')
    assert dataset_registry.ensure_pushed("k", str(src), str(tmp_path / "m.json"), params={}) is False


def test_endgame_cache_served_run_pushes_missing_slice(store, tmp_path, monkeypatch):
    """An interrupted run left a complete local cache but no remote copy: a
    restarted run that serves purely from cache must still end with the push."""
    from chess_trainer.data_pipeline import Example

    made = [
        Example(prompt=f"p{i}", completion=" x", best_move="e2e4", fen=f"fen-{i}")
        for i in range(20)
    ]
    calls: dict = {}

    def _fake_raw(*, num_positions, syzygy_path, seed, win_bias, seen_fens=None):
        calls["n"] = calls.get("n", 0) + 1
        for ex in made[:num_positions]:
            yield ex

    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw)

    first = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(first) == 10 and calls["n"] == 1

    # Simulate the interruption: the cache finished locally but the upload never
    # happened (wipe the bucket and the registry pointer).
    store.blobs.clear()
    dataset_registry._write_all({})

    second = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(second) == 10
    assert calls["n"] == 1, "must serve from the complete local cache"
    cache_key = endgame._cache_key(0, 0.75)
    assert f"chess-trainer/datasets/{cache_key}.jsonl" in store.blobs, (
        "cache-served run must push the slice it found missing remotely"
    )
    assert dataset_registry.get_entry(cache_key) is not None


def test_public_cache_served_run_pushes_missing_slice(store, tmp_path, monkeypatch):
    """Same interrupted-run recovery for the public-DB pipeline: a run served
    entirely from a complete local cache must still end with the push."""
    rows = _eval_rows(30)
    calls: dict = {}
    monkeypatch.setattr(general, "_open_public_stream", _counting_stream(rows, calls))

    first = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(first) == 10 and calls["n"] == 1
    assert store.blobs

    # Interruption: cache complete locally, but the upload never landed.
    store.blobs.clear()
    dataset_registry._write_all({})

    second = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(second) == 10
    assert calls["n"] == 1, "must serve from the complete local cache"
    assert any(k.endswith(".jsonl") for k in store.blobs), (
        "cache-served run must push the slice it found missing remotely"
    )


# --------------------------------------------------------------------------- #
# Append-only log mirroring (crawl/graded logs)
# --------------------------------------------------------------------------- #
def test_push_log_uploads_and_records_pointer(store, tmp_path):
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n{"id": "b"}\n')
    assert dataset_registry.push_log("crawl.jsonl", str(log)) is True
    assert "chess-trainer/datasets/logs/crawl.jsonl" in store.blobs
    entry = dataset_registry.get_entry("log:crawl.jsonl")
    assert entry is not None and entry["rows"] == 2 and entry["log"] is True


def test_push_log_skips_when_already_mirrored(store, tmp_path):
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n')
    dataset_registry.push_log("crawl.jsonl", str(log))
    blobs_before = dict(store.blobs)
    assert dataset_registry.push_log("crawl.jsonl", str(log)) is True
    assert store.blobs == blobs_before  # no re-upload at the same length


def test_push_log_refuses_to_shrink_remote(store, tmp_path):
    """A shorter local log must never clobber a longer mirrored copy — that
    would destroy progress made in another environment."""
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n')
    dataset_registry.push_log("crawl.jsonl", str(log))
    short = tmp_path / "short.jsonl"
    short.write_text('{"id": "a"}\n')
    assert dataset_registry.push_log("crawl.jsonl", str(short)) is False
    assert store.blobs["chess-trainer/datasets/logs/crawl.jsonl"].count(b"\n") == 3
    assert dataset_registry.get_entry("log:crawl.jsonl")["rows"] == 3


def test_push_log_grows_remote(store, tmp_path):
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n')
    dataset_registry.push_log("crawl.jsonl", str(log))
    log.write_text('{"id": "a"}\n{"id": "b"}\n')
    assert dataset_registry.push_log("crawl.jsonl", str(log)) is True
    assert store.blobs["chess-trainer/datasets/logs/crawl.jsonl"].count(b"\n") == 2
    assert dataset_registry.get_entry("log:crawl.jsonl")["rows"] == 2


def test_pull_log_restores_into_fresh_env(store, tmp_path):
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n{"id": "b"}\n')
    dataset_registry.push_log("crawl.jsonl", str(log))
    dst = tmp_path / "fresh" / "crawl.jsonl"
    assert dataset_registry.pull_log("crawl.jsonl", str(dst)) is True
    assert dst.read_text() == log.read_text()


def test_pull_log_never_clobbers_local(store, tmp_path):
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n')
    dataset_registry.push_log("crawl.jsonl", str(log))
    local = tmp_path / "local.jsonl"
    local.write_text("KEEP\n")
    assert dataset_registry.pull_log("crawl.jsonl", str(local)) is False
    assert local.read_text() == "KEEP\n"


def test_pull_log_missing_object_is_noop(store, tmp_path):
    dst = tmp_path / "never.jsonl"
    assert dataset_registry.pull_log("never.jsonl", str(dst)) is False
    assert not dst.exists()


def test_log_mirroring_inert_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.json"))
    log = tmp_path / "crawl.jsonl"
    log.write_text('{"id": "a"}\n')
    assert dataset_registry.push_log("crawl.jsonl", str(log)) is False
    assert dataset_registry.pull_log("crawl.jsonl", str(tmp_path / "dst.jsonl")) is False


# --------------------------------------------------------------------------- #
# End-to-end: build parks the slice; a clean workspace reuses it
# --------------------------------------------------------------------------- #
def test_public_build_reuses_bucket_across_clean_cache(store, tmp_path, monkeypatch):
    rows = _eval_rows(30)
    calls: dict = {}
    monkeypatch.setattr(general, "_open_public_stream", _counting_stream(rows, calls))

    first = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(first) == 10 and calls["n"] == 1, "first build streams the DB"
    assert store.blobs, "the built slice must be parked in object storage"

    # Simulate a fresh workspace: wipe the local cache dir, keep the bucket.
    import shutil
    shutil.rmtree(tmp_path / "cache", ignore_errors=True)

    second = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(second) == 10
    assert calls["n"] == 1, "clean workspace must pull from object storage, not re-stream"
    assert [e.fen for e in first] == [e.fen for e in second]


def test_endgame_build_reuses_bucket_without_tablebases(store, tmp_path, monkeypatch):
    from chess_trainer.data_pipeline import Example

    made = [
        Example(prompt=f"p{i}", completion=" x", best_move="e2e4", fen=f"fen-{i}")
        for i in range(20)
    ]
    calls: dict = {}

    def _fake_raw(*, num_positions, syzygy_path, seed, win_bias, seen_fens=None):
        calls["n"] = calls.get("n", 0) + 1
        for ex in made[:num_positions]:
            yield ex

    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw)

    first = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(first) == 10 and calls["n"] == 1, "first build generates via tablebases"

    import shutil
    shutil.rmtree(tmp_path / "cache", ignore_errors=True)

    second = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(second) == 10
    assert calls["n"] == 1, "clean workspace must pull the slice, never re-probe tablebases"
    assert [e.fen for e in first] == [e.fen for e in second]

def _concurrent_put(registry_file: str, key: str, n: int, barrier) -> None:
    """Child-process worker: hammer the shared pointer file with put cycles."""
    from chess_trainer import dataset_registry as reg

    reg._REGISTRY_FILE = registry_file
    barrier.wait()  # maximize overlap between workers
    for i in range(n):
        reg._put_entry(key, rows=i + 1, exhausted=False, params={"seed": key})

def test_concurrent_pushes_from_separate_processes_keep_all_entries(tmp_path):
    """Two processes racing read-modify-write cycles cannot drop entries.

    This is the parallel-endgame-worker failure mode: several seeds push at
    once, and without a cross-process lock one worker's freshly written entry
    is silently overwritten by another worker that read the file before it.
    """
    import multiprocessing

    registry_file = str(tmp_path / "datasets.json")
    ctx = multiprocessing.get_context("fork")
    keys = ["endgame_seed_a", "endgame_seed_b", "endgame_seed_c"]
    barrier = ctx.Barrier(len(keys))
    procs = [
        ctx.Process(target=_concurrent_put, args=(registry_file, key, 25, barrier))
        for key in keys
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0

    with open(registry_file) as f:
        data = json.load(f)  # strict parse: no trailing garbage either
    for key in keys:
        assert key in data, f"entry for {key} was dropped by a racing writer"
        assert data[key]["rows"] == 25


# --------------------------------------------------------------------------- #
# Push-side validation and upload ordering (task #503)
# --------------------------------------------------------------------------- #
def _slice_with_meta(tmp_path, n_rows=2, meta_rows=None):
    src = tmp_path / "v.jsonl"
    src.write_text("".join(f'{{"fen": "f{i}"}}\n' for i in range(n_rows)))
    meta = tmp_path / "v.meta.json"
    if meta_rows is not None:
        meta.write_text(json.dumps({"rows": meta_rows, "exhausted": False}))
    return src, meta


def test_push_refuses_row_count_mismatch(store, tmp_path, capsys):
    """A truncated local body (or broken caller row accounting) must never
    mirror cleanly behind an authoritative-looking pointer."""
    src, meta = _slice_with_meta(tmp_path, n_rows=2, meta_rows=2)
    ok = dataset_registry.push("t1", str(src), str(meta),
                               rows=3, exhausted=False, params={})
    assert ok is False
    assert store.blobs == {}, "nothing may be uploaded on refusal"
    assert dataset_registry.get_entry("t1") is None
    assert "refusing to push" in capsys.readouterr().err


def test_push_refuses_torn_meta_sidecar(store, tmp_path, capsys):
    src, meta = _slice_with_meta(tmp_path, n_rows=2)
    meta.write_text('{"rows": 2')  # torn write: half a document
    ok = dataset_registry.push("t2", str(src), str(meta),
                               rows=2, exhausted=False, params={})
    assert ok is False
    assert store.blobs == {}
    assert dataset_registry.get_entry("t2") is None
    assert "does not parse" in capsys.readouterr().err


def test_push_refuses_meta_body_disagreement(store, tmp_path, capsys):
    """A stale meta claiming more rows than the body holds would mirror a
    pair every future pull refuses — refuse it at the source instead."""
    src, meta = _slice_with_meta(tmp_path, n_rows=2, meta_rows=5)
    ok = dataset_registry.push("t3", str(src), str(meta),
                               rows=2, exhausted=False, params={})
    assert ok is False
    assert store.blobs == {}
    assert dataset_registry.get_entry("t3") is None


def test_push_synthesizes_missing_meta(store, tmp_path):
    """No sidecar: push writes one (atomically) so the remote pair is always
    self-checking, then mirrors both."""
    src, meta = _slice_with_meta(tmp_path, n_rows=2)
    ok = dataset_registry.push("t4", str(src), str(meta),
                               rows=2, exhausted=True, params={"seed": 7})
    assert ok is True
    assert json.loads(meta.read_text())["rows"] == 2
    remote_meta = json.loads(store.blobs["chess-trainer/datasets/t4.meta.json"])
    assert remote_meta["rows"] == 2
    assert remote_meta["params"] == {"seed": 7}


def test_push_meta_upload_failure_uploads_nothing_else(store, tmp_path, monkeypatch):
    """Meta uploads first; if it fails, neither the body nor the pointer may
    be touched."""
    src, meta = _slice_with_meta(tmp_path, n_rows=1, meta_rows=1)
    orig = store.upload_from_filename

    def _fail_meta(key, path):
        if key.endswith(".meta.json"):
            raise IOError("bucket hiccup")
        orig(key, path)

    monkeypatch.setattr(store, "upload_from_filename", _fail_meta)
    ok = dataset_registry.push("t5", str(src), str(meta),
                               rows=1, exhausted=False, params={})
    assert ok is False
    assert store.blobs == {}
    assert dataset_registry.get_entry("t5") is None


def test_push_body_upload_failure_is_refusable_then_recoverable(store, tmp_path, monkeypatch):
    """Crash window between the meta and body uploads: the leftover remote
    state must be one pull ignores, and a later push must fully recover."""
    src, meta = _slice_with_meta(tmp_path, n_rows=1, meta_rows=1)
    orig = store.upload_from_filename

    def _fail_body(key, path):
        if key.endswith(".jsonl"):
            raise IOError("crash mid-push")
        orig(key, path)

    monkeypatch.setattr(store, "upload_from_filename", _fail_body)
    ok = dataset_registry.push("t6", str(src), str(meta),
                               rows=1, exhausted=False, params={})
    assert ok is False
    assert dataset_registry.get_entry("t6") is None, "pointer is written last"
    assert "chess-trainer/datasets/t6.jsonl" not in store.blobs

    dst = tmp_path / "fresh" / "t6.jsonl"
    dst_meta = tmp_path / "fresh" / "t6.meta.json"
    assert dataset_registry.pull("t6", str(dst), str(dst_meta)) is False
    assert not dst.exists(), "an orphaned remote meta must never yield data"

    monkeypatch.setattr(store, "upload_from_filename", orig)  # backend healed
    assert dataset_registry.push("t6", str(src), str(meta),
                                 rows=1, exhausted=False, params={}) is True
    assert dataset_registry.pull("t6", str(dst), str(dst_meta)) is True
    assert dst.read_text().count("\n") == 1


def test_registry_isolated_and_backend_off_by_default(tmp_path):
    """The autouse conftest guard: without the `store` fixture, dataset code
    sees a tmp registry file and a disabled backend — a stray test can neither
    append junk to the git-tracked datasets.json nor touch the live bucket."""
    assert dataset_registry._REGISTRY_FILE.endswith("datasets.test.json")
    assert str(tmp_path) in dataset_registry._REGISTRY_FILE
    assert object_store.is_enabled() is False
    dataset_registry._put_entry("guard-check", rows=1, exhausted=False, params={})
    assert dataset_registry.get_entry("guard-check")["rows"] == 1
