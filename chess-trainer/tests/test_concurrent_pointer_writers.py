"""Hammer test: shared JSON files under CONCURRENT lane writers (task #465).

Campaign arms now train, bench and get rated in parallel, so the registry and
the campaign document have several *processes* doing read-modify-write cycles
on them at once. Each individual write was already atomic, but that alone is
not enough:

* two unlocked read-modify-write cycles interleave and silently drop each
  other's keys (lost update), and
* a shared ``<path>.tmp`` name lets one writer rename another's temp file away
  mid-flight (crash, or worse, a partial document).

Torn writes to these files have reached git before, so this is checked by
brute force rather than by reasoning: N real processes hammering one file
while a reader parses it continuously. Every update must survive and every
read must see a complete document.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import pytest

from chess_trainer import checkpoints
from chess_trainer.pointer_file import (read_json_lenient, update_json_atomic,
                                        write_json_atomic)

WORKERS = 6
UPDATES = 25


# --------------------------------------------------------------------------- #
# Workers (module-level so they are picklable under any start method)
# --------------------------------------------------------------------------- #
def _campaign_worker(path: str, worker: int, n: int) -> None:
    for i in range(n):
        update_json_atomic(
            path, lambda doc, w=worker, i=i: {**doc, f"w{w}_{i}": w * 1000 + i})


def _registry_worker(pointer_file: str, ckpt_id: str, worker: int, n: int) -> None:
    checkpoints._POINTER_FILE = pointer_file
    for i in range(n):
        checkpoints.merge_metrics(ckpt_id, {f"w{worker}_{i}": {"v": i}})


def _annotate_worker(pointer_file: str, ckpt_id: str, worker: int, n: int) -> None:
    checkpoints._POINTER_FILE = pointer_file
    for i in range(n):
        checkpoints.annotate_checkpoint(
            ckpt_id, label=f"w{worker} i{i}", metrics={f"w{worker}_{i}": i},
            merge=True)


def _reader_worker(path: str, secs: float, out) -> None:
    """Parse the file as fast as possible; report any torn read."""
    deadline = time.time() + secs
    torn = 0
    reads = 0
    while time.time() < deadline:
        try:
            with open(path) as f:
                text = f.read()
            if text:
                json.loads(text)
                reads += 1
        except FileNotFoundError:
            continue
        except ValueError:
            torn += 1
    out.put((reads, torn))


def _run(fn, args_per_worker) -> None:
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=fn, args=a) for a in args_per_worker]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    for p in procs:
        assert p.exitcode == 0, f"worker died with exit {p.exitcode}"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A temp registry holding one entry, plus its file path."""
    path = str(tmp_path / "checkpoints.json")
    monkeypatch.setattr(checkpoints, "_POINTER_FILE", path)
    ckpt_id = checkpoints.register_checkpoint("sft", "tinker://x", label="x")
    return path, ckpt_id


# --------------------------------------------------------------------------- #
# The campaign document
# --------------------------------------------------------------------------- #
def test_campaign_doc_survives_concurrent_read_modify_write(tmp_path):
    path = str(tmp_path / "campaign.json")
    write_json_atomic(path, {"state": "in_progress"})

    _run(_campaign_worker, [(path, w, UPDATES) for w in range(WORKERS)])

    doc = read_json_lenient(path)
    assert doc["state"] == "in_progress", "a pre-existing field was dropped"
    for w in range(WORKERS):
        for i in range(UPDATES):
            assert doc[f"w{w}_{i}"] == w * 1000 + i, "lost update"
    assert len(doc) == WORKERS * UPDATES + 1


def test_no_reader_ever_sees_a_torn_campaign_doc(tmp_path):
    path = str(tmp_path / "campaign.json")
    write_json_atomic(path, {"state": "in_progress"})
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    reader = ctx.Process(target=_reader_worker, args=(path, 4.0, q))
    reader.start()
    _run(_campaign_worker, [(path, w, UPDATES) for w in range(WORKERS)])
    reader.join(30)
    reads, torn = q.get(timeout=10)
    assert reads > 0, "the reader never managed a read -- test is vacuous"
    assert torn == 0, f"{torn} torn reads out of {reads + torn}"


def test_no_shared_tmp_file_is_left_behind(tmp_path):
    """The old ``path + '.tmp'`` name is what made concurrent writers race."""
    path = str(tmp_path / "campaign.json")
    write_json_atomic(path, {})
    _run(_campaign_worker, [(path, w, 10) for w in range(WORKERS)])
    leftovers = [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]
    assert not leftovers, f"stale temp files: {leftovers}"
    assert not os.path.exists(path + ".corrupt")


# --------------------------------------------------------------------------- #
# The checkpoint registry
# --------------------------------------------------------------------------- #
def test_registry_metric_merges_never_lose_an_update(registry):
    path, ckpt_id = registry
    _run(_registry_worker, [(path, ckpt_id, w, UPDATES) for w in range(WORKERS)])

    metrics = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    missing = [f"w{w}_{i}" for w in range(WORKERS) for i in range(UPDATES)
               if f"w{w}_{i}" not in metrics]
    assert not missing, f"{len(missing)} lost metric updates, e.g. {missing[:5]}"


def test_annotate_with_merge_is_safe_under_concurrency(registry):
    """The lanes' own path: label + one metrics key, in one locked cycle."""
    path, ckpt_id = registry
    _run(_annotate_worker, [(path, ckpt_id, w, UPDATES) for w in range(WORKERS)])

    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    metrics = entry.get("metrics") or {}
    missing = [f"w{w}_{i}" for w in range(WORKERS) for i in range(UPDATES)
               if f"w{w}_{i}" not in metrics]
    assert not missing, f"{len(missing)} lost annotations, e.g. {missing[:5]}"
    assert entry.get("label"), "the label write was lost entirely"


def test_annotate_without_merge_still_replaces(registry):
    """The default stays 'replace' -- callers must opt in to merging."""
    path, ckpt_id = registry
    checkpoints.merge_metrics(ckpt_id, {"a": 1})
    checkpoints.annotate_checkpoint(ckpt_id, metrics={"b": 2})
    assert (checkpoints.get_checkpoint(ckpt_id)["metrics"]) == {"b": 2}
    checkpoints.annotate_checkpoint(ckpt_id, metrics={"c": 3}, merge=True)
    assert (checkpoints.get_checkpoint(ckpt_id)["metrics"]) == {"b": 2, "c": 3}


def test_registry_stays_parseable_while_writers_hammer_it(registry):
    path, ckpt_id = registry
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    reader = ctx.Process(target=_reader_worker, args=(path, 4.0, q))
    reader.start()
    _run(_registry_worker, [(path, ckpt_id, w, UPDATES) for w in range(WORKERS)])
    reader.join(30)
    reads, torn = q.get(timeout=10)
    assert reads > 0
    assert torn == 0, f"{torn} torn registry reads out of {reads + torn}"


# --------------------------------------------------------------------------- #
# The helper's own contract
# --------------------------------------------------------------------------- #
def test_update_json_atomic_returns_the_published_doc(tmp_path):
    path = str(tmp_path / "d.json")
    out = update_json_atomic(path, lambda d: {**d, "x": 1})
    assert out == {"x": 1} == read_json_lenient(path)
    out = update_json_atomic(path, lambda d: d.update({"y": 2}))  # in-place
    assert out == {"x": 1, "y": 2} == read_json_lenient(path)


def test_update_json_atomic_refuses_a_non_object(tmp_path):
    from chess_trainer.pointer_file import PointerFileWriteError
    path = str(tmp_path / "d.json")
    with pytest.raises(PointerFileWriteError):
        update_json_atomic(path, lambda d: [1, 2, 3])
