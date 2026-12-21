"""Regression tests for crash-safe pointer-file reads/writes.

The historical failure: a shorter rewrite over a longer checkpoints.json left
trailing "extra data" after the valid JSON document, and every pointer read
then crashed with JSONDecodeError -- right after a ~19h training run.
"""

import json
import os

import pytest

from chess_trainer.pointer_file import (
    append_marked_text_once,
    read_json_lenient,
    write_json_atomic,
)


def test_read_missing_file_returns_empty(tmp_path):
    assert read_json_lenient(str(tmp_path / "nope.json")) == {}


def test_read_clean_file(tmp_path):
    p = tmp_path / "ok.json"
    p.write_text(json.dumps({"sft": "tinker://a"}))
    assert read_json_lenient(str(p)) == {"sft": "tinker://a"}


def test_recovers_valid_prefix_with_trailing_garbage(tmp_path, capsys):
    """The exact corruption from the 1M value-lane run: short-over-long write."""
    long_doc = json.dumps({"sft": "tinker://old", "registry": {"checkpoints": [], "default": None}}, indent=2)
    short_doc = json.dumps({"sft": "tinker://new"}, indent=2)
    # Simulate a non-truncating rewrite: short content over a longer file.
    corrupted = short_doc + long_doc[len(short_doc):]
    p = tmp_path / "checkpoints.json"
    p.write_text(corrupted)
    with pytest.raises(json.JSONDecodeError):
        json.loads(corrupted)  # prove the fixture is genuinely corrupt
    assert read_json_lenient(str(p)) == {"sft": "tinker://new"}
    assert "trailing garbage" in capsys.readouterr().err


def test_totally_unparseable_file_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("not json at all")
    with pytest.raises(json.JSONDecodeError):
        read_json_lenient(str(p))


def test_non_dict_prefix_raises(tmp_path):
    p = tmp_path / "list.json"
    p.write_text("[1, 2]garbage")
    with pytest.raises(ValueError):
        read_json_lenient(str(p))


def test_atomic_write_truncates_previous_longer_content(tmp_path):
    p = tmp_path / "f.json"
    write_json_atomic(str(p), {"a": "x" * 500})
    write_json_atomic(str(p), {"a": 1})
    # A non-truncating write would leave trailing bytes; plain load must work.
    with open(p) as f:
        assert json.load(f) == {"a": 1}
    assert [n for n in os.listdir(tmp_path)] == ["f.json"]  # no temp leftovers


def test_concurrent_writers_never_crash_and_leave_valid_json(tmp_path):
    """Two racing writers must not crash (shared-.tmp-name FileNotFoundError)."""
    import threading

    p = str(tmp_path / "race.json")
    errors = []

    def writer(i):
        try:
            for n in range(200):
                write_json_atomic(p, {"writer": i, "n": n})
        except BaseException as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    with open(p) as f:
        data = json.load(f)  # final file is one valid, complete document
    assert set(data) == {"writer", "n"}
    assert [n for n in os.listdir(tmp_path)] == ["race.json"]  # no temp leftovers


def test_append_marked_text_once_is_idempotent(tmp_path):
    path = tmp_path / "notes.md"

    append_marked_text_once(str(path), "chunk-2", "first\n")
    append_marked_text_once(str(path), "chunk-2", "duplicate\n")

    text = path.read_text()
    assert text.count("<!-- chunk-2 -->") == 1
    assert text.endswith("first\n")
    assert "duplicate" not in text


def test_checkpoints_module_survives_corrupted_file(tmp_path, monkeypatch, capsys):
    """End-to-end: load_pointer + save_pointer on a corrupted checkpoints.json."""
    from chess_trainer import checkpoints

    p = tmp_path / "checkpoints.json"
    doc = json.dumps({"rl_sampler": "tinker://good"}, indent=2)
    p.write_text(doc + '  }\n"leftover": "junk"}')
    monkeypatch.setattr(checkpoints, "_POINTER_FILE", str(p))

    assert checkpoints.load_pointer("rl_sampler") == "tinker://good"
    checkpoints.save_pointer("sft", "tinker://new")
    # After a save, the file is clean, atomic JSON again.
    with open(p) as f:
        data = json.load(f)
    assert data["rl_sampler"] == "tinker://good"
    assert data["sft"] == "tinker://new"


def test_dataset_registry_survives_corrupted_file(tmp_path, monkeypatch):
    from chess_trainer import dataset_registry

    p = tmp_path / "datasets.json"
    doc = json.dumps({"slice1": {"key": "k", "rows": 5}}, indent=2)
    p.write_text(doc + "TRAILING")
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(p))

    assert dataset_registry.get_entry("slice1") == {"key": "k", "rows": 5}
