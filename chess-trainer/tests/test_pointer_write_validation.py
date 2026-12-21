"""A torn pointer-file write must never reach the git-tracked file.

``datasets.json`` was found committed with invalid JSON (a stray brace and a
missing comma between entries). Writes are now gated on the bytes parsing
back, and an unparseable file on disk fails loudly instead of being read as
empty (which would drop every entry on the next write).
"""

import json

import pytest

from chess_trainer import dataset_registry
from chess_trainer.pointer_file import (
    PointerFileWriteError,
    read_json_lenient,
    write_json_atomic,
)


def test_write_verifies_bytes_and_leaves_the_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "datasets.json"
    write_json_atomic(str(p), {"good": {"rows": 1}})

    # Simulate a filesystem that writes a truncated document (short write,
    # full disk): the temp file ends up torn mid-object.
    import os as _os

    real_fdopen = _os.fdopen

    class _Truncating:
        def __init__(self, f):
            self._f = f

        def write(self, s):
            return self._f.write(s[: len(s) // 2])

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._f.__exit__(*exc)

    monkeypatch.setattr(
        "chess_trainer.pointer_file.os.fdopen",
        lambda fd, mode: _Truncating(real_fdopen(fd, mode)),
    )
    with pytest.raises(PointerFileWriteError):
        write_json_atomic(str(p), {"good": {"rows": 1}, "new": {"rows": 2}})
    monkeypatch.undo()

    # The previous, valid document is untouched and no temp file is left.
    assert json.loads(p.read_text()) == {"good": {"rows": 1}}
    assert [f.name for f in tmp_path.iterdir()] == ["datasets.json"]


def test_unparseable_registry_raises_instead_of_dropping_entries(tmp_path, monkeypatch):
    """The exact corruption seen in git: a stray brace mid-document."""
    p = tmp_path / "datasets.json"
    good = json.dumps({"a": {"rows": 1}, "b": {"rows": 2}}, indent=2)
    torn = good.replace('"b": {', '}\n  "b": {')
    p.write_text(torn)
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(p))

    with pytest.raises(json.JSONDecodeError):
        dataset_registry.get_entry("a")
    # ... and the original bytes are preserved for the hand repair.
    assert (tmp_path / "datasets.json.corrupt").read_text() == torn


def test_prefix_recovery_keeps_a_copy_of_the_dropped_tail(tmp_path):
    p = tmp_path / "datasets.json"
    doc = json.dumps({"a": {"rows": 1}}, indent=2)
    p.write_text(doc + '\n{"b": {"rows": 2}}')

    assert read_json_lenient(str(p), label="datasets.json") == {"a": {"rows": 1}}
    backup = tmp_path / "datasets.json.corrupt"
    assert backup.exists() and '"b"' in backup.read_text()


def test_registry_round_trip_stays_parseable(tmp_path, monkeypatch):
    p = tmp_path / "datasets.json"
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(p))
    dataset_registry.record_blend("corpus_a", {"total_rows": 10,
                                               "fill_strategy": "repeat"})
    dataset_registry.record_blend("corpus_b", {"total_rows": 20,
                                               "fill_strategy": "shrink"})
    data = json.loads(p.read_text())  # strict parse: no salvage needed
    assert set(data) == {"blend:corpus_a", "blend:corpus_b"}
    assert data["blend:corpus_b"]["params"]["fill_strategy"] == "shrink"
