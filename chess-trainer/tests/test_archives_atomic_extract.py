"""Chessclip tarball extraction must be atomic (task #504).

``ensure_chessclip`` guards its work with ``os.path.isdir(root)``: before the
fix, a crash mid-extract left a partial ``root`` that the guard treated as
complete forever after, silently shrinking the phase's supply on every later
run. Extraction now lands in a temp dir that is atomically renamed into
place, so ``root`` either does not exist or is complete.
"""

from __future__ import annotations

import io
import os
import tarfile

import pytest

from chess_trainer import commentary_archives as A

_PGN = """[Event "t"]
[Site "?"]
[Date "2020.01.01"]
[Round "1"]
[White "A"]
[Black "B"]
[Result "*"]

1. e4 {a fine first move} e5 *
"""


@pytest.fixture
def archive_dir(tmp_path, monkeypatch):
    d = tmp_path / "archives"
    d.mkdir()
    monkeypatch.setattr(A, "ARCHIVE_DIR", str(d))
    # A tarball already on disk and over the 1 MiB size gate, so
    # ensure_chessclip never touches the network.
    tar_path = d / "chessclip_annotated_pgn_free.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        data = _PGN.encode()
        info = tarfile.TarInfo("gameknot/x.pgn")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
        pad = os.urandom(2 << 20)  # incompressible padding past the gate
        info = tarfile.TarInfo("padding/pad.bin")
        info.size = len(pad)
        tf.addfile(info, io.BytesIO(pad))
    assert tar_path.stat().st_size >= (1 << 20)
    return d


def test_crash_mid_extract_leaves_no_partial_root(archive_dir, monkeypatch):
    root = archive_dir / "chessclip"
    real_open = tarfile.open

    class _Dying:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._tf = self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def extractall(self, path, filter=None):
            # Write one member, then die -- the classic partial extract.
            os.makedirs(os.path.join(path, "gameknot"), exist_ok=True)
            with open(os.path.join(path, "gameknot", "x.pgn"), "w") as f:
                f.write("[Event \"partial\"]\n")
            raise RuntimeError("container reaped mid-extract")

    monkeypatch.setattr(A.tarfile, "open",
                        lambda *a, **kw: _Dying(real_open(*a, **kw)))
    with pytest.raises(RuntimeError):
        A.ensure_chessclip()
    assert not root.is_dir(), \
        "a partial extract must never appear at the final root path"

    # The retry (real tarfile back in place) completes and is usable, even
    # with the stale temp dir still lying around from the crash.
    monkeypatch.setattr(A.tarfile, "open", real_open)
    out = A.ensure_chessclip()
    assert root.is_dir()
    assert not (archive_dir / "chessclip.extracting").exists()
    assert "chessclip_gameknot" in out
    assert out["chessclip_gameknot"] == [str(root / "gameknot" / "x.pgn")]


def test_complete_root_short_circuits(archive_dir, monkeypatch):
    out1 = A.ensure_chessclip()
    assert "chessclip_gameknot" in out1

    def _boom(*a, **kw):
        raise AssertionError("re-extracted a complete root")

    monkeypatch.setattr(A.tarfile, "open", _boom)
    out2 = A.ensure_chessclip()
    assert out2 == out1
