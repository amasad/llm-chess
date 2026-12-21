"""
commentary_archives.py -- large annotated-PGN archive acquisition (task #482)
============================================================================

The structured commentary lane was *source*-limited, not gate-limited: every
version through v8 was mined from exactly two shards of one Hugging Face
subset plus the Lichess study/broadcast crawl, and that subset is genuinely
consumed. This module is the acquisition layer that widens the source list.

Two kinds of archive, because one acquisition feeds both live lanes:

* ``kind="annotated"`` -- PGN with human comments attached to plies. These are
  new *structured commentary* supply (the v9 slice).
* ``kind="index"``     -- PGN with no comments but real player names. These are
  new *games-index* supply, which is what the video-transcript lane aligns
  spoken move announcements against. The last video pass lost 371 of 622
  videos to ``no_game_match`` because the index held only ~20.7k games.

Every source carries provenance (url, kind, a note on what it is) so the
per-source yield table can say which archive actually paid, and so a rebuild
is reproducible. This is a non-commercial hobby project, so source selection
is not licence-restricted; provenance is recorded for reproducibility and
accounting, not for compliance.

Sources
-------
``chessgpt_annotated``  the two shards every earlier version used (baseline)
``chessclip_*``         four untouched sub-collections inside the *sibling*
                        ``chessclip_data/annotated_pgn`` tarball of the same
                        HF repo: gameknot (amateur annotated correspondence
                        games), a 2023 Lichess study dump, Path to Chess
                        Mastery, and pgnlib.
``twic``                The Week In Chess weekly archives -- ~740 issues of
                        tournament games, no comments, ~4M games. Pure games
                        index, and by far the cheapest way to make the video
                        lane hit.

Usage::

    python -m chess_trainer.commentary_archives            # fetch + measure
    ARCHIVE_SOURCES=chessclip_gameknot python -m ...       # one source
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

import chess.pgn

from chess_trainer import commentary_cot_pipeline as P
from chess_trainer import harvest_stop
from chess_trainer.commentary_funnel import Funnel

ART = "chess-trainer/artifacts"
ARCHIVE_DIR = f"{ART}/annotated_archives"
TWIC_DIR = f"{ARCHIVE_DIR}/twic"
CANDIDATES_PATH = f"{ARCHIVE_DIR}/archive_candidates.jsonl"
FUNNEL_PATH = f"{ART}/commentary_funnel_archives.json"
SOURCES_PATH = f"{ARCHIVE_DIR}/sources.json"

HF_BASE = ("https://huggingface.co/datasets/Waterhorse/chess_data/resolve/main/")
CHESSCLIP_URL = HF_BASE + "chessclip_data/annotated_pgn/annotated_pgn_free.tar.gz"
TWIC_INDEX = "https://theweekinchess.com/twic"
TWIC_ZIP = "https://theweekinchess.com/zips/twic%dg.zip"

# How many TWIC issues to pull (newest first). ~4.5k games per issue on
# average, so the default covers the whole published archive.
TWIC_MAX = int(os.environ.get("TWIC_MAX_ISSUES", "800"))
TWIC_MISSES_STOP = int(os.environ.get("TWIC_MISSES_STOP", "25"))

# Per-source provenance. ``kind`` decides which lane the source feeds.
SOURCE_META = {
    "chessgpt_annotated": {
        "kind": "annotated",
        "url": HF_BASE + "chessgpt_data/annotated_pgn/",
        "note": "the two shards every slice version through v8 was mined from",
    },
    "chessclip_gameknot": {
        "kind": "annotated",
        "url": CHESSCLIP_URL,
        "note": "gameknot.com annotated correspondence games (amateur prose)",
    },
    "chessclip_lichess_studies": {
        "kind": "annotated",
        "url": CHESSCLIP_URL,
        "note": "2023 snapshot of public Lichess studies (one large PGN)",
    },
    "chessclip_pathtochessmastery": {
        "kind": "annotated",
        "url": CHESSCLIP_URL,
        "note": "pathtochessmastery.blogspot.com annotated games",
    },
    "chessclip_pgnlib": {
        "kind": "annotated",
        "url": CHESSCLIP_URL,
        "note": "pgnlib annotated tournament collections",
    },
    "twic": {
        "kind": "index",
        "url": TWIC_ZIP % 0,
        "note": "The Week In Chess weekly archives -- unannotated, games index only",
    },
    "lichess_crawl": {
        "kind": "annotated",
        "url": "https://lichess.org/api/study/by/<user>/export.pgn",
        "note": "continued study + broadcast crawl (commentary_cot_v3 lane)",
    },
}


# --------------------------------------------------------------------------- #
# download helpers
# --------------------------------------------------------------------------- #
def _download(url: str, path: str, timeout: int = 300,
              min_bytes: int = 1024) -> bool:
    """Resumable-by-existence download; True when the file is ready."""
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        return True
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "chess-trainer/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"  ! {url}: {type(e).__name__} {e}")
        return False
    if os.path.getsize(tmp) < min_bytes:
        os.remove(tmp)
        return False
    os.replace(tmp, path)
    return True


def ensure_chessclip() -> dict[str, list[str]]:
    """Fetch + extract the chessclip annotated-PGN tarball.

    Returns ``{source_name: [pgn paths]}`` for its four sub-collections.
    """
    tar_path = f"{ARCHIVE_DIR}/chessclip_annotated_pgn_free.tar.gz"
    root = f"{ARCHIVE_DIR}/chessclip"
    if not os.path.isdir(root):
        if not _download(CHESSCLIP_URL, tar_path, min_bytes=1 << 20):
            print("  ! chessclip tarball unavailable")
            return {}
        print(f"  extracting {tar_path} ...")
        # Atomic extract (task #504): a crash mid-extract must not leave a
        # partial `root` that the isdir() guard above would treat as complete
        # forever -- the phase would then run with silently reduced supply.
        tmp_root = root + ".extracting"
        if os.path.isdir(tmp_root):
            shutil.rmtree(tmp_root)
        os.makedirs(tmp_root, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp_root, filter="data")
        os.replace(tmp_root, root)
    out: dict[str, list[str]] = {}
    for sub, name in (("gameknot", "chessclip_gameknot"),
                      ("lichess_studies", "chessclip_lichess_studies"),
                      ("pathtochessmastery", "chessclip_pathtochessmastery"),
                      ("pgnlib", "chessclip_pgnlib")):
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            continue
        paths = sorted(os.path.join(d, f) for f in os.listdir(d)
                       if f.lower().endswith(".pgn"))
        if paths:
            out[name] = paths
    return out


def _twic_issues() -> list[int]:
    """Issue numbers advertised on the TWIC index page, newest first."""
    try:
        req = urllib.request.Request(TWIC_INDEX,
                                     headers={"User-Agent": "chess-trainer/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            html = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"  ! TWIC index: {type(e).__name__} {e}")
        return []
    nums = sorted({int(m) for m in re.findall(r"twic(\d+)g\.zip", html)},
                  reverse=True)
    if not nums:
        return []
    # The index page lists a rolling window; everything below it is still
    # served, so walk down from the oldest advertised issue to 1.
    return nums + list(range(min(nums) - 1, 0, -1))


def ensure_twic(max_issues: int = TWIC_MAX) -> list[str]:
    """Fetch TWIC weekly zips (newest first) and return extracted PGN paths."""
    os.makedirs(TWIC_DIR, exist_ok=True)
    issues = _twic_issues()[:max_issues]
    paths, misses = [], 0
    for i, n in enumerate(issues):
        # Arm-file abort boundary (task #504): issues are per-file atomic.
        harvest_stop.check("twic downloads")
        pgn = os.path.join(TWIC_DIR, f"twic{n}.pgn")
        if os.path.exists(pgn) and os.path.getsize(pgn) > 10_000:
            paths.append(pgn)
            misses = 0
            continue
        zp = os.path.join(TWIC_DIR, f"twic{n}g.zip")
        if not _download(TWIC_ZIP % n, zp, timeout=120, min_bytes=10_000):
            misses += 1
            if misses >= TWIC_MISSES_STOP:
                print(f"  TWIC: {misses} consecutive misses at issue {n}; stopping")
                break
            continue
        misses = 0
        try:
            with zipfile.ZipFile(zp) as z:
                names = [m for m in z.namelist() if m.lower().endswith(".pgn")]
                if not names:
                    continue
                with z.open(names[0]) as src, open(pgn + ".tmp", "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
            os.replace(pgn + ".tmp", pgn)
            paths.append(pgn)
        except (zipfile.BadZipFile, OSError) as e:
            print(f"  ! twic{n}: {type(e).__name__} {e}")
        finally:
            if os.path.exists(zp):
                os.remove(zp)   # the .pgn is what we keep; zips are ~40% of it
        if (i + 1) % 50 == 0:
            print(f"  ... TWIC {i + 1}/{len(issues)} issues "
                  f"({sum(os.path.getsize(p) for p in paths) / 1e6:.0f} MB)",
                  flush=True)
    return sorted(paths)


# --------------------------------------------------------------------------- #
# iteration
# --------------------------------------------------------------------------- #
def iter_pgn_games(paths: list[str], src: str, funnel: Funnel | None = None,
                   limit: int | None = None):
    """Yield ``chess.pgn.Game`` objects from PGN files, counted into funnel."""
    n = 0
    for path in paths:
        try:
            fh = open(path, errors="replace")
        except OSError:
            continue
        with fh:
            while True:
                try:
                    game = chess.pgn.read_game(fh)
                except Exception:
                    if funnel:
                        funnel.bump("games_corrupt", src=src)
                    continue
                if game is None:
                    break
                if not game.headers.get("White") and not game.variations:
                    if funnel:
                        funnel.bump("games_corrupt", src=src)
                    continue
                if funnel:
                    funnel.bump("games_seen", src=src)
                yield game
                n += 1
                if limit and n >= limit:
                    return


def iter_jsonl_games(paths: list[str], src: str, funnel: Funnel | None = None):
    """Yield games from the ChessGPT ``{"text": "<pgn>"}`` shard format."""
    for path in paths:
        with open(path, errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if funnel:
                    funnel.bump("docs_seen", src=src)
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError):
                    if funnel:
                        funnel.bump("docs_empty", src=src)
                    continue
                try:
                    game = chess.pgn.read_game(io.StringIO(text))
                except Exception:
                    game = None
                if game is None:
                    if funnel:
                        funnel.bump("games_corrupt", src=src)
                    continue
                if funnel:
                    funnel.bump("games_seen", src=src)
                yield game


def annotated_sources(include_twic: bool = False) -> dict[str, list[str]]:
    """All annotated-PGN sources as ``{source: [paths]}`` (fetching as needed)."""
    out: dict[str, list[str]] = {}
    print("[archives] chessclip (HF sibling collection) ...")
    out.update(ensure_chessclip())
    if include_twic:
        print("[archives] TWIC weekly archives ...")
        tw = ensure_twic()
        if tw:
            out["twic"] = tw
    return out


# --------------------------------------------------------------------------- #
# candidate extraction
# --------------------------------------------------------------------------- #
def build_archive_candidates(sources: dict[str, list[str]] | None = None,
                             funnel: Funnel | None = None,
                             out_path: str = CANDIDATES_PATH) -> int:
    """Extract gated commentary candidates from every annotated archive.

    Dedups by FEN *within this run only*; deduplication against earlier slice
    versions happens in the v9 builder, which knows the full version chain.
    """
    if sources is None:
        sources = annotated_sources()
    funnel = funnel or Funnel("archives", FUNNEL_PATH)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    seen: set[str] = set()
    n = 0
    tmp = out_path + ".tmp"
    t0 = time.time()
    with open(tmp, "w") as out:
        for src, paths in sources.items():
            meta = SOURCE_META.get(src, {})
            if meta.get("kind") == "index":
                continue  # no comments; games-index duty only
            mb = sum(os.path.getsize(p) for p in paths) / 1e6
            funnel.note_source(src, kind=meta.get("kind", "annotated"),
                               url=meta.get("url", ""), note=meta.get("note", ""),
                               mb=round(mb, 1), files=len(paths))
            print(f"[archives] {src}: {len(paths)} file(s), {mb:.0f} MB", flush=True)
            games = (iter_jsonl_games(paths, src, funnel)
                     if src == "chessgpt_annotated"
                     else iter_pgn_games(paths, src, funnel))
            g = 0
            for game in games:
                g += 1
                if g % 20000 == 0:
                    print(f"  ... {src}: {g:,} games, {n:,} candidates "
                          f"({time.time() - t0:.0f}s)", flush=True)
                for fen, moves, move, ply, comment in P.iter_game_candidates(
                        game, funnel=funnel, src=src):
                    if fen in seen:
                        funnel.bump("dedup_within_run", src=src)
                        continue
                    seen.add(fen)
                    funnel.bump("unique_candidates", src=src)
                    out.write(json.dumps({
                        "fen": fen, "moves": moves, "move": move,
                        "ply": ply, "comment": comment, "src": src,
                    }) + "\n")
                    n += 1
            print(f"[archives] {src}: {g:,} games -> "
                  f"{funnel.get('unique_candidates', src):,} unique candidates",
                  flush=True)
            funnel.save()
    os.replace(tmp, out_path)
    funnel.save()
    print(f"[archives] {n:,} unique-FEN candidates -> {out_path}")
    print(funnel.render("annotated archives"))
    return n


def main() -> None:
    only = os.environ.get("ARCHIVE_SOURCES", "").strip()
    srcs = annotated_sources(include_twic=os.environ.get("ARCHIVE_TWIC", "0") == "1")
    if only:
        want = {s.strip() for s in only.split(",") if s.strip()}
        srcs = {k: v for k, v in srcs.items() if k in want}
    with open(SOURCES_PATH, "w") as f:
        json.dump({k: {**SOURCE_META.get(k, {}), "files": len(v),
                       "mb": round(sum(os.path.getsize(p) for p in v) / 1e6, 1)}
                   for k, v in srcs.items()}, f, indent=2)
    build_archive_candidates(srcs)


if __name__ == "__main__":
    main()
