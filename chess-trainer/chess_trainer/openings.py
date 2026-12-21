"""ECO opening catalog: download, cache, and classify games by opening.

Task #326 needs two things no module here provided before:

* a **classifier** ("which named opening did this game play?") for the
  opening-diversity metric -- distinct openings across N self-play games, and
* **broad ECO coverage accounting** for the openings training slice.

Source is the lichess-org/chess-openings catalog (CC0, ~3,500 named lines
across all five ECO volumes), fetched once and cached under
``artifacts/cache/eco_openings.tsv``. Classification is longest-UCI-prefix
match: play through the game's moves and remember the deepest position that
is a book line. Prefix (not transposition-aware EPD) matching is deliberate:
the diversity metric compares *lines actually played from move one*, which is
exactly what a prefix expresses, and it keeps the catalog a dict of tuples.
"""

from __future__ import annotations

import io
import os
import urllib.request

import chess
import chess.pgn

_ECO_URLS = [
    f"https://raw.githubusercontent.com/lichess-org/chess-openings/master/{v}.tsv"
    for v in "abcde"
]
_CACHE = os.path.join("chess-trainer", "artifacts", "cache", "eco_openings.tsv")

# uci-move tuple -> (eco, name). Populated lazily by load_catalog().
_BOOK: dict[tuple[str, ...], tuple[str, str]] | None = None


def _cache_path() -> str:
    return os.environ.get("ECO_CATALOG_PATH", _CACHE)


def _download() -> str:
    path = _cache_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as out:
        for url in _ECO_URLS:
            with urllib.request.urlopen(url, timeout=60) as r:
                text = r.read().decode("utf-8")
            for line in text.splitlines():
                if not line or line.startswith("eco\t"):
                    continue
                out.write(line + "\n")
    os.replace(tmp, path)
    return path


def _san_line_to_uci(pgn_moves: str) -> tuple[str, ...] | None:
    game = chess.pgn.read_game(io.StringIO(pgn_moves))
    if game is None:
        return None
    return tuple(m.uci() for m in game.mainline_moves()) or None


def load_catalog() -> dict[tuple[str, ...], tuple[str, str]]:
    """The full book as {uci-move tuple: (eco, name)}; downloads on first use."""
    global _BOOK
    if _BOOK is not None:
        return _BOOK
    path = _cache_path()
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        _download()
    book: dict[tuple[str, ...], tuple[str, str]] = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            eco, name, pgn_moves = parts[0], parts[1], parts[2]
            ucis = _san_line_to_uci(pgn_moves)
            if ucis:
                book[ucis] = (eco, name)
    if len(book) < 3000:
        raise RuntimeError(
            f"ECO catalog parsed only {len(book)} lines from {path} -- "
            "download looks truncated; delete the cache and retry."
        )
    _BOOK = book
    return book


def max_book_plies() -> int:
    return max(len(k) for k in load_catalog())


def classify(uci_moves: list[str] | tuple[str, ...]) -> tuple[str, str] | None:
    """(eco, name) of the deepest book line this game's moves prefix-match,
    or None if even the first move is out of book (never true for legal
    chess: all 20 first moves are catalogued -- but stay defensive)."""
    book = load_catalog()
    best: tuple[str, str] | None = None
    for depth in range(1, min(len(uci_moves), max_book_plies()) + 1):
        hit = book.get(tuple(uci_moves[:depth]))
        if hit is not None:
            best = hit
    return best
