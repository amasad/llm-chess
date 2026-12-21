"""
commentary_games_index.py -- the ground-truth games index for video alignment
=============================================================================

The video-transcript lane turns spoken move announcements ("knight takes e5")
into training rows by aligning them against the *actual* move list of the game
being discussed. That only works when the game is in the index. The last pass
lost 371 of 622 videos to ``no_game_match`` because the index held ~20.7k
games -- mostly Lichess studies and broadcast rounds, i.e. exactly the games
that YouTube analysis channels do *not* cover.

This module rebuilds that index at a completely different scale, backed by
SQLite instead of a single in-memory JSON blob:

* the whole published run of The Week In Chess (~740 weekly issues, millions
  of tournament games with real player names -- unannotated, which is why the
  structured lane ignores them and the video lane loves them),
* every annotated archive the structured lane pulls (they have named players
  too),
* the Lichess study crawl and broadcast rounds the previous index used.

Why SQLite: at a few million games the old ``games_index.json`` would be a
multi-GB document that has to be fully resident to answer one lookup. A pair
-> games table with an index on the pair keeps lookups O(1), keeps memory
bounded to the set of player-pair keys, and makes the build restartable.

``GamesIndex`` is a drop-in for the ``dict[str, list[dict]]`` the video
harvest used: ``key in idx``, ``idx[key]``, ``for key in idx``, ``len(idx)``.
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import re
import sqlite3
import time
import zlib

import chess.pgn

ART = "chess-trainer/artifacts"
DIR = f"{ART}/video_harvest"
DB_PATH = f"{DIR}/games_index.sqlite"

MIN_PLIES = 16          # unchanged from the original index
# Games kept per player pair. This was 8 when the index was an in-memory dict
# and the cap was really a memory bound; the store is on disk now, and the
# video lane can only align a video if the *specific* game being discussed is
# present, so a deeper cap directly buys match rate.
MAX_PER_PAIR = int(os.environ.get("INDEX_MAX_PER_PAIR", "24"))
PROCS = int(os.environ.get("INDEX_PROCS", str(max(1, (os.cpu_count() or 2) - 1))))

_STOP_SURNAMES = {"chess", "game", "games", "analysis", "grandmaster", "the",
                  "and", "with", "master", "world", "championship"}


def surname(name: str) -> str | None:
    """Lowercase surname from a PGN player tag, or None if unusable.

    Unchanged from the original video-lane implementation; it lives here so
    the index builder and the title matcher cannot drift apart.
    """
    raw = name or ""
    # Test for the comma BEFORE substituting it away. The original did this in
    # the wrong order, so the comma branch was dead code and every
    # "Surname,Initial" tag resolved to the initial (or to None, when the
    # initial was too short) -- which is how most of a PGN archive gets keyed
    # on first names.
    comma = "," in raw
    name = re.sub(r"[,.]", " ", raw).strip()
    if not name or name in ("?", "Unknown", "White", "Black"):
        return None
    parts = [p for p in name.split() if p.isalpha()]
    if not parts:
        return None
    if comma:
        # "Cuenca Jimenez,J" -> the surname is everything before the comma, and
        # multi-word surnames are common; take its last word.
        head = [p for p in re.sub(r"[.]", " ", raw.split(",", 1)[0]).split()
                if p.isalpha()]
        cand = head[-1] if head else parts[0]
    else:
        cand = parts[-1]
    cand = cand.lower()
    if len(cand) < 4 or cand in _STOP_SURNAMES:
        return None
    return cand


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def game_record(game) -> tuple[str, str, str] | None:
    """(pair_key, event, space-joined UCI mainline) or None if unusable."""
    h = game.headers
    if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
        return None
    w, b = surname(h.get("White", "")), surname(h.get("Black", ""))
    if not w or not b or w == b:
        return None
    try:
        board = game.board()
    except ValueError:
        return None
    ucis = []
    node = game
    while node.variations:
        node = node.variation(0)
        mv = node.move
        if mv is None or mv not in board.legal_moves:
            return None
        ucis.append(mv.uci())
        board.push(mv)
    if len(ucis) < MIN_PLIES:
        return None
    return "|".join(sorted((w, b))), h.get("Event", ""), " ".join(ucis)


def _records_from_pgn_file(path: str) -> list[tuple[str, str, str]]:
    out = []
    try:
        fh = open(path, errors="replace")
    except OSError:
        return out
    with fh:
        while True:
            try:
                game = chess.pgn.read_game(fh)
            except Exception:
                continue
            if game is None:
                break
            rec = game_record(game)
            if rec:
                out.append(rec)
    return out


def _records_from_blob(text: str) -> list[tuple[str, str, str]]:
    out = []
    stream = io.StringIO(text)
    while True:
        try:
            game = chess.pgn.read_game(stream)
        except Exception:
            break
        if game is None:
            break
        rec = game_record(game)
        if rec:
            out.append(rec)
    return out


def _worker_file(arg):
    src, path = arg
    return src, _records_from_pgn_file(path)


def _worker_blobs(arg):
    src, blobs = arg
    out = []
    for text in blobs:
        out.extend(_records_from_blob(text))
    return src, out


def materialize_blobs(src: str, texts, out_dir: str,
                      chunk_bytes: int = 48 << 20) -> list[str]:
    """Spill an iterator of PGN text blobs into chunked PGN files.

    The crawl/broadcast/ChessGPT logs are jsonl-of-PGN and can be several GB;
    holding them as a list of strings to hand to a worker pool is how a build
    gets OOM-killed. Writing them out once turns them into ordinary file
    sources, which the pool already handles in bounded memory and which the
    ``_files`` resume set already skips on a restart.
    """
    os.makedirs(out_dir, exist_ok=True)
    existing = sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                      if f.startswith(f"{src}_") and f.endswith(".pgn"))
    if existing:
        return existing
    paths, idx, size = [], 0, 0
    fh = None
    try:
        for text in texts:
            if fh is None:
                p = os.path.join(out_dir, f"{src}_{idx:04d}.pgn")
                fh = open(p, "w")
                paths.append(p)
                size = 0
            fh.write(text.rstrip() + "\n\n")
            size += len(text) + 2
            if size >= chunk_bytes:
                fh.close()
                fh = None
                idx += 1
    finally:
        if fh is not None:
            fh.close()
    return paths


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #
def _connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("""CREATE TABLE IF NOT EXISTS games(
        pair TEXT NOT NULL, event TEXT, ucis TEXT NOT NULL, h INTEGER NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)""")
    con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS games_uniq
                   ON games(pair, h)""")
    return con


class GamesIndex:
    """Drop-in replacement for the old ``dict[pair] -> [ {event, ucis} ]``."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.con = _connect(db_path)
        self._pairs: set[str] = {r[0] for r in
                                 self.con.execute("SELECT DISTINCT pair FROM games")}
        self.n_games = self.con.execute("SELECT COUNT(*) FROM games").fetchone()[0]

    # dict protocol -------------------------------------------------------
    def __contains__(self, key: str) -> bool:
        return key in self._pairs

    def __iter__(self):
        return iter(self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, key: str) -> list[dict]:
        rows = self.con.execute(
            "SELECT event, ucis FROM games WHERE pair = ?", (key,)).fetchall()
        return [{"event": e, "ucis": u.split()} for e, u in rows]

    def get(self, key: str, default=None):
        return self[key] if key in self._pairs else default

    # extras ---------------------------------------------------------------
    def surnames(self) -> set[str]:
        out: set[str] = set()
        for k in self._pairs:
            out.update(k.split("|"))
        return out

    def top_pairs(self, n: int = 40) -> list[str]:
        """Pairs most likely to have been discussed on video.

        NOT "pairs with the most games": ``MAX_PER_PAIR`` caps every pair at
        the same small number, so a count ranking ties ~600k pairs and returns
        whatever the scan order happens to be (alphabetically-first obscure
        club players). These pairs seed the video lane's search queries, so
        that ranking is worse than useless.

        Rank by how prolific the two players are across the whole index
        instead: a surname that appears in thousands of games is a player
        people make videos about.
        """
        freq: dict[str, int] = {}
        pairs: list[tuple[str, str, str]] = []
        for (pair,) in self.con.execute("SELECT DISTINCT pair FROM games"):
            a, _, b = pair.partition("|")
            if not a or not b:
                continue
            freq[a] = freq.get(a, 0) + 1
            freq[b] = freq.get(b, 0) + 1
            pairs.append((pair, a, b))
        pairs.sort(key=lambda t: -(freq[t[1]] + freq[t[2]]))
        return [t[0] for t in pairs[:n]]

    def source_counts(self) -> dict:
        row = self.con.execute("SELECT v FROM meta WHERE k='sources'").fetchone()
        return json.loads(row[0]) if row else {}

    def close(self) -> None:
        self.con.close()


# --------------------------------------------------------------------------- #
# building
# --------------------------------------------------------------------------- #
class _Writer:
    """Buffered, cap-enforcing writer into the games table."""

    def __init__(self, con: sqlite3.Connection):
        self.con = con
        self.counts: dict[str, int] = {}
        for pair, c in con.execute("SELECT pair, COUNT(*) FROM games GROUP BY pair"):
            self.counts[pair] = c
        self.buf: list[tuple] = []
        self.added = 0

    def add(self, pair: str, event: str, ucis: str) -> bool:
        if self.counts.get(pair, 0) >= MAX_PER_PAIR:
            return False
        # A STABLE hash: Python's str hash is salted per process, so using it
        # here would let a resumed build re-insert games it already has.
        self.buf.append((pair, event[:120], ucis, zlib.crc32(ucis.encode())))
        self.counts[pair] = self.counts.get(pair, 0) + 1
        self.added += 1
        if len(self.buf) >= 20000:
            self.flush()
        return True

    def flush(self) -> None:
        if not self.buf:
            return
        self.con.executemany(
            "INSERT OR IGNORE INTO games(pair, event, ucis, h) VALUES (?,?,?,?)",
            self.buf)
        self.con.commit()
        self.buf.clear()


def build(file_sources: dict[str, list[str]],
          blob_sources: dict[str, list[str]] | None = None,
          db_path: str = DB_PATH, funnel=None, rebuild: bool = False) -> dict:
    """Build/extend the SQLite games index. Returns per-source game counts.

    ``file_sources``  {source: [pgn file paths]}
    ``blob_sources``  {source: [raw PGN text blobs]} (crawl / broadcast logs)
    """
    if rebuild and os.path.exists(db_path):
        os.remove(db_path)
    con = _connect(db_path)
    writer = _Writer(con)
    try:
        prev = json.loads(
            con.execute("SELECT v FROM meta WHERE k='sources'").fetchone()[0])
    except (TypeError, json.JSONDecodeError):
        prev = {}
    done_files = set(prev.get("_files", []))
    counts: dict[str, int] = {k: v for k, v in prev.items() if not k.startswith("_")}

    t0 = time.time()
    jobs = [(src, p) for src, paths in file_sources.items() for p in paths
            if p not in done_files]
    if jobs:
        print(f"[index] parsing {len(jobs):,} PGN files on {PROCS} procs ...",
              flush=True)
        with mp.Pool(PROCS) as pool:
            for i, (src, recs) in enumerate(
                    pool.imap_unordered(_worker_file, jobs, chunksize=1)):
                for pair, event, ucis in recs:
                    if writer.add(pair, event, ucis):
                        counts[src] = counts.get(src, 0) + 1
                        if funnel:
                            funnel.bump("index_games", src=src)
                if (i + 1) % 25 == 0:
                    writer.flush()
                    print(f"  ... {i + 1:,}/{len(jobs):,} files, "
                          f"{writer.added:,} games added "
                          f"({time.time() - t0:.0f}s)", flush=True)
        done_files.update(p for _, p in jobs)

    for src, blobs in (blob_sources or {}).items():
        if not blobs:
            continue
        print(f"[index] {src}: {len(blobs):,} PGN blobs ...", flush=True)
        chunks = [(src, blobs[i:i + 200]) for i in range(0, len(blobs), 200)]
        with mp.Pool(PROCS) as pool:
            for _, recs in pool.imap_unordered(_worker_blobs, chunks, chunksize=1):
                for pair, event, ucis in recs:
                    if writer.add(pair, event, ucis):
                        counts[src] = counts.get(src, 0) + 1
                        if funnel:
                            funnel.bump("index_games", src=src)
        writer.flush()

    writer.flush()
    meta = dict(counts)
    meta["_files"] = sorted(done_files)
    con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('sources', ?)",
                (json.dumps(meta),))
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    pairs = con.execute("SELECT COUNT(DISTINCT pair) FROM games").fetchone()[0]
    con.close()
    print(f"[index] {total:,} games, {pairs:,} player pairs "
          f"({writer.added:,} new this pass, {time.time() - t0:.0f}s)")
    for src, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {src:<32} {n:>10,}")
    return counts
