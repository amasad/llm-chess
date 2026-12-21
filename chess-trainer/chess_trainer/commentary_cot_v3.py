"""
commentary_cot_v3 -- crawl Lichess studies/broadcasts for fresh commentary
==========================================================================

Task #303. The HF ``Icannos/chess_studies`` snapshot (v2) netted only 2,272
new rows: it is a small, old crawl and ~49% of its positions were already
covered by ChessGPT. Lichess's *live* study/broadcast ecosystem is far larger
and keeps growing, and every public study is exportable as annotated PGN via
the Lichess API (study content is CC0). This module adds the missing
download/enumeration layer and reuses the additive-builder pattern from
``commentary_cot_v2`` unchanged:

* **Enumeration** (all public, no auth):
  - study listing pages ``/study/all/{hot,popular,newest}?page=N`` (HTML,
    ~44 pages x 16 studies per ordering),
  - topic listing pages ``/study/topic/<topic>/hot?page=N`` for every topic
    on ``/study/topics``,
  - author snowball: every ``[Annotator "lichess.org/@/user"]`` seen in a
    fetched study fans out to ``/api/study/by/{user}`` (their whole public
    study list),
  - official broadcasts via ``/api/broadcast`` (rounds export annotated PGN).
* **Rate limits**: strictly serial requests with a base delay, and a full
  60s+ back-off on HTTP 429, per Lichess API guidance.
* **Restart-proof crawl**: every fetched (or permanently failed) export is
  appended to a raw log keyed by id, so a workflow reboot resumes the crawl
  instead of re-downloading; grading resumes via the same append-only graded
  log the v2 builder used.
* **Gates**: identical to the base pipeline (imported, not copied) --
  comment quality filter, NAG gate, Stockfish ``cp_loss <= MAX_CP`` at
  ``COMMENTARY_DEPTH``, FEN dedup within the crawl AND against the v2 slice.

Output: ``commentary_cot_cp{MAX_CP}_v3`` = every row of the registered v2
slice + the new-source survivors, pushed to the dataset registry (Object
Storage + git-tracked datasets.json pointer). Overlap/keep-rate stats are
recorded both in the registry params and in
``artifacts/lichess_crawl/harvest_stats.json`` so we can tell when this
source is exhausted too.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_cot_v3

Env (all defaulted): COMMENTARY_MAX_CP_LOSS / COMMENTARY_DEPTH /
COMMENTARY_PROCS / COMMENTARY_SEED (shared with the base pipeline), plus
  LICHESS_DELAY          0.75  seconds between API requests
  LICHESS_LIST_PAGES     50    max pages per listing ordering
  LICHESS_TOPIC_PAGES    6     max pages per topic listing
  LICHESS_MAX_TOPICS     64    max topics to walk
  LICHESS_BC_PAGES       20    max broadcast index pages
  LICHESS_MAX_AUTHORS    400   max author bulk exports to snowball through
  LICHESS_SEED_STUDIES   500   individual seed studies (author discovery)
  LICHESS_MAX_STUDIES    8000  hard cap on study exports fetched
  LICHESS_MAX_ROUNDS     600   hard cap on broadcast-round exports fetched
  COMMENTARY_V3_SUB_ROWS 0     optional fixed-budget subsample (0 = skip)
  COMMENTARY_HARVEST_V   3     harvest version: build v{V} additively on the
                               registered v{V-1} slice (crawl log is shared,
                               so a later version resumes the same crawl and
                               only grades positions new vs its base slice)
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import chess
import chess.pgn

from chess_trainer import chess_core
from chess_trainer import commentary_cot_pipeline as base
from chess_trainer import dataset_registry
from chess_trainer import harvest_stop
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
CRAWL_DIR = f"{ART}/lichess_crawl"
RAW_PATH = f"{CRAWL_DIR}/exports_raw.jsonl"      # append-only crawl log (shared)
STATS_PATH = f"{CRAWL_DIR}/harvest_stats.json"   # overlap/keep-rate record

# Harvest version: v{V} is built additively on top of the registered v{V-1}
# slice. Re-running with a higher version resumes the crawl (shared RAW_PATH)
# but only parses/grades positions not already in the base slice.
VER = int(os.environ.get("COMMENTARY_HARVEST_V", "3"))
_SFX = "" if VER == 3 else f"_v{VER}"
CANDIDATES_PATH = f"{ART}/commentary_cot_candidates_lichess{_SFX}.jsonl"
GRADED_LOG = f"{ART}/commentary_cot_graded_lichess{_SFX}.jsonl"

# Both append-only logs are gitignored, so a task merge wipes them; mirror
# them to object storage (pull-on-start, push at phase boundaries) so a fresh
# environment resumes the crawl/grading instead of redoing it.
RAW_LOG_NAME = "lichess_crawl_exports_raw.jsonl"          # shared across versions
GRADED_LOG_NAME = f"commentary_cot_graded_lichess{_SFX}.jsonl"
# Push the crawl log every N fetches (each export can be large; keep it coarse).
RAW_PUSH_EVERY = int(os.environ.get("LICHESS_RAW_PUSH_EVERY", "200"))
# Push the graded log every N graded candidates.
GRADED_PUSH_EVERY = int(os.environ.get("COMMENTARY_GRADED_PUSH_EVERY", "2000"))

MAX_CP = base.MAX_CP
BASE_KEY = f"commentary_cot_cp{MAX_CP}_v{VER - 1}"   # additive on the prior slice
BASE_PATH = f"{ART}/commentary_cot_slice_v{VER - 1}.jsonl"
OUT_PATH = f"{ART}/commentary_cot_slice_v{VER}.jsonl"
OUT_KEY = f"commentary_cot_cp{MAX_CP}_v{VER}"
SUB_ROWS = int(os.environ.get("COMMENTARY_V3_SUB_ROWS", "0"))
SUB_PATH = f"{ART}/commentary_cot_slice_v3_sub.jsonl"
SUB_KEY = f"{OUT_KEY}_sub{SUB_ROWS}_seed0"
SOURCE_NOTE = "lichess.org API crawl (studies + broadcasts; study content CC0)"

DELAY = float(os.environ.get("LICHESS_DELAY", "0.75"))
MAX_FETCH_BYTES = int(os.environ.get("LICHESS_MAX_FETCH_MB", "24")) << 20
MAX_FETCH_SECONDS = float(os.environ.get("LICHESS_MAX_FETCH_SECONDS", "300"))
LIST_PAGES = int(os.environ.get("LICHESS_LIST_PAGES", "50"))
TOPIC_PAGES = int(os.environ.get("LICHESS_TOPIC_PAGES", "6"))
MAX_TOPICS = int(os.environ.get("LICHESS_MAX_TOPICS", "64"))
BC_PAGES = int(os.environ.get("LICHESS_BC_PAGES", "20"))
MAX_AUTHORS = int(os.environ.get("LICHESS_MAX_AUTHORS", "400"))
SEED_STUDIES = int(os.environ.get("LICHESS_SEED_STUDIES", "500"))
MAX_STUDIES = int(os.environ.get("LICHESS_MAX_STUDIES", "8000"))
MAX_ROUNDS = int(os.environ.get("LICHESS_MAX_ROUNDS", "600"))

_UA = "chess-trainer commentary harvester (research; contact via replit.com)"
_STUDY_HREF_RE = re.compile(r'href="/study/([a-zA-Z0-9]{8})"')
_ANNOTATOR_RE = re.compile(r'lichess\.org/@/([A-Za-z0-9_-]+)', re.IGNORECASE)

# /study/topics needs a login, but individual topic listing pages are public,
# so walk a curated list of high-traffic topics instead of scraping the index.
_TOPICS = (
    "Opening", "Endgame", "Middlegame", "Tactics", "Strategy", "Checkmate",
    "Gambit", "Sacrifice", "Attack", "Defense", "Annotated Game", "Analysis",
    "Sicilian Defense", "French Defense", "Caro-Kann Defense", "Ruy Lopez",
    "Italian Game", "King's Indian Defense", "Queen's Gambit", "London System",
    "English Opening", "Scandinavian Defense", "Scotch Game", "Vienna Game",
    "Nimzo-Indian Defense", "Slav Defense", "Grunfeld Defense", "Dutch Defense",
    "Pirc Defense", "Alekhine Defense", "Benoni Defense", "Catalan Opening",
    "Pawn Structure", "Rook Endgame", "Pawn Endgame", "Positional Play",
    "Calculation", "Prophylaxis", "Zugzwang", "Traps", "Repertoire", "Fork",
    "Pin", "World Championship", "Classical", "Beginner", "Intermediate",
    "Advanced", "Master Game", "Instructive",
)


# ------------------------------- HTTP layer -------------------------------- #
def _get(url: str, *, max_tries: int = 5) -> str | None:
    """Serial polite GET. None on permanent failure (404/403/gone)."""
    for attempt in range(max_tries):
        time.sleep(DELAY)
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                # Stream with hard size/time caps: some author bulk exports
                # are enormous and can drip for an hour otherwise.
                chunks: list[bytes] = []
                total = 0
                deadline = time.monotonic() + MAX_FETCH_SECONDS
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= MAX_FETCH_BYTES or time.monotonic() > deadline:
                        print(f"  truncating oversized export at "
                              f"{total/1e6:.0f} MB ({url})", flush=True)
                        break
                return b"".join(chunks).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"  429 from lichess -- backing off 65s ({url})", flush=True)
                time.sleep(65)
                continue
            if e.code in (401, 403, 404, 410):
                return None
            if e.code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(5 * (attempt + 1))
    print(f"  giving up on {url}", flush=True)
    return None


# --------------------------------- crawl ----------------------------------- #
def _load_raw() -> dict[str, dict]:
    """id -> record from the append-only crawl log (pgn None = known-failed)."""
    done: dict[str, dict] = {}
    if os.path.exists(RAW_PATH):
        with open(RAW_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue  # torn tail line from a mid-write reboot
    return done


def _list_study_ids() -> list[str]:
    """Enumerate study ids from listing + topic pages (order-preserving)."""
    ids: list[str] = []
    seen: set[str] = set()

    def _walk(base_url: str, max_pages: int) -> None:
        for page in range(1, max_pages + 1):
            html = _get(f"{base_url}?page={page}")
            found = _STUDY_HREF_RE.findall(html) if html else []
            if not found:
                break
            for sid in found:
                if sid not in seen:
                    seen.add(sid)
                    ids.append(sid)

    for order in ("hot", "popular", "newest"):
        _walk(f"https://lichess.org/study/all/{order}", LIST_PAGES)
        print(f"  listing '{order}': {len(ids):,} unique study ids so far", flush=True)

    topics = _TOPICS[:MAX_TOPICS]
    for topic in topics:
        quoted = urllib.parse.quote(topic)
        _walk(f"https://lichess.org/study/topic/{quoted}/hot", TOPIC_PAGES)
    print(f"  +{len(topics)} topics: {len(ids):,} unique study ids", flush=True)
    return ids


def _list_broadcast_round_ids() -> list[str]:
    ids: list[str] = []
    for page in range(1, BC_PAGES + 1):
        body = _get(f"https://lichess.org/api/broadcast?page={page}")
        if not body or not body.strip():
            break
        n_before = len(ids)
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                tour = json.loads(line)
            except json.JSONDecodeError:
                continue
            for rnd in tour.get("rounds", []):
                rid = rnd.get("id")
                if rid:
                    ids.append(rid)
        if len(ids) == n_before:
            break
    ids = list(dict.fromkeys(ids))
    print(f"  broadcasts: {len(ids):,} round ids", flush=True)
    return ids


_n_fetched_this_run = 0


def _fetch_into_log(kind: str, ident: str, url: str, log) -> str | None:
    global _n_fetched_this_run
    pgn = _get(url)
    log.write(json.dumps({"kind": kind, "id": ident, "pgn": pgn}) + "\n")
    log.flush()
    _n_fetched_this_run += 1
    if RAW_PUSH_EVERY > 0 and _n_fetched_this_run % RAW_PUSH_EVERY == 0:
        dataset_registry.push_log(RAW_LOG_NAME, RAW_PATH)
    return pgn


def crawl() -> None:
    """Phase 0: enumerate + download exports into RAW_PATH (resumable)."""
    os.makedirs(CRAWL_DIR, exist_ok=True)
    dataset_registry.pull_log(RAW_LOG_NAME, RAW_PATH)
    done = _load_raw()
    n_studies = sum(1 for r in done.values() if r.get("kind") == "study")
    n_rounds = sum(1 for r in done.values() if r.get("kind") == "broadcast")
    print(f"[0/4] crawl: resuming with {n_studies:,} studies / "
          f"{n_rounds:,} rounds already fetched", flush=True)

    authors: dict[str, None] = {}   # ordered set
    for rec in done.values():       # re-harvest authors from prior sessions
        for a in _ANNOTATOR_RE.findall(rec.get("pgn") or ""):
            authors.setdefault(a.lower())

    with open(RAW_PATH, "a") as log:
        def _stop_check(where: str) -> None:
            """Arm-file abort boundary (task #504): one fetched export is the
            chunk here. Flush + mirror the crawl log before stopping so the
            resume owes nothing."""
            if harvest_stop.stop_requested():
                log.flush()
                dataset_registry.push_log(RAW_LOG_NAME, RAW_PATH)
                raise harvest_stop.HarvestStopped(where)

        # 1) a small seed of individual studies from the listings -- the
        # per-study export is throttled hard (~8/min sustained), so this seed
        # exists mainly to discover *authors*; the volume comes from step 2.
        seed_ids = _list_study_ids()[:MAX_STUDIES]
        for sid in seed_ids:
            if n_studies >= SEED_STUDIES:
                break
            if sid in done:
                continue
            _stop_check("crawl: seed studies")
            pgn = _fetch_into_log(
                "study", sid,
                f"https://lichess.org/api/study/{sid}.pgn?comments=true&clocks=false",
                log)
            done[sid] = {"id": sid}
            n_studies += 1
            for a in _ANNOTATOR_RE.findall(pgn or ""):
                authors.setdefault(a.lower())
            if n_studies % 100 == 0:
                print(f"  ... {n_studies:,} seed studies fetched "
                      f"({len(authors):,} authors seen)", flush=True)

        # 2) author snowball via BULK export: one request returns ALL of a
        # user's public studies as annotated PGN, and each bulk body yields
        # more annotator names to walk (BFS capped at MAX_AUTHORS).
        n_authors = sum(1 for r in done.values() if r.get("kind") == "author")
        queue = list(authors)
        i = 0
        while i < len(queue) and n_authors < MAX_AUTHORS:
            author = queue[i]
            i += 1
            key = f"author:{author}"
            if key in done:
                continue
            _stop_check("crawl: author exports")
            pgn = _fetch_into_log(
                "author", key,
                f"https://lichess.org/api/study/by/{author}/export.pgn"
                "?comments=true&clocks=false",
                log)
            done[key] = {"id": key}
            n_authors += 1
            for a in _ANNOTATOR_RE.findall(pgn or ""):
                if a.lower() not in authors:
                    authors.setdefault(a.lower())
                    queue.append(a.lower())
            if n_authors % 50 == 0:
                print(f"  ... {n_authors:,} author bulk exports fetched "
                      f"({len(queue) - i:,} queued)", flush=True)

        # 3) broadcast rounds
        for rid in _list_broadcast_round_ids():
            if n_rounds >= MAX_ROUNDS:
                break
            if rid in done:
                continue
            _stop_check("crawl: broadcast rounds")
            _fetch_into_log(
                "broadcast", rid,
                f"https://lichess.org/api/broadcast/round/{rid}.pgn", log)
            done[rid] = {"id": rid}
            n_rounds += 1
            if n_rounds % 100 == 0:
                print(f"  ... {n_rounds:,} broadcast rounds fetched", flush=True)

    n_authors = sum(1 for r in done.values() if r.get("kind") == "author" or
                    str(r.get("id", "")).startswith("author:"))
    print(f"[0/4] crawl done: {n_studies:,} seed studies + {n_authors:,} author "
          f"bulk exports + {n_rounds:,} rounds in {RAW_PATH}", flush=True)
    dataset_registry.push_log(RAW_LOG_NAME, RAW_PATH)
    _update_stats(seed_studies=n_studies, author_exports=n_authors,
                  broadcast_rounds=n_rounds)


# ---------------------- candidate extraction (v2 gates) -------------------- #
def _iter_candidate_rows():
    """Yield (fen, moves, move, ply, comment, src) via the SAME gates as the
    base pipeline (mainline only, NAG gate, comment quality filter)."""
    n_games = n_bad = 0
    with open(RAW_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("pgn")
            if not text:
                continue
            src = f"lichess_{rec.get('kind', 'study')}"
            stream = io.StringIO(text)
            while True:
                try:
                    game = chess.pgn.read_game(stream)
                except Exception:
                    n_bad += 1
                    break
                if game is None:
                    break
                if game.headers.get("Variant", "Standard") not in (
                        "Standard", "From Position"):
                    continue
                n_games += 1
                if n_games % 5000 == 0:
                    print(f"  ... {n_games:,} games parsed", flush=True)
                try:
                    board = game.board()
                except ValueError:
                    # corrupt/variant FEN header (e.g. malformed Chess960 setup)
                    n_bad += 1
                    continue
                ply = 0
                node = game
                while node.variations:
                    node = node.variation(0)  # mainline only
                    move = node.move
                    if move not in board.legal_moves:
                        n_bad += 1
                        break
                    comment = base.clean_comment(node.comment or "")
                    if (
                        comment
                        and not (node.nags & base._BAD_NAGS)
                        and (base.MAX_PLY <= 0 or ply < base.MAX_PLY)
                        and base._comment_ok(comment)
                    ):
                        yield (
                            board.fen(),
                            [m.uci() for m in board.move_stack],
                            move.uci(),
                            ply,
                            comment,
                            src,
                        )
                    board.push(move)
                    ply += 1
    print(f"parsed {n_games:,} games ({n_bad:,} skipped/corrupt)")
    _update_stats(games_parsed=n_games, games_bad=n_bad)


def _update_stats(**kv) -> None:
    stats = {}
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH) as f:
                stats = json.load(f)
        except (OSError, json.JSONDecodeError):
            stats = {}
    stats.update(kv)
    os.makedirs(CRAWL_DIR, exist_ok=True)
    write_json_atomic(STATS_PATH, stats)


def _count_rows(path: str) -> int:
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def _pull_base() -> list[dict]:
    """Pull the v2 slice; hard-fail if unavailable (never rebuild blind)."""
    meta = BASE_PATH.replace(".jsonl", ".meta.json")
    if not os.path.exists(BASE_PATH):
        dataset_registry.pull(BASE_KEY, BASE_PATH, meta)
    if not os.path.exists(BASE_PATH):
        raise SystemExit(
            f"Base slice {BASE_KEY!r} not found locally or in the dataset "
            "registry; refusing to build v3 without the proven base."
        )
    rows = []
    with open(BASE_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"base slice {BASE_KEY}: {len(rows):,} rows")
    return rows


def build_candidates(base_fens: set[str]) -> int:
    """Phase 1: parse + filter + dedup (within crawl AND vs the v2 slice)."""
    if os.path.exists(CANDIDATES_PATH):
        n = _count_rows(CANDIDATES_PATH)
        print(f"[1/4] candidates already built: {n:,} rows in {CANDIDATES_PATH}")
        return n
    seen: set[str] = set()
    n = n_dup_base = 0
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for fen, moves, move, ply, comment, src in _iter_candidate_rows():
            if fen in seen:
                continue
            seen.add(fen)
            if fen in base_fens:
                n_dup_base += 1
                continue
            out.write(json.dumps({
                "fen": fen, "moves": moves, "move": move,
                "ply": ply, "comment": comment, "src": src,
            }) + "\n")
            n += 1
    os.replace(tmp, CANDIDATES_PATH)
    uniq = n + n_dup_base
    print(f"[1/4] candidates: {n:,} new unique-FEN rows -> {CANDIDATES_PATH} "
          f"({n_dup_base:,}/{uniq:,} = {n_dup_base/max(uniq,1):.0%} dropped as "
          f"already covered by {BASE_KEY})")
    _update_stats(unique_fens=uniq, dup_vs_base=n_dup_base, candidates_new=n,
                  overlap_rate=round(n_dup_base / max(uniq, 1), 4))
    return n


def _load_graded_log() -> dict[str, int | None]:
    done: dict[str, int | None] = {}
    if os.path.exists(GRADED_LOG):
        with open(GRADED_LOG) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["fen"]] = rec.get("cp_loss")
                except (json.JSONDecodeError, KeyError):
                    continue  # torn tail line from a mid-write reboot
    return done


def grade_candidates() -> list[dict]:
    """Phase 2: Stockfish-gate every new candidate (resume via graded log)."""
    rows = []
    with open(CANDIDATES_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(base.SEED).shuffle(rows)

    # Adopt any graded work a previous environment already mirrored (the
    # other lanes pull before loading; this one relied on main()'s pull).
    dataset_registry.pull_log(GRADED_LOG_NAME, GRADED_LOG)
    done = _load_graded_log()
    # Union rule (task #503): consult every OTHER lane's graded log too before
    # scheduling anything for Stockfish -- any lane may already have paid to
    # grade a FEN (rejects included), and the gate is frozen, so a prior
    # verdict is this run's verdict.
    from chess_trainer import commentary_cot_merge as merge_mod
    prior = merge_mod.prior_graded(exclude=GRADED_LOG_NAME)
    todo = [r for r in rows
            if r["fen"] not in done and r["fen"] not in prior]
    n_prior_skip = sum(1 for r in rows
                       if r["fen"] not in done and r["fen"] in prior)
    if done:
        print(f"  resume: {len(done):,} already graded this lane")
    if prior:
        print(f"  {n_prior_skip:,} candidates already graded by other lanes' "
              f"logs (skipped)")
    print(f"  {len(todo):,} to grade")

    kept: list[dict] = []
    for r in rows:  # replay survivors already on a log, in shuffle order
        rec = done if r["fen"] in done else (
            prior if r["fen"] in prior else None)
        if rec is not None:
            loss = rec[r["fen"]]
            if loss is not None and loss <= MAX_CP:
                r["cp_loss"] = loss
                kept.append(r)
    graded = len(rows) - len(todo)
    if todo:
        with open(GRADED_LOG, "a") as log, \
                mp.Pool(base.PROCS, initializer=base._worker_init) as pool:
            for row, res in zip(todo, pool.imap(base._grade_one, todo, chunksize=8)):
                graded += 1
                loss = None
                if res is not None:
                    _, loss = res
                    if loss <= MAX_CP:
                        row["cp_loss"] = loss
                        kept.append(row)
                log.write(json.dumps({"fen": row["fen"], "cp_loss": loss}) + "\n")
                if graded % 200 == 0:
                    log.flush()
                if GRADED_PUSH_EVERY > 0 and graded % GRADED_PUSH_EVERY == 0:
                    log.flush()
                    dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
                if graded % 500 == 0:
                    print(f"  ... graded {graded:,}/{len(rows):,}  kept {len(kept):,}"
                          f" ({len(kept)/max(graded,1):.0%})", flush=True)
    if todo:
        dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
    print(f"[2/4] graded {graded:,} new candidates; kept {len(kept):,} at cp<={MAX_CP}")
    _update_stats(graded=graded, kept=len(kept), prior_skipped=n_prior_skip,
                  keep_rate=round(len(kept) / max(graded, 1), 4))
    if not kept:
        raise SystemExit("New source kept 0 rows -- something is wrong.")
    return kept


def format_new_rows(kept: list[dict]) -> list[dict]:
    """Phase 3: render exact CoT-format rows (same schema as the base slice)."""
    out = []
    for row in kept:
        board = chess.Board(row["fen"])
        try:
            b2 = chess_core.board_from_uci_moves(row["moves"])
            if b2.fen() == row["fen"]:
                board = b2
        except ValueError:
            pass  # FEN-setup studies: history unavailable, prompt says (none)
        move = chess.Move.from_uci(row["move"])
        out.append({
            "prompt": chess_core.render_prompt(board, cot=True),
            "completion": chess_core.render_cot_completion(row["comment"], move),
            "best_move": row["move"],
            "fen": row["fen"],
            "ply": row["ply"],
        })
    return out


def main() -> None:
    _update_stats(version=VER, base_key=BASE_KEY)
    # Restore restart-proof resume state lost to task merges: the crawl log is
    # shared across harvest versions, the graded log is per-version.
    dataset_registry.pull_log(RAW_LOG_NAME, RAW_PATH)
    dataset_registry.pull_log(GRADED_LOG_NAME, GRADED_LOG)
    base_rows = _pull_base()
    base_fens = {r["fen"] for r in base_rows}

    if os.path.exists(OUT_PATH):
        n_total = _count_rows(OUT_PATH)
        n_new = n_total - len(base_rows)
        print(f"v3 slice already built: {n_total:,} rows in {OUT_PATH}")
    else:
        if not os.path.exists(CANDIDATES_PATH):
            crawl()
        n_candidates = build_candidates(base_fens)
        if n_candidates == 0:
            raise SystemExit("No new candidates survived filtering/dedup.")
        kept = grade_candidates()
        new_rows = format_new_rows(kept)
        n_new = len(new_rows)
        n_total = len(base_rows) + n_new
        tmp = OUT_PATH + ".tmp"
        with open(tmp, "w") as f:
            for r in base_rows + new_rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, OUT_PATH)
        print(f"[4/4] wrote {n_total:,} rows ({len(base_rows):,} base + "
              f"{n_new:,} new) -> {OUT_PATH}")

    stats = {}
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH) as f:
                stats = json.load(f)
        except (OSError, json.JSONDecodeError):
            stats = {}
    params = {
        "base_key": BASE_KEY,
        "base_rows": len(base_rows),
        "new_source": SOURCE_NOTE,
        "new_rows": n_new,
        "max_cp_loss": MAX_CP,
        "depth": base.DEPTH,
        "seed": base.SEED,
        "format": "cot reason-then-move (human commentary)",
        "harvest_stats": stats,
    }
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": n_total, "exhausted": True, "params": params})
    dataset_registry.push(OUT_KEY, OUT_PATH, meta_path,
                          rows=n_total, exhausted=True, params=params)
    print(f"registered dataset key: {OUT_KEY} ({n_total:,} rows)")

    if SUB_ROWS > 0:
        lines = [ln.strip() for ln in open(OUT_PATH) if ln.strip()]
        if len(lines) < SUB_ROWS:
            raise SystemExit(f"v3 slice has {len(lines):,} rows < {SUB_ROWS:,}.")
        idx = sorted(random.Random(0).sample(range(len(lines)), SUB_ROWS))
        tmp = SUB_PATH + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines[i] for i in idx) + "\n")
        os.replace(tmp, SUB_PATH)
        sub_meta = SUB_PATH.replace(".jsonl", ".meta.json")
        sub_params = {"source_key": OUT_KEY, "seed": 0,
                      "order": "source order preserved"}
        write_json_atomic(sub_meta, {"rows": SUB_ROWS, **sub_params})
        dataset_registry.push(SUB_KEY, SUB_PATH, sub_meta, rows=SUB_ROWS,
                              exhausted=False, params=sub_params)
        print(f"registered dataset key: {SUB_KEY} ({SUB_ROWS:,} rows)")


if __name__ == "__main__":
    main()
