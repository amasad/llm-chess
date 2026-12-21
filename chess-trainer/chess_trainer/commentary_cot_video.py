"""
commentary_cot_video -- broadcast/analysis VIDEO transcripts as commentary CoT
==============================================================================

Task #368. Written commentary sources (ChessGPT, Lichess studies + live crawl,
v2..v5) are nearing exhaustion. Video commentary is a far larger pool of human
explanation. This module harvests **auto-transcripts of Creative-Commons
licensed YouTube chess analysis videos**, aligns the spoken commentary to the
covered game's move sequence, and pushes the aligned survivors through the
EXACT same gates as every prior commentary harvest (imported, not copied).

Source + licensing
------------------
Harvesting is **license-agnostic by default** (project decision, Aug 2026:
this is a non-commercial fun/education project, and the user explicitly
approved training on standard-YouTube-license channels -- GothamChess etc.).
Every video's watch page is still checked and the license recorded per video
(``cc-by`` vs ``standard``), so a CC-only view of any log can be recovered by
filtering. Set ``VIDEO_REQUIRE_CC=1`` to restore the original CC-only gate
(CC-filtered search + per-video verification, non-CC skipped). Datasets built
from this harvest inherit the mixed licensing -- do not redistribute them.
Two append-only logs are kept:
the harvest log stores the *derived* candidate rows (FEN, move, aligned
commentary span) plus attribution metadata (video id, channel, title), and a
transcripts log retains the full cleaned transcript of every CC video whose
transcript was fetched -- including videos that fail game alignment -- so the
raw-text overflow lane (``rawtext_pipeline``) can mine them instead of
throwing that supply away.

Ground truth games
------------------
A video's transcript is only usable if we can align it to a known game. The
games index is built from the PGNs we already hold in the shared Lichess
crawl log (studies + author exports + broadcast rounds -- CC0), keyed by the
two players' surnames; a video is matched when its title names both players
of an indexed game and the transcript then aligns to that game's mainline
beyond ``VIDEO_MIN_ALIGNED`` plies (the precision gate: a wrong game simply
fails to align).

Alignment
---------
Auto-captions announce moves verbatim ("knight f3 knight f6 ... c takes on
d5", "castles", "rook a1 d1" -- often garbled: "rock", "night", digit words).
For each expected mainline move we generate its spoken variants from the SAN
+ board context and scan the token stream monotonically (lookahead of 2 plies
tolerates unannounced moves). The commentary span between the announcement of
move k and move k+1 becomes the candidate comment for move k -- the same
"comment attached to the move just played" convention annotated PGNs use.

Gates (identical to the base pipeline, no loosening)
----------------------------------------------------
* ``base.clean_comment`` + ``base._comment_ok`` (length, ASCII share,
  position-referencing filter).
* NAG-equivalent: spans where the commentator flags the played move as a
  mistake ("blunder", "better was", "should have played", ...) are dropped,
  mirroring the ``?``/``??``/``?!`` NAG gate.
* Stockfish ``cp_loss <= COMMENTARY_MAX_CP_LOSS`` at ``COMMENTARY_DEPTH``
  via ``base._grade_one`` (engine-restart-safe workers).
* FEN dedup within the harvest AND against the registered base slice.

Restart-proof: the processed-video log and the graded log are append-only and
mirrored to Object Storage (pull-on-start, push at boundaries), so workflow
reboots and task merges resume instead of redoing work.

Output: ``commentary_cot_cp{MAX_CP}_v{V}`` = base slice v{V-1} + survivors,
registered in the dataset registry with overlap/keep-rate stats, plus a
quality report comparing transcript rows to study rows
(``artifacts/video_harvest/quality_report.md``).

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_cot_video

Env (all defaulted):
  COMMENTARY_HARVEST_V     6     build v{V} additively on registered v{V-1}
  VIDEO_MAX_VIDEOS         500   hard cap on videos processed this run
  VIDEO_MAX_CHANNELS       40    channel /videos pages to expand
  VIDEO_MIN_ALIGNED        10    min aligned plies before a video yields rows
  VIDEO_SEARCH_DELAY       1.0   seconds between YouTube page fetches
  VIDEO_EXTRA_QUERIES      ""    ';'-separated extra CC search queries
  VIDEO_PUSH_EVERY         25    push processed log every N videos
  COMMENTARY_MAX_CP_LOSS / COMMENTARY_DEPTH / COMMENTARY_PROCS: shared gates
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import chess
import chess.pgn

from chess_trainer import chess_core
from chess_trainer import commentary_cot_pipeline as base
from chess_trainer import commentary_games_index as gindex
from chess_trainer import dataset_registry
from chess_trainer import harvest_stop
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
DIR = f"{ART}/video_harvest"
CRAWL_RAW_PATH = f"{ART}/lichess_crawl/exports_raw.jsonl"  # ground-truth PGNs
CRAWL_RAW_NAME = "lichess_crawl_exports_raw.jsonl"         # shared crawl mirror

VER = int(os.environ.get("COMMENTARY_HARVEST_V", "6"))
MAX_CP = base.MAX_CP
BASE_KEY = f"commentary_cot_cp{MAX_CP}_v{VER - 1}"
BASE_PATH = f"{ART}/commentary_cot_slice_v{VER - 1}.jsonl"
OUT_PATH = f"{ART}/commentary_cot_slice_v{VER}.jsonl"
OUT_KEY = f"commentary_cot_cp{MAX_CP}_v{VER}"

PROCESSED_LOG = f"{DIR}/videos_processed.jsonl"   # append-only, derived rows only
PROCESSED_NAME = "video_harvest_processed.jsonl"  # object-storage mirror name
# Full cleaned transcripts of every CC video whose transcript was fetched,
# regardless of whether game alignment succeeded. Transcripts that fail
# video-matching are exactly the supply the raw-text overflow lane mines
# (see rawtext_pipeline); before this log existed they were thrown away.
TRANSCRIPTS_LOG = f"{DIR}/transcripts.jsonl"
TRANSCRIPTS_NAME = "video_harvest_transcripts.jsonl"
GRADED_LOG = f"{DIR}/graded.jsonl"
GRADED_NAME = f"commentary_cot_graded_video_v{VER}.jsonl"
CANDIDATES_PATH = f"{DIR}/candidates.jsonl"
STATS_PATH = f"{DIR}/harvest_stats.json"
REPORT_PATH = f"{DIR}/quality_report.md"

MAX_VIDEOS = int(os.environ.get("VIDEO_MAX_VIDEOS", "4000"))
MAX_CHANNELS = int(os.environ.get("VIDEO_MAX_CHANNELS", "150"))
MIN_ALIGNED = int(os.environ.get("VIDEO_MIN_ALIGNED", "10"))
DELAY = float(os.environ.get("VIDEO_SEARCH_DELAY", "1.0"))
PUSH_EVERY = int(os.environ.get("VIDEO_PUSH_EVERY", "25"))
MAX_COMMENT_CHARS = 600  # the base gate's upper bound; spans are cut, not bent

# License policy (see module docstring): agnostic by default, CC-only opt-in.
REQUIRE_CC = os.environ.get("VIDEO_REQUIRE_CC", "0") == "1"
# Retain transcripts even for videos that never match a game (raw-text supply).
TRANSCRIPTS_ALL = os.environ.get("VIDEO_TRANSCRIPTS_ALL", "1") == "1"

# Big chess channels seeded into enumeration when the CC gate is off (their
# uploads are standard-license, so under CC-only they would all be skipped).
# Override with VIDEO_CHANNELS="url;url;..." ("" disables seeding).
_DEFAULT_CHANNELS = (
    # the original ten
    "https://www.youtube.com/@GothamChess",
    "https://www.youtube.com/@GMHikaru",
    "https://www.youtube.com/@agadmator",
    "https://www.youtube.com/@DanielNaroditskyGM",
    "https://www.youtube.com/@chess",
    "https://www.youtube.com/@ChessNetwork",
    "https://www.youtube.com/@johnbartholomewchess",
    "https://www.youtube.com/@STLChessClub",
    "https://www.youtube.com/@ChessBaseIndiachannel",
    "https://www.youtube.com/@eric-rosen",
    # task #482: the seeded list is widened well past ten. Analysis-heavy
    # channels first (their uploads are mostly one classical game walked
    # through move by move, which is exactly what aligns against the index);
    # event broadcasters after (long streams align poorly but their
    # transcripts still feed the raw-prose lane at no extra cost).
    "https://www.youtube.com/@GMBenjaminFinegold",
    "https://www.youtube.com/@ChessCoachAndras",
    "https://www.youtube.com/@thechesswebsite",
    "https://www.youtube.com/@HangingPawns",
    "https://www.youtube.com/@ChessTalk",
    "https://www.youtube.com/@AnnaCramling",
    "https://www.youtube.com/@GMNaroditsky",
    "https://www.youtube.com/@ChessVibesOfficial",
    "https://www.youtube.com/@MatoJelic",
    "https://www.youtube.com/@KingscrusherChess",
    "https://www.youtube.com/@ChessFactor",
    "https://www.youtube.com/@GMHuschenbeth",
    "https://www.youtube.com/@ChessGeek",
    "https://www.youtube.com/@thechessgiant",
    "https://www.youtube.com/@PowerPlayChess",
    "https://www.youtube.com/@ChessDojo",
    "https://www.youtube.com/@Chessbrah",
    "https://www.youtube.com/@GMSimonWilliams",
    "https://www.youtube.com/@JosephTruelsonChess",
    "https://www.youtube.com/@ChessExplained",
    "https://www.youtube.com/@thechessnerd",
    "https://www.youtube.com/@ChessCoachNate",
    "https://www.youtube.com/@ChessSteps",
    "https://www.youtube.com/@GJ_Chess",
    "https://www.youtube.com/@RemoteChessAcademy",
    "https://www.youtube.com/@ChessCoachJay",
    "https://www.youtube.com/@ChessMood",
    "https://www.youtube.com/@Sagar_Shah_Chess",
    "https://www.youtube.com/@ChessBase",
    "https://www.youtube.com/@FIDEchess",
    "https://www.youtube.com/@GrandChessTour",
    "https://www.youtube.com/@TataSteelChess",
    "https://www.youtube.com/@ChampionsChessTour",
    "https://www.youtube.com/@TakeTakeTakeApp",
    "https://www.youtube.com/@ChessClubLive",
    "https://www.youtube.com/@ChessBaseIndia",
    "https://www.youtube.com/@saintlouischessclub",
    "https://www.youtube.com/@InternationalChessFederation",
)
SEED_CHANNELS = tuple(
    c.strip() for c in os.environ.get(
        "VIDEO_CHANNELS", ";".join(_DEFAULT_CHANNELS)).split(";") if c.strip())

SOURCE_NOTE = ("YouTube auto-transcripts of chess analysis videos (license "
               "recorded per video: cc-by or standard; mixed licensing "
               "approved for this non-commercial educational project -- not "
               "for redistribution; derived rows plus full cleaned "
               "transcripts stored, with video/channel attribution)")

_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"}
_CC_SP = "EgIwAQ%253D%253D"  # search filter: features = Creative Commons
_CC_RE = re.compile(r"Creative Commons Attribution licen[cs]e", re.IGNORECASE)
_YTID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# Video-specific chatter (on top of base._CHATTER_RE, which the comment
# filter already applies): spans that talk about the *video* rather than the
# position. Extra filtering only -- never loosens the shared gates.
_VIDEO_CHATTER_RE = re.compile(
    r"\b(pause the video|this video|today's video|in the description|"
    r"like and subscribe|my patreon|super ?chat|see you (in|at) the next|"
    r"welcome back|thumbnail)\b", re.IGNORECASE)

# NAG-equivalent gate: the commentator says the *played* move was an error.
_MISTAKE_RE = re.compile(
    r"\b(blunder|mistake|inaccuracy|inaccurate|better was|better is|"
    r"should have played|should have taken|had to play|bad move|awful move|"
    r"terrible move|losing move|question mark|dubious|an error|the error|"
    r"wrong move|weak move)\b", re.IGNORECASE)

_QUERIES = (
    "chess game analysis grandmaster",
    "chess game analysis world championship",
    "chess round analysis tournament",
    "chess olympiad game analysis",
    "tata steel chess game analysis",
    "candidates tournament chess analysis",
    "immortal chess game analysis",
    "classical chess game analysis",
    "chess masterpiece analysis",
    "sinquefield cup game analysis",
    "grand chess tour analysis",
    "chess brilliancy analysis",
)


def _log(*a) -> None:
    print(*a, flush=True)


# ------------------------------ HTTP helpers ------------------------------- #
def _get(url: str, *, tries: int = 4) -> str | None:
    for attempt in range(tries):
        time.sleep(DELAY)
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 410):
                return None
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(5 * (attempt + 1))
    return None


def _yt_initial_data(html: str) -> dict | None:
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", html)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def _walk_videos(obj, out: list[tuple[str, str, str]]) -> None:
    """Collect (video_id, title, channel) from any ytInitialData tree."""
    if isinstance(obj, dict):
        v = obj.get("videoRenderer")
        if isinstance(v, dict) and _YTID_RE.match(v.get("videoId") or ""):
            title = "".join(r.get("text", "")
                            for r in v.get("title", {}).get("runs", []))
            owner = v.get("ownerText", {}).get("runs", [{}])
            channel = owner[0].get("text", "") if owner else ""
            out.append((v["videoId"], title, channel))
        for x in obj.values():
            _walk_videos(x, out)
    elif isinstance(obj, list):
        for x in obj:
            _walk_videos(x, out)


def search_videos(query: str) -> list[tuple[str, str, str]]:
    """YouTube search; CC-filtered only when the CC-only gate is on."""
    q = urllib.parse.quote(query)
    url = f"https://www.youtube.com/results?search_query={q}"
    if REQUIRE_CC:
        url += f"&sp={_CC_SP}"
    html = _get(url)
    data = _yt_initial_data(html) if html else None
    out: list[tuple[str, str, str]] = []
    if data:
        _walk_videos(data, out)
    return out


search_cc_videos = search_videos  # back-compat name


def channel_videos(channel_url: str) -> list[tuple[str, str, str]]:
    html = _get(channel_url.rstrip("/") + "/videos")
    data = _yt_initial_data(html) if html else None
    out: list[tuple[str, str, str]] = []
    if data:
        # channel grids historically used videoRenderer/gridVideoRenderer;
        # the 2025+ UI uses lockupViewModel (contentId + metadata title).
        # Titles come without ownerText, so stamp channel_url as the channel.
        def walk(o):
            if isinstance(o, dict):
                v = o.get("videoRenderer") or o.get("gridVideoRenderer")
                if isinstance(v, dict) and _YTID_RE.match(v.get("videoId") or ""):
                    title = "".join(r.get("text", "") for r in
                                    v.get("title", {}).get("runs", []))
                    out.append((v["videoId"], title, channel_url))
                lv = o.get("lockupViewModel")
                if isinstance(lv, dict) \
                        and lv.get("contentType") == "LOCKUP_CONTENT_TYPE_VIDEO" \
                        and _YTID_RE.match(lv.get("contentId") or ""):
                    title = (lv.get("metadata", {})
                             .get("lockupMetadataViewModel", {})
                             .get("title", {}).get("content", ""))
                    out.append((lv["contentId"], title, channel_url))
                for x in o.values():
                    walk(x)
            elif isinstance(o, list):
                for x in o:
                    walk(x)
        walk(data)
    return out


def video_page(video_id: str) -> tuple[bool, str | None]:
    """(is_cc_licensed, channel_url) from the watch page."""
    html = _get(f"https://www.youtube.com/watch?v={video_id}")
    if not html:
        return False, None
    cc = bool(_CC_RE.search(html))
    m = re.search(r'"canonicalBaseUrl":"(/@[^"]+)"', html) or \
        re.search(r'"ownerProfileUrl":"(?:https?://www\.youtube\.com)?(/[^"]+)"', html)
    chan = f"https://www.youtube.com{m.group(1)}" if m else None
    return cc, chan


TRANSCRIPT_DELAY = float(os.environ.get("VIDEO_TRANSCRIPT_DELAY", "2.5"))


def _fetch_transcript_firecrawl(video_id: str):
    """Paid fallback: scrape the watch page via Firecrawl, whose scrape API
    has first-class YouTube support (transcript in the markdown). Used only
    when YouTube blocks direct fetches from this IP. Returns snippets or None.
    No per-line timestamps -- fine, alignment only consumes token order.
    Returns (status, snippets|None): ok | empty (scraped, no transcript --
    authoritative) | fail (couldn't scrape)."""
    api_key = os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        return "fail", None
    import urllib.request
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/scrape",
        data=json.dumps({"url": f"https://www.youtube.com/watch?v={video_id}",
                         "formats": ["markdown"]}).encode(),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            md = json.load(r).get("data", {}).get("markdown", "")
    except Exception as e:
        _log(f"  firecrawl fallback failed for {video_id}: "
             f"{type(e).__name__}")
        return "fail", None
    m = re.search(r"^##\s*Transcript\s*$", md, re.MULTILINE)
    if not m:
        return "empty", None
    body = md[m.end():]
    nxt = re.search(r"^##\s+\S", body, re.MULTILINE)
    if nxt:
        body = body[:nxt.start()]
    body = re.sub(r"\[(?:Music|Applause|Laughter)\]", " ", body).strip()
    if len(body) < 200:
        return "empty", None
    return "ok", [(body, 0.0)]


def fetch_transcript(video_id: str):
    """(snippets|None, status): status in ok|disabled|blocked.

    'blocked' (YouTube rate-limiting this IP) is transient -- callers must
    record it as retryable, never as a permanent no-transcript verdict."""
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        IpBlocked, RequestBlocked, YouTubeRequestFailed)
    for attempt in range(2):
        time.sleep(TRANSCRIPT_DELAY)
        try:
            t = YouTubeTranscriptApi().fetch(
                video_id, languages=["en", "en-US", "en-GB"])
            return [(s.text, s.start) for s in t.snippets], "ok"
        except (IpBlocked, RequestBlocked, YouTubeRequestFailed):
            fc_status, snippets = _fetch_transcript_firecrawl(video_id)
            if fc_status == "ok":
                return snippets, "ok"
            if fc_status == "empty":
                # scrape succeeded but the video has no transcript
                return None, "disabled"
            if attempt == 0:
                _log("  transcript fetch blocked -- backing off 90s")
                time.sleep(90)
                continue
            return None, "blocked"
        except Exception:
            return None, "disabled"
    return None, "blocked"


# ------------------------------- games index ------------------------------- #
_STOP_SURNAMES = gindex._STOP_SURNAMES


def _surname(name: str) -> str | None:
    """Shared with the index builder -- the matcher and the index must agree."""
    return gindex.surname(name)


BROADCAST_LOG = None  # set in module init below
BROADCAST_NAME = "video_harvest_broadcast_pgns.jsonl"
BC_PAGES = int(os.environ.get("VIDEO_BC_PAGES", "80"))
MAX_ROUNDS = int(os.environ.get("VIDEO_MAX_ROUNDS", "1200"))


def _fetch_broadcast_pgns() -> str:
    """Fetch broadcast-round PGNs (named players, CC0) into an append-only,
    mirrored log; resumes by round id. Returns the log path."""
    path = f"{DIR}/broadcast_pgns.jsonl"
    os.makedirs(DIR, exist_ok=True)
    dataset_registry.pull_log(BROADCAST_NAME, path)
    have: set[str] = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    have.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    if len(have) >= MAX_ROUNDS:
        _log(f"[index] broadcast log ready: {len(have):,} rounds")
        return path
    rids: list[str] = []
    for page in range(1, BC_PAGES + 1):
        body = _get(f"https://lichess.org/api/broadcast?page={page}")
        if not body or not body.strip():
            break
        before = len(rids)
        for line in body.splitlines():
            try:
                tour = json.loads(line)
            except json.JSONDecodeError:
                continue
            for rnd in tour.get("rounds", []):
                if rnd.get("id"):
                    rids.append(rnd["id"])
        if len(rids) == before:
            break
    rids = list(dict.fromkeys(rids))
    _log(f"[index] broadcasts: {len(rids):,} round ids, {len(have):,} cached")
    n = len(have)
    with open(path, "a") as log:
        for rid in rids:
            if n >= MAX_ROUNDS:
                break
            if rid in have:
                continue
            pgn = _get(f"https://lichess.org/api/broadcast/round/{rid}.pgn")
            log.write(json.dumps({"id": rid, "pgn": pgn}) + "\n")
            log.flush()
            n += 1
            if n % 50 == 0:
                _log(f"  ... {n:,} rounds fetched")
                dataset_registry.push_log(BROADCAST_NAME, path)
    dataset_registry.push_log(BROADCAST_NAME, path)
    return path


def _iter_index_pgns():
    """Yield raw PGN text blobs from every ground-truth source available:
    the shared crawl log if present, fresh broadcast rounds, and the ChessGPT
    annotated shards (historical games with named players)."""
    if not os.path.exists(CRAWL_RAW_PATH):
        dataset_registry.pull_log(CRAWL_RAW_NAME, CRAWL_RAW_PATH)
    sources = []
    if os.path.exists(CRAWL_RAW_PATH):
        sources.append(("crawl", CRAWL_RAW_PATH, "pgn"))
    sources.append(("broadcast", _fetch_broadcast_pgns(), "pgn"))
    for shard in base._download_shards():
        sources.append(("chessgpt", shard, "text"))
    for name, path, field in sources:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line).get(field)
                except (json.JSONDecodeError, AttributeError):
                    continue
                if text:
                    yield text


def build_games_index():
    """The ground-truth index: surnameA|surnameB (sorted) -> [{event, ucis}].

    Prefers the SQLite index built by ``commentary_games_index`` (millions of
    games, bounded memory). Falls back to the original in-memory JSON build
    over the crawl/broadcast/ChessGPT sources when that DB has not been built.
    """
    if os.path.exists(gindex.DB_PATH):
        idx = gindex.GamesIndex()
        _log(f"[index] sqlite: {idx.n_games:,} games, {len(idx):,} player pairs")
        return idx
    cache = f"{DIR}/games_index.json"
    if os.path.exists(cache):
        with open(cache) as f:
            idx = json.load(f)
        _log(f"[index] cached: {sum(len(v) for v in idx.values()):,} games, "
             f"{len(idx):,} player pairs")
        return idx
    idx: dict[str, list[dict]] = {}
    n = 0
    for text in _iter_index_pgns():
            stream = io.StringIO(text)
            while True:
                try:
                    game = chess.pgn.read_game(stream)
                except Exception:
                    break
                if game is None:
                    break
                h = game.headers
                if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
                    continue
                w, b = _surname(h.get("White", "")), _surname(h.get("Black", ""))
                if not w or not b or w == b:
                    continue
                try:
                    board = game.board()
                except ValueError:
                    continue
                sans, ucis = [], []
                node, ok = game, True
                while node.variations:
                    node = node.variation(0)
                    mv = node.move
                    if mv not in board.legal_moves:
                        ok = False
                        break
                    sans.append(board.san(mv))
                    ucis.append(mv.uci())
                    board.push(mv)
                if not ok or len(sans) < 16:
                    continue
                key = "|".join(sorted((w, b)))
                bucket = idx.setdefault(key, [])
                if any(g["sans"] == sans for g in bucket):
                    continue
                if len(bucket) < 8:
                    bucket.append({"event": h.get("Event", ""),
                                   "sans": sans, "ucis": ucis})
                    n += 1
    os.makedirs(DIR, exist_ok=True)
    tmp = cache + ".tmp"
    with open(tmp, "w") as f:
        json.dump(idx, f)
    os.replace(tmp, cache)
    _log(f"[index] built: {n:,} games, {len(idx):,} player pairs")
    return idx


def match_title(title: str, idx, surnames: set[str]) -> list[str]:
    words = set(re.findall(r"[a-z]+", title.lower()))
    hits = sorted(words & surnames)
    keys = []
    for i, a in enumerate(hits):
        for b in hits[i + 1:]:
            k = f"{a}|{b}"
            if k in idx:
                keys.append(k)
    return keys


# ------------------------------- alignment --------------------------------- #
_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
              "six": "6", "seven": "7", "eight": "8"}
_PIECE_WORDS = {
    chess.KNIGHT: ("knight", "night"),
    chess.BISHOP: ("bishop",),
    chess.ROOK: ("rook", "rock", "brook"),
    chess.QUEEN: ("queen",),
    chess.KING: ("king",),
}


def tokenize(snippets: list[tuple[str, float]]) -> list[str]:
    toks: list[str] = []
    for text, _ in snippets:
        for w in re.findall(r"[a-zA-Z0-9']+", text.lower()):
            toks.append(_NUM_WORDS.get(w, w))
    return toks


def _square_pats(sq: str) -> list[tuple[str, ...]]:
    return [(sq,), (sq[0], sq[1])]


def move_patterns(board: chess.Board, move: chess.Move) -> list[tuple[str, ...]]:
    """Spoken-token patterns for one legal move, longest first."""
    pats: list[tuple[str, ...]] = []
    if board.is_castling(move):
        short = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        side = ("short", "kingside", "king") if short else ("long", "queenside", "queen")
        for c in ("castles", "castle", "castled"):
            pats.append((c,))
            for s in side:
                pats.append((c, s))
                pats.append((s, c))
                if s in ("king", "queen"):
                    pats.append((c, s, "side"))
                    pats.append((s, "side", c))
        return sorted(set(pats), key=len, reverse=True)
    dest = chess.square_name(move.to_square)
    piece = board.piece_type_at(move.from_square)
    capture = board.is_capture(move)
    dq = _square_pats(dest)
    takes = [("takes",), ("takes", "on"), ("captures",), ("captures", "on"), ("x",)]
    conn = [(), ("to",), ("on",)]
    if piece == chess.PAWN:
        frm = chess.square_name(move.from_square)
        if capture:
            for t in takes:
                for d in dq:
                    pats.append((frm[0],) + t + d)
                    pats.append(("pawn",) + t + d)
                    pats.append(t + d)  # "takes on d5"
        else:
            for c in conn:
                for d in dq:
                    pats.append(("pawn",) + c + d)
            for d in dq:
                pats.append(d)  # bare "e4"
        if move.promotion:
            base_pats = list(pats)
            pw = _PIECE_WORDS.get(move.promotion, ("queen",))[0]
            pats = [p + ("equals", pw) for p in base_pats] + \
                   [p + ("promotes", "to", pw) for p in base_pats] + base_pats
    else:
        for pword in _PIECE_WORDS[piece]:
            if capture:
                for t in takes:
                    for d in dq:
                        pats.append((pword,) + t + d)
            for c in conn:
                for d in dq:
                    pats.append((pword,) + c + d)
            # disambiguated: "rook a1 d1" / "knight b d2"
            frm = chess.square_name(move.from_square)
            for d in dq:
                pats.append((pword, frm) + d)
                pats.append((pword, frm[0]) + d)
    return sorted(set(pats), key=len, reverse=True)


def align(ucis: list[str], toks: list[str],
          lookahead: int = 2) -> list[tuple[int, int, int]]:
    """Monotonic alignment -> [(ply, tok_start, tok_end_exclusive)]."""
    board = chess.Board()
    boards = []
    for u in ucis:
        boards.append(board.copy(stack=False))
        board.push(chess.Move.from_uci(u))
    pats = [move_patterns(b, chess.Move.from_uci(u))
            for b, u in zip(boards, ucis)]
    out: list[tuple[int, int, int]] = []
    k, i = 0, 0
    n = len(toks)
    while i < n and k < len(ucis):
        matched = False
        for kk in range(k, min(k + 1 + lookahead, len(ucis))):
            for p in pats[kk]:
                ln = len(p)
                if ln and tuple(toks[i:i + ln]) == p:
                    # bare-square patterns are weak evidence; only accept for
                    # the immediate expected ply, never to skip ahead
                    if ln == 1 and len(p[0]) == 2 and kk != k:
                        continue
                    out.append((kk, i, i + ln))
                    k = kk + 1
                    i += ln
                    matched = True
                    break
            if matched:
                break
        if not matched:
            i += 1
    return out


def extract_rows(ucis: list[str], toks: list[str],
                 matches: list[tuple[int, int, int]]) -> list[dict]:
    """Comment span after move k's announcement (before k+1's) -> row for k."""
    rows = []
    board = chess.Board()
    fens_before = []
    for u in ucis:
        fens_before.append(board.fen())
        board.push(chess.Move.from_uci(u))
    for j, (ply, s, e) in enumerate(matches):
        nxt = matches[j + 1][1] if j + 1 < len(matches) else min(len(toks), e + 120)
        span = " ".join(toks[e:nxt]).strip()
        if len(span) > MAX_COMMENT_CHARS:
            span = span[:MAX_COMMENT_CHARS].rsplit(" ", 1)[0]
        comment = base.clean_comment(span)
        if not comment or not base._comment_ok(comment):
            continue
        if _MISTAKE_RE.search(comment):
            continue  # NAG-equivalent: commentator flags the played move
        if _VIDEO_CHATTER_RE.search(comment):
            continue  # meta-chatter about the video, not the position
        rows.append({
            "fen": fens_before[ply],
            "moves": ucis[:ply],
            "move": ucis[ply],
            "ply": ply,
            "comment": comment,
        })
    return rows


# --------------------------- transcript retention -------------------------- #
def _transcript_text(snippets: list[tuple[str, float]]) -> str:
    """Join raw snippets into one cleaned prose blob (order preserved)."""
    text = " ".join(t for t, _ in snippets)
    text = re.sub(r"\[(?:Music|Applause|Laughter)\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _load_transcripts() -> dict[str, dict]:
    """id -> transcript record (first record wins; the log never rewrites)."""
    recs: dict[str, dict] = {}
    if os.path.exists(TRANSCRIPTS_LOG):
        with open(TRANSCRIPTS_LOG) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    recs.setdefault(rec["video"], rec)
                except (json.JSONDecodeError, KeyError):
                    continue
    return recs


def _load_transcript_ids() -> set[str]:
    return set(_load_transcripts())


# ------------------------------ harvest state ------------------------------ #
def _load_processed() -> dict[str, dict]:
    done: dict[str, dict] = {}
    if os.path.exists(PROCESSED_LOG):
        with open(PROCESSED_LOG) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["video"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def _update_stats(**kv) -> None:
    stats = {}
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH) as f:
                stats = json.load(f)
        except (OSError, json.JSONDecodeError):
            stats = {}
    stats.update(kv)
    os.makedirs(DIR, exist_ok=True)
    write_json_atomic(STATS_PATH, stats)


def harvest(idx) -> None:
    """Phase 1: enumerate videos, align transcripts, append derived rows.

    License-agnostic unless ``VIDEO_REQUIRE_CC=1``; with ``TRANSCRIPTS_ALL``
    even game-unmatched videos get their transcript fetched and retained
    (status ``transcript_only``) as raw-text supply.
    """
    os.makedirs(DIR, exist_ok=True)
    dataset_registry.pull_log(PROCESSED_NAME, PROCESSED_LOG)
    dataset_registry.pull_log(TRANSCRIPTS_NAME, TRANSCRIPTS_LOG)
    done = _load_processed()
    transcripts = _load_transcripts()
    transcripts_kept = set(transcripts)
    surnames = (idx.surnames() if hasattr(idx, "surnames")
                else {p for key in idx for p in key.split("|")})
    _log(f"[harvest] resuming with {len(done):,} videos already processed; "
         f"{len(surnames):,} known surnames")

    queries = list(_QUERIES)
    extra = os.environ.get("VIDEO_EXTRA_QUERIES", "")
    queries += [q.strip() for q in extra.split(";") if q.strip()]
    # also search for the most game-rich player pairs directly
    top_pairs = (idx.top_pairs(60) if hasattr(idx, "top_pairs")
                 else [k for k, _ in sorted(idx.items(),
                                            key=lambda kv: -len(kv[1]))[:60]])
    queries += [f"chess {a} {b} analysis" for a, b in
                (k.split("|") for k in top_pairs)]

    seen: dict[str, tuple[str, str]] = {}  # id -> (title, channel)
    for q in queries:
        for vid, title, chan in search_videos(q):
            seen.setdefault(vid, (title, chan))
    _log(f"[harvest] search: {len(seen):,} unique videos "
         f"({'CC-filtered' if REQUIRE_CC else 'all licenses'})")

    # Re-align the whole retained-transcript backlog, not just the videos that
    # happen to resurface in this run's searches. Alignment is a pure function
    # of (title, index): when the index grows, every transcript we already hold
    # deserves another pass, and that pass costs no network calls and no
    # MAX_VIDEOS budget. Without this, an index that just grew 40x would only
    # re-check the handful of old videos today's queries rediscovered.
    n_backlog = 0
    backlog_ids: list[str] = []
    for vid, rec_prev in done.items():
        if vid in seen or vid not in transcripts_kept:
            continue
        status = rec_prev.get("status")
        if status not in ("no_game_match", "transcript_only"):
            continue
        seen[vid] = (rec_prev.get("title", ""), rec_prev.get("channel", ""))
        backlog_ids.append(vid)
        n_backlog += 1
    if n_backlog:
        _log(f"[harvest] + {n_backlog:,} retained transcripts queued for a "
             f"free re-alignment pass against the grown index")

    # seed the big standard-license channels directly (pointless under the
    # CC-only gate -- their uploads would all be skipped as not_cc)
    if not REQUIRE_CC:
        for chan_url in SEED_CHANNELS:
            vids = channel_videos(chan_url)
            added = 0
            for v2, t2, _ in vids:
                if v2 not in seen:
                    seen.setdefault(v2, (t2, chan_url))
                    added += 1
            if added:
                _log(f"  seed channel {chan_url}: +{added} videos")

    channels_expanded: set[str] = set()
    n_proc = n_new_rows = blocked_streak = 0
    # Backlog first: re-alignment is free (no network, no MAX_VIDEOS budget),
    # so it must not sit behind hundreds of fetch-bound search hits where a
    # capped run would never reach it.
    _bset = set(backlog_ids)
    queue = [(v, seen[v]) for v in backlog_ids]
    queue += [(v, i) for v, i in seen.items() if v not in _bset]
    log = open(PROCESSED_LOG, "a")
    tlog = open(TRANSCRIPTS_LOG, "a")
    n_new_transcripts = 0
    try:
        qi = 0
        while qi < len(queue) and n_proc < MAX_VIDEOS:
            # Arm-file abort boundary (task #504): the finally block below
            # pushes both append-only logs, so stopping here loses nothing.
            harvest_stop.check("video harvest")
            vid, (title, chan) = queue[qi]
            qi += 1
            prev = done.get(vid)
            game_keys = match_title(title, idx, surnames)
            if prev is not None:
                status = prev.get("status")
                retryable = status in ("no_transcript", "transcript_blocked")
                # not_cc was terminal under the CC gate; retry once it's off
                retryable = retryable or (status == "not_cc" and not REQUIRE_CC)
                # game-unmatched videos become transcript supply under
                # TRANSCRIPTS_ALL if their transcript was never retained
                retryable = retryable or (
                    status == "no_game_match" and TRANSCRIPTS_ALL
                    and vid not in transcripts_kept)
                # a kept transcript whose title NOW matches a game (index
                # grows over time) gets a free alignment pass, no refetch
                retryable = retryable or (
                    status in ("no_game_match", "transcript_only")
                    and vid in transcripts_kept and bool(game_keys))
                if not retryable:
                    continue
            rec = {"video": vid, "title": title, "channel": chan}
            if not game_keys and not TRANSCRIPTS_ALL:
                rec.update(status="no_game_match", rows=[])
                log.write(json.dumps(rec) + "\n")
                log.flush()
                done[vid] = rec
                continue
            kept = transcripts.get(vid)
            if kept is not None:
                # already retained: reuse text, skip every network call
                lic = kept.get("license", "standard")
                snippets = [(kept.get("text", ""), 0.0)]
            else:
                cc, chan_url = video_page(vid)
                n_proc += 1
                lic = "cc-by" if cc else "standard"
                if REQUIRE_CC and not cc:
                    rec.update(status="not_cc", rows=[])
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    done[vid] = rec
                    continue
                # expand this channel: a chess-analysis channel is gold
                if chan_url and chan_url not in channels_expanded \
                        and len(channels_expanded) < MAX_CHANNELS:
                    channels_expanded.add(chan_url)
                    extra_vids = channel_videos(chan_url)
                    added = 0
                    for v2, t2, _ in extra_vids:
                        if v2 not in seen and v2 not in done:
                            seen[v2] = (t2, chan_url)
                            queue.append((v2, (t2, chan_url)))
                            added += 1
                    if added:
                        _log(f"  channel {chan_url}: +{added} videos queued")
                snippets, tstatus = fetch_transcript(vid)
                if not snippets:
                    blocked = tstatus == "blocked"
                    rec.update(status="transcript_blocked" if blocked
                               else "no_transcript", license=lic, rows=[])
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    done[vid] = rec
                    blocked_streak = blocked_streak + 1 if blocked else 0
                    if blocked_streak >= 15:
                        _log("[harvest] 15 consecutive blocked transcript "
                             "fetches -- YouTube has cut this IP off; stopping "
                             "enumeration early (logged videos stay "
                             "retryable).")
                        break
                    continue
                blocked_streak = 0
                # Retain the full cleaned transcript regardless of alignment
                # outcome -- unmatched transcripts feed the raw-text lane.
                text = _transcript_text(snippets)
                if text:
                    tlog.write(json.dumps({
                        "video": vid, "title": title, "channel": chan,
                        "license": lic, "text": text}) + "\n")
                    tlog.flush()
                    transcripts[vid] = {"video": vid, "license": lic,
                                        "text": text}
                    transcripts_kept.add(vid)
                    n_new_transcripts += 1
            if not game_keys:
                # transcript retained above; nothing to align against
                rec.update(status="transcript_only", license=lic, rows=[])
                log.write(json.dumps(rec) + "\n")
                log.flush()
                done[vid] = rec
                continue
            toks = tokenize(snippets)
            best_rows: list[dict] = []
            best = (0, None)
            for key in game_keys:
                for g in idx[key]:
                    matches = align(g["ucis"], toks)
                    if len(matches) > best[0]:
                        best = (len(matches), (key, g, matches))
            if best[0] >= MIN_ALIGNED:
                key, g, matches = best[1]
                best_rows = extract_rows(g["ucis"], toks, matches)
                rec.update(status="aligned", license=lic, game=key,
                           event=g.get("event", ""), aligned=best[0],
                           game_plies=len(g["ucis"]), rows=best_rows)
                n_new_rows += len(best_rows)
                _log(f"  ALIGNED {vid} '{title[:60]}' -> {key} "
                     f"({best[0]}/{len(g['ucis'])} plies, {len(best_rows)} rows)")
            else:
                rec.update(status="align_failed", license=lic,
                           aligned=best[0], rows=[])
            log.write(json.dumps(rec) + "\n")
            log.flush()
            done[vid] = rec
            if PUSH_EVERY > 0 and n_proc % PUSH_EVERY == 0:
                dataset_registry.push_log(PROCESSED_NAME, PROCESSED_LOG)
                if n_new_transcripts:
                    dataset_registry.push_log(TRANSCRIPTS_NAME, TRANSCRIPTS_LOG)
                _log(f"  ... {n_proc} videos processed, {n_new_rows} candidate "
                     f"rows so far, {n_new_transcripts} new transcripts kept")
    finally:
        log.close()
        tlog.close()
        dataset_registry.push_log(PROCESSED_NAME, PROCESSED_LOG)
        if n_new_transcripts:
            dataset_registry.push_log(TRANSCRIPTS_NAME, TRANSCRIPTS_LOG)
    n_aligned = sum(1 for r in done.values() if r.get("status") == "aligned")
    # Every terminal status is counted, not just the wins: the previous pass
    # lost 371/622 videos to no_game_match and nobody could see it without
    # re-deriving it by hand. This histogram IS the video lane's funnel.
    status_counts: dict[str, int] = {}
    for r in done.values():
        st = r.get("status", "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
    n_done = max(len(done), 1)
    _update_stats(videos_processed=len(done), videos_aligned=n_aligned,
                  candidate_rows=sum(len(r.get("rows", [])) for r in done.values()),
                  transcripts_kept=len(transcripts_kept),
                  status_counts=status_counts,
                  no_game_match_rate=round(
                      (status_counts.get("no_game_match", 0)
                       + status_counts.get("transcript_only", 0)) / n_done, 4),
                  index_games=getattr(idx, "n_games", None),
                  index_pairs=len(idx))
    _log("[harvest] video funnel (terminal status of every logged video):")
    for st, c in sorted(status_counts.items(), key=lambda kv: -kv[1]):
        _log(f"    {st:<22} {c:>7,}  {c / n_done:6.1%}")
    _log(f"[harvest] done: {len(done):,} videos on log, {n_aligned:,} aligned, "
         f"{len(transcripts_kept):,} full transcripts retained "
         f"(+{n_new_transcripts} this run)")


# ---------------------- candidates -> grade -> register -------------------- #
def build_candidates(base_fens: set[str]) -> int:
    done = _load_processed()
    seen: set[str] = set()
    n = n_dup = 0
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for rec in done.values():
            for row in rec.get("rows", []):
                # re-apply span filters so tightened rules also cover rows
                # logged by earlier harvester versions
                c = row.get("comment", "")
                if not c or _MISTAKE_RE.search(c) or _VIDEO_CHATTER_RE.search(c) \
                        or not base._comment_ok(c):
                    continue
                fen = row["fen"]
                if fen in seen:
                    continue
                seen.add(fen)
                if fen in base_fens:
                    n_dup += 1
                    continue
                row = dict(row)
                row["src"] = f"video:{rec['video']}"
                out.write(json.dumps(row) + "\n")
                n += 1
    os.replace(tmp, CANDIDATES_PATH)
    uniq = n + n_dup
    _log(f"[candidates] {n:,} new unique-FEN rows ({n_dup:,}/{uniq:,} = "
         f"{n_dup / max(uniq, 1):.0%} already covered by {BASE_KEY})")
    _update_stats(unique_fens=uniq, dup_vs_base=n_dup, candidates_new=n,
                  overlap_rate=round(n_dup / max(uniq, 1), 4))
    return n


def _load_graded() -> dict[str, int | None]:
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
                    continue
    return done


def grade_candidates() -> list[dict]:
    rows = []
    with open(CANDIDATES_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(base.SEED).shuffle(rows)
    dataset_registry.pull_log(GRADED_NAME, GRADED_LOG)
    done = _load_graded()
    # Consult the union of every OTHER lane's graded log before scheduling
    # anything for Stockfish (task #504). Grading time is the money in this
    # phase, any lane may already have paid for a FEN (rejects included),
    # and the gate is frozen -- a prior verdict is this run's verdict.
    from chess_trainer import commentary_cot_merge as merge_mod
    prior = merge_mod.prior_graded(exclude=GRADED_NAME)
    todo = [r for r in rows
            if r["fen"] not in done and r["fen"] not in prior]
    n_prior_skip = sum(1 for r in rows
                       if r["fen"] not in done and r["fen"] in prior)
    if done:
        _log(f"  resume: {len(done):,} already graded this lane")
    _log(f"  {n_prior_skip:,} candidates already graded by other lanes' "
         f"logs (skipped); {len(todo):,} to grade")
    kept: list[dict] = []
    for r in rows:
        rec = done if r["fen"] in done else (
            prior if r["fen"] in prior else None)
        if rec is not None:
            loss = rec[r["fen"]]
            if loss is not None and loss <= MAX_CP:
                r["cp_loss"] = loss
                kept.append(r)
    graded = len(rows) - len(todo)
    if todo:
        try:
            with open(GRADED_LOG, "a") as log, \
                    mp.Pool(base.PROCS, initializer=base._worker_init) as pool:
                for row, res in zip(todo,
                                    pool.imap(base._grade_one, todo, chunksize=8)):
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
                        # Arm-file abort boundary (task #504), at a flush so
                        # the mirror below sees every paid row.
                        harvest_stop.check("video grading")
                    if graded % 500 == 0:
                        _log(f"  ... graded {graded:,}/{len(rows):,} kept {len(kept):,}"
                             f" ({len(kept) / max(graded, 1):.0%})")
        except harvest_stop.HarvestStopped:
            # The with-block closed (so flushed) the log on the way out;
            # mirror what was paid for before propagating the stop.
            dataset_registry.push_log(GRADED_NAME, GRADED_LOG)
            raise
        dataset_registry.push_log(GRADED_NAME, GRADED_LOG)
    _log(f"[grade] {len(todo):,} newly graded; {graded:,} covered in total; "
         f"kept {len(kept):,} at cp<={MAX_CP}")
    _update_stats(graded=graded, kept=len(kept), prior_skipped=n_prior_skip,
                  keep_rate=round(len(kept) / max(graded, 1), 4))
    return kept


def format_new_rows(kept: list[dict]) -> list[dict]:
    out = []
    for row in kept:
        board = chess.Board(row["fen"])
        try:
            b2 = chess_core.board_from_uci_moves(row["moves"])
            if b2.fen() == row["fen"]:
                board = b2
        except ValueError:
            pass
        move = chess.Move.from_uci(row["move"])
        out.append({
            "prompt": chess_core.render_prompt(board, cot=True),
            "completion": chess_core.render_cot_completion(row["comment"], move),
            "best_move": row["move"],
            "fen": row["fen"],
            "ply": row["ply"],
        })
    return out


def _pull_base() -> list[dict]:
    meta = BASE_PATH.replace(".jsonl", ".meta.json")
    if not os.path.exists(BASE_PATH):
        dataset_registry.pull(BASE_KEY, BASE_PATH, meta)
    if not os.path.exists(BASE_PATH):
        raise SystemExit(f"Base slice {BASE_KEY!r} unavailable; refusing to "
                         "build additively without it.")
    rows = []
    with open(BASE_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    _log(f"base slice {BASE_KEY}: {len(rows):,} rows")
    return rows


# ------------------------------ quality report ----------------------------- #
def _comment_metrics(comments: list[str]) -> dict:
    n = max(len(comments), 1)
    sq = sum(1 for c in comments if base._SQUARE_RE.search(c)
             or base._SAN_RE.search(c))
    terms = [sum(1 for t in base._PLAN_TERMS if t in c.lower()) for c in comments]
    return {
        "n": len(comments),
        "mean_chars": round(sum(map(len, comments)) / n, 1),
        "square_or_san_ref_rate": round(sq / n, 3),
        "mean_plan_terms": round(sum(terms) / n, 2),
    }


def write_quality_report(kept: list[dict], base_rows: list[dict],
                         stats: dict) -> None:
    vid_comments = [r["comment"] for r in kept]
    rng = random.Random(0)
    sample = rng.sample(base_rows, min(2000, len(base_rows)))
    # base rows store rendered completions; recover the reasoning text
    def reason_of(row):
        c = row.get("completion", "")
        return c.split("<move>")[0].strip()
    study_comments = [reason_of(r) for r in sample]
    mv = _comment_metrics(vid_comments)
    ms = _comment_metrics(study_comments)
    verdict = "GO" if (
        mv["square_or_san_ref_rate"] >= 0.5 * ms["square_or_san_ref_rate"]
        and stats.get("keep_rate", 0) >= 0.2
        and len(kept) > 0
    ) else "NO-GO (hold for A/B before blending)"
    ex = "\n".join(f"- `{r['move']}` @ ply {r['ply']} (cp {r.get('cp_loss')}): "
                   f"{r['comment'][:220]}" for r in kept[:12])
    md = f"""# Video-transcript commentary harvest -- quality report (v{VER})

Source: {SOURCE_NOTE}

## Yield
- videos processed: {stats.get('videos_processed')}
- videos aligned: {stats.get('videos_aligned')}
- candidate rows (unique FEN): {stats.get('candidates_new')} (overlap vs {BASE_KEY}: {stats.get('overlap_rate')})
- graded: {stats.get('graded')}, kept at cp<={MAX_CP}: {stats.get('kept')} (keep rate {stats.get('keep_rate')})

## Transcript rows vs study rows (2k sample of {BASE_KEY})
| metric | video-transcript | study-derived |
|---|---|---|
| n | {mv['n']} | {ms['n']} |
| mean chars | {mv['mean_chars']} | {ms['mean_chars']} |
| square/SAN reference rate | {mv['square_or_san_ref_rate']} | {ms['square_or_san_ref_rate']} |
| mean plan-term hits | {mv['mean_plan_terms']} | {ms['mean_plan_terms']} |

All rows passed the identical gates (comment-quality filter, NAG-equivalent
mistake-language drop, Stockfish cp<= {MAX_CP} at depth {base.DEPTH}, FEN dedup
within harvest and vs {BASE_KEY}).

## Sample surviving rows
{ex}

## Verdict: {verdict}
Blend eligibility per the standard rule: a fixed-budget A/B arm (sub12273
geometry) is still the definitive test before this slice joins the ~8% blend.
"""
    with open(REPORT_PATH, "w") as f:
        f.write(md)
    _log(f"[report] wrote {REPORT_PATH} -- verdict: {verdict}")


# ----------------------------------- main ----------------------------------- #
def main() -> None:
    os.makedirs(DIR, exist_ok=True)
    _update_stats(version=VER, base_key=BASE_KEY, source=SOURCE_NOTE)
    base_rows = _pull_base()
    base_fens = {r["fen"] for r in base_rows}

    if os.path.exists(OUT_PATH):
        n_total = sum(1 for ln in open(OUT_PATH) if ln.strip())
        _log(f"v{VER} slice already built: {n_total:,} rows in {OUT_PATH}")
        return

    idx = build_games_index()
    harvest(idx)
    n_candidates = build_candidates(base_fens)
    if n_candidates == 0:
        raise SystemExit("No new candidates survived alignment/dedup.")
    kept = grade_candidates()
    stats = json.load(open(STATS_PATH))
    write_quality_report(kept, base_rows, stats)
    if not kept:
        raise SystemExit("Video harvest kept 0 rows -- not registering a slice.")

    new_rows = format_new_rows(kept)
    n_total = len(base_rows) + len(new_rows)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        for r in base_rows + new_rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, OUT_PATH)
    _log(f"[merge] wrote {n_total:,} rows ({len(base_rows):,} base + "
         f"{len(new_rows):,} new) -> {OUT_PATH}")

    params = {
        "base_key": BASE_KEY,
        "base_rows": len(base_rows),
        "new_source": SOURCE_NOTE,
        "new_rows": len(new_rows),
        "max_cp_loss": MAX_CP,
        "depth": base.DEPTH,
        "seed": base.SEED,
        "format": "cot reason-then-move (human commentary)",
        "harvest_stats": stats,
    }
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": n_total, "exhausted": False, "params": params})
    dataset_registry.push(OUT_KEY, OUT_PATH, meta_path,
                          rows=n_total, exhausted=False, params=params)
    _log(f"registered dataset key: {OUT_KEY} ({n_total:,} rows)")


def probe(video_id: str, pgn_path: str) -> None:
    """Prototype/debug: align one video against one PGN and print rows."""
    game = chess.pgn.read_game(open(pgn_path))
    board = game.board()
    ucis = []
    for mv in game.mainline_moves():
        ucis.append(mv.uci())
        board.push(mv)
    snippets, tstatus = fetch_transcript(video_id)
    if not snippets:
        raise SystemExit(f"no transcript ({tstatus})")
    toks = tokenize(snippets)
    matches = align(ucis, toks)
    print(f"aligned {len(matches)}/{len(ucis)} plies "
          f"({len(toks):,} transcript tokens)")
    for ply, s, e in matches[:60]:
        print(f"  ply {ply:3d}  {' '.join(toks[s:e])!r}")
    rows = extract_rows(ucis, toks, matches)
    print(f"\n{len(rows)} candidate rows after quality gates:")
    for r in rows[:12]:
        print(f"  ply {r['ply']:3d} {r['move']}: {r['comment'][:160]}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe":
        probe(sys.argv[2], sys.argv[3])
    else:
        main()
