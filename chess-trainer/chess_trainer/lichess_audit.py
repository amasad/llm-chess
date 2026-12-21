"""
lichess_audit -- does the engine *convert*? (task #387)
=======================================================

Every bench in this project grades **moves**: match score, blunder rate,
completion rate. None of them grades **finishing** -- whether a won position
actually becomes a win. A hand-run audit of the bot's first 94 Lichess games
found the shipped engine winning only ~57% of the games it reached +300 in,
taking ~44% of its mate-in-one chances, and blundering *most* often when it
was already winning. Those numbers lived in a chat message; nothing produced
them again.

This module is that audit as a command. It is **read-only against Lichess**:
it pulls the bot's finished games from the public export API, replays them
locally, evaluates every position with the project's own Stockfish helper at a
fixed depth (in parallel), and writes a report of the finishing metrics::

    PYTHONPATH=chess-trainer python -m chess_trainer.lichess_audit

Re-runs are cheap: each game's evaluation is cached under
``artifacts/lichess_audit/<game_id>.json`` keyed by depth, so a second run
analyses only the games played since the first. All the *metrics* are derived
from the cache on every run, so changing a threshold costs nothing.

What it reports (overall, and sliced by the checkpoint / policy flags that
played -- see :meth:`lichess_bot.LichessBot._record_result`):

* **record and performance rating** vs the account's official rating;
* **conversion** -- of the games that reached +300 (and +900) with us to move,
  how many were won;
* **mate in one** -- chances offered vs delivered, plus the mirror image:
  moves that *walked into* a mate in one when a safe alternative existed;
* **blunder rate bucketed by how good the position already was** -- the audit's
  sharpest finding was that blunders cluster in winning positions, which a
  single average rate hides completely;
* **a severe-blunder taxonomy** -- allowed mate / missed mate / hung piece /
  stalemate thrown away / other;
* **draw mechanics** -- repetition, fifty-move, stalemate, insufficient
  material or agreement, each with the material balance at the end;
* **independence diagnostics and uncertainty** -- exact move-sequence replays,
  recurring-opponent concentration, sequence-deduplicated intervals, and
  whole-opponent-cluster intervals alongside the unchanged raw totals.

The report lands in ``chess-trainer/docs/research/lichess_audit.json`` (a
tracked file, so the walkthrough can quote it) and its headline numbers are
served to the bot monitor through ``/engine/lichess``.

Out of scope by design: this module never *plays* and never changes how moves
are chosen. It only measures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

import chess

from chess_trainer import run_status
from chess_trainer.bench_forensics import material_balance
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer import stockfish_engine as sf


SCHEMA = "lichess-audit/1"
RUN_ID = "lichess_bot"

_HERE = os.path.dirname(os.path.abspath(__file__))


def _default_cache_dir() -> str:
    """Per-game analysis cache. Module-relative (not cwd-relative) so the
    server and the CLI agree wherever they are started from."""
    return os.environ.get(
        "LICHESS_AUDIT_CACHE",
        os.path.normpath(os.path.join(_HERE, "..", "artifacts", "lichess_audit")),
    )


def _default_report_path() -> str:
    """The written report -- a tracked file, so the deployed monitor and the
    walkthrough can quote numbers the workspace computed."""
    return os.environ.get(
        "LICHESS_AUDIT_REPORT",
        os.path.normpath(
            os.path.join(_HERE, "..", "docs", "research", "lichess_audit.json")),
    )


# Evaluation depth for the post-mortem. Fixed (not time-based) so a re-run of
# the same game is reproducible and the cache stays valid.
DEFAULT_DEPTH = int(os.environ.get("LICHESS_AUDIT_DEPTH", "12"))
DEFAULT_MAX_GAMES = int(os.environ.get("LICHESS_AUDIT_MAX_GAMES", "300"))
DEFAULT_WORKERS = int(os.environ.get("LICHESS_AUDIT_WORKERS", "0")) or max(
    1, min(8, os.cpu_count() or 4)
)

# "Winning" thresholds, in centipawns from the bot's point of view. +300 is
# roughly a piece up -- the point from which a decent player expects to win;
# +900 is a queen up, where anything but a win is a story.
WINNING_CP = int(os.environ.get("LICHESS_AUDIT_WINNING_CP", "300"))
CRUSHING_CP = int(os.environ.get("LICHESS_AUDIT_CRUSHING_CP", "900"))
# Same thresholds the bench uses, so the two reports are comparable.
BLUNDER_CP = 100
SEVERE_BLUNDER_CP = 300
# Intervals are deliberately deterministic: an audit refresh should only change
# when its games change, not because a new random bootstrap happened to land
# differently.  This is plenty for a descriptive live-audit confidence band
# while keeping the report cheap enough to build after every refresh.
BOOTSTRAP_REPLICATES = 2_000
# Percentile bootstraps with only a handful of independent units are not
# trustworthy, and resampling identical units cannot express unseen variation.
# Report the evidence count but no interval in either case.
MIN_BOOTSTRAP_UNITS = 10

# Pre-move evaluation buckets (bot POV, centipawns). The audit's headline
# finding -- "it blunders most when it is already winning" -- only exists if
# the blunder rate is split this way.
BUCKETS: list[tuple[str, int, int]] = [
    ("lost", -10 ** 9, -CRUSHING_CP),
    ("losing", -CRUSHING_CP, -WINNING_CP),
    ("worse", -WINNING_CP, -BLUNDER_CP),
    ("balanced", -BLUNDER_CP, BLUNDER_CP),
    ("better", BLUNDER_CP, WINNING_CP),
    ("winning", WINNING_CP, CRUSHING_CP),
    ("crushing", CRUSHING_CP, 10 ** 9),
]

_PIECE_VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}

_ID_RE = re.compile(r"^[A-Za-z0-9]+$")


# --------------------------------------------------------------------------- #
# Lichess export (read-only: GET only, no token required for public games)
# --------------------------------------------------------------------------- #
def _export_stream(path: str, timeout: float = 120.0):
    """Open an ndjson GET against the Lichess export API.

    Reuses the bridge's base URL and token (higher rate limits, and it is the
    account we are auditing) but is structurally read-only -- this function
    can only issue GETs."""
    from chess_trainer import lichess_bot as bot  # lazy: avoids an import cycle

    url = bot.LICHESS_API + path
    req = urllib.request.Request(url, method="GET")
    if bot.TOKEN:
        req.add_header("Authorization", f"Bearer {bot.TOKEN}")
    req.add_header("Accept", "application/x-ndjson")
    return urllib.request.urlopen(req, timeout=timeout)


def resolve_username(explicit: str | None = None) -> str | None:
    """Whose games to audit: explicit > env > the bridge's run-status doc."""
    if explicit:
        return explicit
    env = os.environ.get("LICHESS_AUDIT_USER", "").strip()
    if env:
        return env
    doc = run_status.load_run(RUN_ID)
    if doc and doc.get("username"):
        return doc["username"]
    return None


def fetch_games(username: str, max_games: int = DEFAULT_MAX_GAMES) -> list[dict]:
    """Finished games for ``username``, newest first, straight from Lichess.

    One request per audit run (not per game). Ongoing games are excluded --
    a half-played game has no result to convert."""
    path = (
        f"/api/games/user/{urllib.parse.quote(username)}"
        f"?max={int(max_games)}&moves=true&sort=dateDesc"
    )
    rows: list[dict] = []
    resp = _export_stream(path)
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn line -- never crash the audit
    finally:
        try:
            resp.close()
        except Exception:
            pass
    return rows


def parse_game(raw: dict, username: str) -> dict | None:
    """Normalise one export row into the fields the audit needs.

    Returns ``None`` for anything unauditable: a different player's game, a
    non-standard variant, an unfinished game, or one with no moves (aborted
    before either side played)."""
    gid = raw.get("id")
    if not gid or not _ID_RE.match(str(gid)):
        return None
    if (raw.get("variant") or "standard") != "standard":
        return None
    status = raw.get("status") or ""
    if status in ("created", "started"):
        return None
    players = raw.get("players") or {}

    def _side(side: str) -> dict:
        p = players.get(side) or {}
        user = p.get("user") or {}
        name = user.get("name")
        if not name and p.get("aiLevel") is not None:
            name = f"Stockfish level {p['aiLevel']}"
        return {"name": name, "rating": p.get("rating")}

    white, black = _side("white"), _side("black")
    lower = username.lower()
    if (white["name"] or "").lower() == lower:
        our_color, us, them = chess.WHITE, white, black
    elif (black["name"] or "").lower() == lower:
        our_color, us, them = chess.BLACK, black, white
    else:
        return None

    sans = (raw.get("moves") or "").split()
    if not sans:
        return None
    board = chess.Board()
    moves: list[str] = []
    for san in sans:
        try:
            mv = board.parse_san(san)
        except Exception:
            break  # truncated/odd export -- audit the prefix we can trust
        moves.append(mv.uci())
        board.push(mv)
    if not moves:
        return None

    winner = raw.get("winner")
    if status in ("aborted", "noStart"):
        outcome = "abort"
    elif winner is None:
        outcome = "draw"
    elif (winner == "white") == (our_color == chess.WHITE):
        outcome = "win"
    else:
        outcome = "loss"
    ms = raw.get("lastMoveAt") or raw.get("createdAt")
    return {
        "game_id": gid,
        "url": f"https://lichess.org/{gid}",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(ms) / 1000))
        if ms else None,
        "opponent": them["name"],
        "opponent_rating": them["rating"],
        "our_rating": us["rating"],
        "rated": bool(raw.get("rated")),
        "speed": raw.get("speed"),
        "our_color": "white" if our_color == chess.WHITE else "black",
        "outcome": outcome,
        "status": status,
        "moves": moves,
    }


# --------------------------------------------------------------------------- #
# Analysis cache (one JSON per game; re-runs are incremental)
# --------------------------------------------------------------------------- #
def cache_path(game_id: str, cache_dir: str | None = None) -> str:
    return os.path.join(cache_dir or _default_cache_dir(), f"{game_id}.json")


def load_analysis(game_id: str, depth: int, n_moves: int,
                  cache_dir: str | None = None) -> list[dict] | None:
    """Cached per-position evaluations, or ``None`` when this game must be
    (re-)analysed: no cache, a different depth, or a truncated/torn file."""
    path = cache_path(game_id, cache_dir)
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("schema") != SCHEMA or int(doc.get("depth") or 0) != int(depth):
        return None
    evals = doc.get("evals")
    if not isinstance(evals, list) or len(evals) != n_moves + 1:
        return None
    return evals


def save_analysis(game_id: str, depth: int, moves: list[str], evals: list[dict],
                  cache_dir: str | None = None) -> None:
    path = cache_path(game_id, cache_dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, {
        "schema": SCHEMA,
        "game_id": game_id,
        "depth": int(depth),
        "moves": moves,
        "evals": evals,
    })


def _terminal_eval(board: chess.Board) -> dict | None:
    """Positions with no legal move never reach the engine: Stockfish has
    nothing to search and the value is known exactly."""
    if board.is_checkmate():
        # Convention (matches python-chess): the score is from the side to
        # move's view, and ``mate == 0`` means *this* side has been mated.
        return {"cp": -sf.MATE_VALUE_CP, "mate": 0, "best": None}
    if not any(board.legal_moves):
        return {"cp": 0, "mate": None, "best": None}  # stalemate
    return None


def analyse_games(games: list[dict], depth: int, workers: int,
                  cache_dir: str | None = None,
                  progress: bool = True) -> dict[str, list[dict]]:
    """Evaluate every position of every uncached game, in parallel.

    One multipv-1 search per position yields both the evaluation *and* the
    best move, so the post-mortem gets the opponent's refutation of each of
    our moves for free -- no second pass. Results are cached per game."""
    out: dict[str, list[dict]] = {}
    todo: list[dict] = []
    for g in games:
        cached = load_analysis(g["game_id"], depth, len(g["moves"]), cache_dir)
        if cached is not None:
            out[g["game_id"]] = cached
        else:
            todo.append(g)
    if not todo:
        return out

    # Flatten every position of every game into one parallel batch: games are
    # short and uneven, positions are uniform work.
    boards: list[chess.Board] = []
    index: list[tuple[str, int]] = []
    terminal: dict[tuple[str, int], dict] = {}
    for g in todo:
        board = chess.Board()
        states = [board.copy(stack=False)]
        for uci in g["moves"]:
            board.push(chess.Move.from_uci(uci))
            states.append(board.copy(stack=False))
        for i, b in enumerate(states):
            term = _terminal_eval(b)
            if term is not None:
                terminal[(g["game_id"], i)] = term
            else:
                boards.append(b)
                index.append((g["game_id"], i))
    if progress:
        print(f"[audit] analysing {len(boards)} positions from {len(todo)} "
              f"new games at depth {depth} ({workers} engines)...", flush=True)
    scored: dict[tuple[str, int], dict] = {}
    t0 = time.time()
    with sf.EnginePool(size=workers) as pool:
        chunk = max(1, workers * 32)
        done = 0
        for start in range(0, len(boards), chunk):
            part = boards[start:start + chunk]
            tops = pool.top_moves_many(part, depth=depth, k=1, pv_len=1)
            for (key, top) in zip(index[start:start + chunk], tops):
                if top:
                    scored[key] = {"cp": top[0].cp, "mate": top[0].mate,
                                   "best": top[0].move.uci()}
                else:
                    scored[key] = {"cp": 0, "mate": None, "best": None}
            done += len(part)
            if progress:
                rate = done / max(1e-6, time.time() - t0)
                print(f"[audit]   {done}/{len(boards)} positions "
                      f"({rate:.0f}/s)", flush=True)
    for g in todo:
        evals = [
            terminal.get((g["game_id"], i))
            or scored.get((g["game_id"], i), {"cp": 0, "mate": None, "best": None})
            for i in range(len(g["moves"]) + 1)
        ]
        save_analysis(g["game_id"], depth, g["moves"], evals, cache_dir)
        out[g["game_id"]] = evals
    return out


# --------------------------------------------------------------------------- #
# Per-game finishing facts (pure python -- recomputed from the cache each run)
# --------------------------------------------------------------------------- #
def _bucket(cp: int) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= cp < hi:
            return name
    return "crushing"


def _mate_against_mover(ev: dict) -> bool:
    """True when the side to move in this position has a forced mate."""
    m = ev.get("mate")
    return isinstance(m, int) and m > 0


def _mate_in_one_moves(board: chess.Board) -> list[chess.Move]:
    out = []
    for mv in board.legal_moves:
        board.push(mv)
        mates = board.is_checkmate()
        board.pop()
        if mates:
            out.append(mv)
    return out


def _allows_mate_in_one(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    try:
        return bool(_mate_in_one_moves(board))
    finally:
        board.pop()


def _classify_severe(board: chess.Board, move: chess.Move, pre: dict, post: dict,
                     had_mate_in_one: bool) -> str:
    """Name the failure behind one severe blunder.

    ``pre`` is the evaluation before the move (bot to move) and ``post`` the
    one after it (opponent to move), both as stored in the cache."""
    if _mate_against_mover(post) and not (
        isinstance(pre.get("mate"), int) and pre["mate"] <= 0
    ):
        return "allowed_mate"          # walked into a forced mate that wasn't there
    board.push(move)
    try:
        stalemate = board.is_stalemate()
        best_reply = post.get("best")
        victim = 0
        if best_reply:
            try:
                reply = chess.Move.from_uci(best_reply)
            except ValueError:
                reply = None
            if reply is not None and board.is_capture(reply):
                piece = board.piece_at(reply.to_square)
                victim = _PIECE_VALUE.get(piece.piece_type, 0) if piece else 1
    finally:
        board.pop()
    if stalemate:
        return "stalemate_thrown"      # a draw handed over, usually while ahead
    if had_mate_in_one:
        return "missed_mate"
    if victim >= 3:
        return "hung_piece"
    if victim >= 1:
        return "dropped_pawn"
    return "other"


def game_facts(game: dict, evals: list[dict]) -> dict:
    """Everything the report needs about one analysed game.

    Walks the game once with python-chess alongside the cached evaluations.
    Centipawn losses use the same definition as the bench's blunder scorer:
    the position's value before the move minus its value after, both from the
    mover's point of view."""
    our_white = game["our_color"] == "white"
    our_colour = chess.WHITE if our_white else chess.BLACK
    board = chess.Board()
    peak_cp = None
    scored = blunders = severe = 0
    mate_offered = mate_delivered = 0
    walked_into_mate = walked_into_avoidable = 0
    by_bucket: dict[str, dict[str, int]] = {}
    taxonomy: Counter = Counter()
    worst: list[dict] = []
    for i, uci in enumerate(game["moves"]):
        move = chess.Move.from_uci(uci)
        if board.turn != our_colour:
            board.push(move)
            continue
        pre_ev, post_ev = evals[i], evals[i + 1]
        pre = int(pre_ev.get("cp") or 0)                 # bot to move: our view
        post = -int(post_ev.get("cp") or 0)              # opponent to move: flip
        if peak_cp is None or pre > peak_cp:
            peak_cp = pre
        cp_loss = max(0, pre - post)
        bucket = by_bucket.setdefault(
            _bucket(pre), {"moves": 0, "blunders": 0, "severe": 0}
        )
        scored += 1
        bucket["moves"] += 1
        mates = _mate_in_one_moves(board)
        had_mate = bool(mates)
        if had_mate:
            mate_offered += 1
            if move in mates:
                mate_delivered += 1
        if _allows_mate_in_one(board, move):
            walked_into_mate += 1
            if any(not _allows_mate_in_one(board, alt)
                   for alt in board.legal_moves if alt != move):
                walked_into_avoidable += 1
        if cp_loss >= BLUNDER_CP:
            blunders += 1
            bucket["blunders"] += 1
        if cp_loss >= SEVERE_BLUNDER_CP:
            severe += 1
            bucket["severe"] += 1
            kind = _classify_severe(board, move, pre_ev, post_ev, had_mate)
            taxonomy[kind] += 1
            worst.append({"ply": i + 1, "move": uci, "cp_loss": cp_loss,
                          "pre_cp": pre, "kind": kind})
        board.push(move)
    # Final position: it may still be our turn (we were mated, or resigned).
    if board.turn == our_colour:
        final = int(evals[len(game["moves"])].get("cp") or 0)
        if peak_cp is None or final > peak_cp:
            peak_cp = final
    peak_cp = peak_cp if peak_cp is not None else 0
    facts = {
        "game_id": game["game_id"],
        "url": game["url"],
        "ts": game["ts"],
        "opponent": game["opponent"],
        "opponent_rating": game["opponent_rating"],
        "our_rating": game["our_rating"],
        "rated": game["rated"],
        "speed": game["speed"],
        "our_color": game["our_color"],
        "outcome": game["outcome"],
        "status": game["status"],
        # A game id is not evidence of an independent game.  The exact parsed
        # UCI sequence is the replay identity; retain only its fingerprint in
        # the report so the diagnostics stay compact.
        "sequence_id": hashlib.sha256(
            " ".join(game["moves"]).encode("ascii")).hexdigest(),
        "plies": len(game["moves"]),
        "peak_cp": peak_cp,
        "reached_winning": peak_cp >= WINNING_CP,
        "reached_crushing": peak_cp >= CRUSHING_CP,
        "scored_moves": scored,
        "blunders": blunders,
        "severe_blunders": severe,
        "by_bucket": by_bucket,
        "taxonomy": dict(taxonomy),
        "worst_moves": sorted(worst, key=lambda w: -w["cp_loss"])[:3],
        "mate_in_one_offered": mate_offered,
        "mate_in_one_delivered": mate_delivered,
        "walked_into_mate": walked_into_mate,
        "walked_into_mate_avoidable": walked_into_avoidable,
        "final_material": material_balance(board, our_white),
    }
    if game["outcome"] == "draw":
        facts["draw"] = classify_draw(board, game["status"])
    return facts


def classify_draw(board: chess.Board, status: str) -> str:
    """How a drawn game actually ended.

    Lichess's status only says "draw"; the mechanism (was it a repetition we
    walked into, a stalemate we delivered, or a draw we *agreed* to?) has to
    come from the final position."""
    if status == "stalemate" or board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if status == "outoftime":
        return "timeout_vs_insufficient"
    if board.is_fivefold_repetition():
        return "fivefold_repetition"
    if board.is_seventyfive_moves():
        return "seventyfive_moves"
    if board.can_claim_threefold_repetition():
        return "threefold_repetition"
    if board.can_claim_fifty_moves():
        return "fifty_move_rule"
    return "agreement"


# --------------------------------------------------------------------------- #
# Attribution: which checkpoint / policy played each game (task #387 step 3)
# --------------------------------------------------------------------------- #
def policy_key(policy: dict | None) -> str:
    """A short, stable label for one serving configuration, so the report can
    be sliced by "the flags that were live" without storing a key per game."""
    if not policy:
        return "unknown"
    parts = ["always_score" if policy.get("always_score") else "greedy"]
    guards = policy.get("finishing_guards")
    parts.append(f"guards={guards or 'none'}")
    if policy.get("opening_variance"):
        parts.append("ovar")
    return "+".join(parts)


def load_attribution(run_id: str = RUN_ID, dir: str | None = None) -> dict[str, dict]:
    """game_id -> {checkpoint_id, policy, policy_key} from the bridge's own
    append-only bench log. Games finished before attribution was recorded
    simply have no entry and are reported as ``unattributed``."""
    out: dict[str, dict] = {}
    for row in run_status.load_bench(run_id, dir):
        if row.get("event") != "game_finished" or not row.get("game_id"):
            continue
        policy = row.get("policy") if isinstance(row.get("policy"), dict) else None
        if not row.get("checkpoint_id") and not policy:
            continue
        out[row["game_id"]] = {
            "checkpoint_id": row.get("checkpoint_id"),
            "policy": policy,
            "policy_key": policy_key(policy),
        }
    return out


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _sequence_id(fact: dict) -> str:
    """Return a stable sequence identity, including a safe legacy fallback."""
    return fact.get("sequence_id") or f"legacy-game:{fact['game_id']}"


def _opponent_id(fact: dict) -> str:
    """A stable cluster label for one opponent, not a rating bucket."""
    name = fact.get("opponent")
    return str(name).casefold() if name else "unknown-opponent"


def _sequence_groups(facts: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for fact in facts:
        groups[_sequence_id(fact)].append(fact)
    return dict(groups)


def _metric_signature(fact: dict) -> tuple:
    """Values that must agree before two sequences are interchangeable."""
    return (
        fact.get("outcome"),
        bool(fact.get("reached_winning")),
        bool(fact.get("reached_crushing")),
        int(fact.get("mate_in_one_delivered") or 0),
        int(fact.get("mate_in_one_offered") or 0),
        int(fact.get("blunders") or 0),
        int(fact.get("severe_blunders") or 0),
        int(fact.get("scored_moves") or 0),
    )


def _deduplicated_facts(
    facts: list[dict], *, within_opponent: bool = False,
) -> list[dict]:
    """One reproducible representative per equivalent bot observation.

    The public diagnostic counts move-only sequences.  Metric de-duplication is
    intentionally stricter: bot colour and every reported metric must also
    agree.  Otherwise the same UCI text could mean a win as White and a loss as
    Black, or two games with conflicting terminal outcomes, and choosing either
    row would make the adjusted estimate arbitrary.  Opponent-clustered bands
    additionally deduplicate *within* each opponent so a line seen against two
    different opponents is never assigned to one of them by accident.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for fact in facts:
        key = (
            _sequence_id(fact),
            fact.get("our_color"),
            _metric_signature(fact),
        )
        if within_opponent:
            key += (_opponent_id(fact),)
        groups[key].append(fact)
    return [
        min(rows, key=lambda f: (f.get("ts") or "", f["game_id"]))
        for _, rows in sorted(groups.items(), key=lambda pair: repr(pair[0]))
    ]


def _metric_totals(facts: list[dict]) -> dict[str, tuple[float, int]]:
    """Numerator/denominator pairs whose observations are whole games.

    Blunder and mate denominators remain move/chance counts, but bootstrap
    sampling always selects *games* (or opponent clusters), never individual
    moves/chances.  That avoids quietly claiming within-game independence.
    """
    eligible = [f for f in facts if f["outcome"] != "abort"]
    reached = [f for f in facts if f["reached_winning"]]
    crushed = [f for f in facts if f["reached_crushing"]]
    return {
        "win_rate": (
            sum(1 for f in eligible if f["outcome"] == "win"),
            len(eligible),
        ),
        "draw_rate": (
            sum(1 for f in eligible if f["outcome"] == "draw"),
            len(eligible),
        ),
        "loss_rate": (
            sum(1 for f in eligible if f["outcome"] == "loss"),
            len(eligible),
        ),
        "outcome_score": (
            sum(1.0 if f["outcome"] == "win" else 0.5
                if f["outcome"] == "draw" else 0.0 for f in eligible),
            len(eligible),
        ),
        "conversion_rate": (
            sum(1 for f in reached if f["outcome"] == "win"), len(reached)),
        "crushing_conversion_rate": (
            sum(1 for f in crushed if f["outcome"] == "win"), len(crushed)),
        "mate_conversion_rate": (
            sum(f["mate_in_one_delivered"] for f in facts),
            sum(f["mate_in_one_offered"] for f in facts),
        ),
        "blunder_rate": (
            sum(f["blunders"] for f in facts),
            sum(f["scored_moves"] for f in facts),
        ),
        "severe_blunder_rate": (
            sum(f["severe_blunders"] for f in facts),
            sum(f["scored_moves"] for f in facts),
        ),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    values.sort()
    return round(values[round((len(values) - 1) * percentile)], 4)


def _bootstrap_intervals(
    facts: list[dict], *, cluster_by_opponent: bool,
) -> dict[str, dict]:
    """Return deterministic 95% bootstrap intervals for audit rate metrics."""
    if cluster_by_opponent:
        clusters: dict[str, list[dict]] = defaultdict(list)
        for fact in facts:
            clusters[_opponent_id(fact)].append(fact)
        units = [clusters[key] for key in sorted(clusters)]
    else:
        units = [[fact] for fact in sorted(
            facts, key=lambda f: (_sequence_id(f), f["game_id"]))]

    totals = _metric_totals(facts)
    contributing_units = {
        name: sum(1 for unit in units if _metric_totals(unit)[name][1])
        for name in totals
    }
    samples: dict[str, list[float]] = {name: [] for name in totals}
    seed_text = "|".join(
        f"{_sequence_id(f)}:{_opponent_id(f)}:{f['game_id']}"
        for f in sorted(facts, key=lambda f: (_sequence_id(f), f["game_id"]))
    )
    seed = int(hashlib.sha256(
        f"{'opponent' if cluster_by_opponent else 'sequence'}|{seed_text}"
        .encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [
            fact for _ in range(len(units)) for fact in rng.choice(units)
        ]
        for name, (num, den) in _metric_totals(sampled).items():
            if den:
                samples[name].append(num / den)

    out = {}
    for name, (num, den) in totals.items():
        contributing = contributing_units[name]
        values = samples[name]
        if not den:
            status = "no_observations"
        elif contributing < MIN_BOOTSTRAP_UNITS:
            status = "insufficient_independent_units"
        elif not values or min(values) == max(values):
            status = "no_empirical_variation"
        else:
            status = "ok"
        lower = _percentile(values, 0.025) if status == "ok" else None
        upper = _percentile(values, 0.975) if status == "ok" else None
        out[name] = {
            "estimate": _rate(num, den),
            "lower_95": lower,
            "upper_95": upper,
            "interval_status": status,
            "numerator": round(num, 4),
            "denominator": den,
            "games": len(facts),
            "clusters": len(units),
            "contributing_clusters": contributing,
        }
    return out


def cluster_aware_uncertainty(facts: list[dict]) -> dict:
    """Confidence bands after replay de-duplication and opponent clustering."""
    sequence_unique = _deduplicated_facts(facts)
    opponent_unique = _deduplicated_facts(facts, within_opponent=True)
    return {
        "method": (
            f"deterministic 95% percentile bootstrap (interval unavailable "
            f"below {MIN_BOOTSTRAP_UNITS} contributing independent units or "
            "without empirical variation); equivalent bot-perspective parsed "
            "UCI sequences are deduplicated before sampling (conflicting "
            "roles/results remain separate), and opponent bands deduplicate "
            "within then resample whole normalized-opponent clusters"
        ),
        "sequence_deduplicated": _bootstrap_intervals(
            sequence_unique, cluster_by_opponent=False),
        "opponent_clustered": _bootstrap_intervals(
            opponent_unique, cluster_by_opponent=True),
    }


def sampling_summary(facts: list[dict]) -> dict:
    """Report replay duplication and recurring-opponent concentration."""
    sequences = _sequence_groups(facts)
    repeated = [
        (sequence_id, rows) for sequence_id, rows in sequences.items()
        if len(rows) > 1
    ]
    opponents: dict[str, list[dict]] = defaultdict(list)
    for fact in facts:
        opponents[_opponent_id(fact)].append(fact)
    ranked = sorted(
        opponents.items(),
        key=lambda pair: (-len(pair[1]), pair[0]),
    )
    total = len(facts)
    top = ranked[0] if ranked else None
    top_five = sum(len(rows) for _, rows in ranked[:5])
    return {
        "total_games": total,
        "unique_move_sequences": len(sequences),
        "duplicate_sequence_games": total - len(sequences),
        "repeated_sequence_groups": len(repeated),
        "games_in_repeated_sequences": sum(len(rows) for _, rows in repeated),
        "opponent_clusters": len(opponents),
        "opponent_concentration": {
            "largest_opponent": top[1][0].get("opponent") if top else None,
            "largest_cluster_games": len(top[1]) if top else 0,
            "largest_cluster_share": _rate(len(top[1]), total) if top else None,
            "top_five_games": top_five,
            "top_five_share": _rate(top_five, total),
            "herfindahl_index": round(
                sum((len(rows) / total) ** 2 for rows in opponents.values()), 4
            ) if total else None,
        },
        "repeated_sequences": [
            {
                "sequence_id": sequence_id,
                "games": len(rows),
                "game_ids": sorted(f["game_id"] for f in rows),
                "opponents": sorted({
                    f.get("opponent") or "unknown-opponent" for f in rows
                }),
            }
            for sequence_id, rows in sorted(
                repeated, key=lambda pair: (-len(pair[1]), pair[0]))
        ],
    }


def performance_rating(facts: list[dict]) -> dict:
    """Rating implied by the results, using the standard linear (400-point)
    approximation: average opponent rating + 400 x (wins - losses) / games.
    Rated games with a known opponent rating only."""
    rated = [f for f in facts
             if f["rated"] and f["opponent_rating"] and f["outcome"] != "abort"]
    if not rated:
        return {"games": 0, "opponent_avg_rating": None,
                "score": None, "performance_rating": None}
    wins = sum(1 for f in rated if f["outcome"] == "win")
    losses = sum(1 for f in rated if f["outcome"] == "loss")
    draws = sum(1 for f in rated if f["outcome"] == "draw")
    n = len(rated)
    avg_opp = sum(int(f["opponent_rating"]) for f in rated) / n
    return {
        "games": n,
        "opponent_avg_rating": round(avg_opp),
        "score": round((wins + 0.5 * draws) / n, 4),
        "performance_rating": round(avg_opp + 400 * (wins - losses) / n),
    }


def summarise(facts: list[dict]) -> dict:
    """The metrics block: one dict of finishing numbers for a set of games."""
    n = len(facts)
    wins = sum(1 for f in facts if f["outcome"] == "win")
    losses = sum(1 for f in facts if f["outcome"] == "loss")
    draws = sum(1 for f in facts if f["outcome"] == "draw")
    aborts = sum(1 for f in facts if f["outcome"] == "abort")
    reached = [f for f in facts if f["reached_winning"]]
    crushed = [f for f in facts if f["reached_crushing"]]
    won_reached = sum(1 for f in reached if f["outcome"] == "win")
    won_crushed = sum(1 for f in crushed if f["outcome"] == "win")
    scored = sum(f["scored_moves"] for f in facts)
    blunders = sum(f["blunders"] for f in facts)
    severe = sum(f["severe_blunders"] for f in facts)
    offered = sum(f["mate_in_one_offered"] for f in facts)
    delivered = sum(f["mate_in_one_delivered"] for f in facts)
    buckets: dict[str, dict] = {}
    for f in facts:
        for name, b in f["by_bucket"].items():
            acc = buckets.setdefault(name, {"moves": 0, "blunders": 0, "severe": 0})
            for k in ("moves", "blunders", "severe"):
                acc[k] += b[k]
    for name, acc in buckets.items():
        acc["blunder_rate"] = _rate(acc["blunders"], acc["moves"])
        acc["severe_rate"] = _rate(acc["severe"], acc["moves"])
    taxonomy: Counter = Counter()
    for f in facts:
        taxonomy.update(f["taxonomy"])
    draw_mechanics: Counter = Counter()
    for f in facts:
        if f.get("draw"):
            draw_mechanics[f["draw"]] += 1
    return {
        "games": n,
        "wins": wins, "losses": losses, "draws": draws, "aborts": aborts,
        "plies": sum(f["plies"] for f in facts),
        "rating": performance_rating(facts),
        "conversion": {
            "threshold_cp": WINNING_CP,
            "reached_winning": len(reached),
            "won_from_winning": won_reached,
            "drew_from_winning": sum(1 for f in reached if f["outcome"] == "draw"),
            "lost_from_winning": sum(1 for f in reached if f["outcome"] == "loss"),
            "conversion_rate": _rate(won_reached, len(reached)),
            "crushing_threshold_cp": CRUSHING_CP,
            "reached_crushing": len(crushed),
            "won_from_crushing": won_crushed,
            "crushing_conversion_rate": _rate(won_crushed, len(crushed)),
        },
        "mate_in_one": {
            "offered": offered,
            "delivered": delivered,
            "mate_conversion_rate": _rate(delivered, offered),
            "walked_into": sum(f["walked_into_mate"] for f in facts),
            "walked_into_avoidable": sum(
                f["walked_into_mate_avoidable"] for f in facts),
        },
        "blunders": {
            "scored_moves": scored,
            "blunders": blunders,
            "severe_blunders": severe,
            "blunder_rate": _rate(blunders, scored),
            "severe_blunder_rate": _rate(severe, scored),
            "by_position": {
                name: buckets[name] for name, _, _ in BUCKETS if name in buckets
            },
        },
        "severe_taxonomy": dict(taxonomy.most_common()),
        "draw_mechanics": dict(draw_mechanics.most_common()),
        # Existing fields above are intentionally raw operational totals.
        # These bands answer the different question: how certain are we after
        # repeated games and recurring opponents stop pretending to be new
        # independent evidence?
        "uncertainty": cluster_aware_uncertainty(facts),
    }


def _slice(facts: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for f in facts:
        groups.setdefault(f.get(key) or "unattributed", []).append(f)
    return {name: summarise(rows)
            for name, rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))}


def build_report(facts: list[dict], username: str, depth: int,
                 ratings: dict | None = None) -> dict:
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "username": username,
        "depth": depth,
        "official_ratings": ratings or {},
        "sampling": sampling_summary(facts),
        "overall": summarise(facts),
        "by_checkpoint": _slice(facts, "checkpoint_id"),
        "by_policy": _slice(facts, "policy_key"),
        "draws": [
            {k: f[k] for k in ("game_id", "url", "opponent", "draw",
                               "final_material", "peak_cp", "plies", "status")}
            for f in facts if f.get("draw")
        ],
        "games": [
            {k: f[k] for k in (
                "game_id", "url", "ts", "opponent", "opponent_rating", "rated",
                "speed", "our_color", "outcome", "status", "plies", "peak_cp",
                 "sequence_id",
                "reached_winning", "reached_crushing", "scored_moves",
                "blunders", "severe_blunders", "mate_in_one_offered",
                "mate_in_one_delivered", "walked_into_mate", "final_material",
                "checkpoint_id", "policy_key", "worst_moves",
            ) if k in f}
            for f in facts
        ],
    }


# --------------------------------------------------------------------------- #
# Read side (engine API / monitor / walkthrough quote these)
# --------------------------------------------------------------------------- #
_report_cache: dict = {"path": None, "mtime": None, "doc": None}


def load_report(path: str | None = None) -> dict | None:
    """The last written report, or ``None``. Cached on mtime so the monitor's
    15s poll doesn't re-read (and re-parse) the file every time."""
    path = path or _default_report_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _report_cache["path"] == path and _report_cache["mtime"] == mtime:
        return _report_cache["doc"]
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("schema") != SCHEMA:
        return None
    _report_cache.update(path=path, mtime=mtime, doc=doc)
    return doc


def summary(path: str | None = None) -> dict | None:
    """Headline finishing numbers for the bot monitor: conversion and mate
    conversion next to the win/loss record, cluster-aware uncertainty, plus
    enough provenance (games, depth, when) that a stale audit is obvious."""
    doc = load_report(path)
    if not doc:
        return None
    overall = doc.get("overall") or {}
    conv = overall.get("conversion") or {}
    mate = overall.get("mate_in_one") or {}
    blunders = overall.get("blunders") or {}
    rating = overall.get("rating") or {}
    sampling = doc.get("sampling") or {}
    return {
        "generated_at": doc.get("generated_at"),
        "depth": doc.get("depth"),
        "games": overall.get("games"),
        "conversion_rate": conv.get("conversion_rate"),
        "reached_winning": conv.get("reached_winning"),
        "won_from_winning": conv.get("won_from_winning"),
        "threshold_cp": conv.get("threshold_cp"),
        "mate_conversion_rate": mate.get("mate_conversion_rate"),
        "mate_offered": mate.get("offered"),
        "mate_delivered": mate.get("delivered"),
        "blunder_rate": blunders.get("blunder_rate"),
        "severe_blunder_rate": blunders.get("severe_blunder_rate"),
        "performance_rating": rating.get("performance_rating"),
        "rated_games": rating.get("games"),
        "unique_move_sequences": sampling.get("unique_move_sequences"),
        "repeated_sequence_groups": sampling.get("repeated_sequence_groups"),
        "opponent_clusters": sampling.get("opponent_clusters"),
        "uncertainty": overall.get("uncertainty"),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * float(x):.0f}%"


def _interval(metric: dict) -> str:
    lo, hi = metric.get("lower_95"), metric.get("upper_95")
    if lo is None or hi is None:
        return "95% interval unavailable"
    return f"95% interval {_pct(lo)}-{_pct(hi)}"


def print_report(doc: dict) -> None:
    o = doc["overall"]
    conv, mate = o["conversion"], o["mate_in_one"]
    bl, rating = o["blunders"], o["rating"]
    sampling = doc.get("sampling") or {}
    confidence = o.get("uncertainty") or {}
    dedup = confidence.get("sequence_deduplicated") or {}
    clustered = confidence.get("opponent_clustered") or {}
    print(f"\n== Lichess audit: {doc['username']} "
          f"({o['games']} games, depth {doc['depth']}) ==")
    if sampling:
        concentration = sampling["opponent_concentration"]
        print(
            f"  independence   : {sampling['unique_move_sequences']} unique move "
            f"sequences; {sampling['repeated_sequence_groups']} replay groups "
            f"cover {sampling['games_in_repeated_sequences']} games; "
            f"{sampling['opponent_clusters']} opponents"
        )
        print(
            f"  concentration  : largest opponent "
            f"{concentration['largest_opponent'] or 'n/a'} = "
            f"{concentration['largest_cluster_games']} games "
            f"({_pct(concentration['largest_cluster_share'])}); top five = "
            f"{_pct(concentration['top_five_share'])}"
        )
    print(f"  record         : W{o['wins']}/D{o['draws']}/L{o['losses']} "
          f"(+{o['aborts']} aborted), {o['plies']} plies")
    if rating["games"]:
        official = doc.get("official_ratings") or {}
        off = ", ".join(f"{k} {v}" for k, v in sorted(official.items())) or "n/a"
        print(f"  performance    : {rating['performance_rating']} over "
              f"{rating['games']} rated games (avg opponent "
              f"{rating['opponent_avg_rating']}, score {_pct(rating['score'])}); "
              f"official: {off}")
    print(f"  conversion     : {_pct(conv['conversion_rate'])} of "
          f"{conv['reached_winning']} games reaching +{conv['threshold_cp']} were "
          f"won (D{conv['drew_from_winning']}/L{conv['lost_from_winning']}); "
          f"from +{conv['crushing_threshold_cp']}: "
          f"{_pct(conv['crushing_conversion_rate'])} of {conv['reached_crushing']}")
    print(f"  mate in one    : {_pct(mate['mate_conversion_rate'])} delivered "
          f"({mate['delivered']}/{mate['offered']} chances); walked into one "
          f"{mate['walked_into']}x ({mate['walked_into_avoidable']} avoidable)")
    print(f"  blunders       : {_pct(bl['blunder_rate'])} of {bl['scored_moves']} "
          f"moves lost >={BLUNDER_CP}cp; severe: "
          f"{_pct(bl['severe_blunder_rate'])}")
    if dedup and clustered:
        print(
            "  dedup confidence: "
            f"score {_pct(dedup['outcome_score']['estimate'])} "
            f"({_interval(dedup['outcome_score'])}); conversion "
            f"{_pct(dedup['conversion_rate']['estimate'])} "
            f"({_interval(dedup['conversion_rate'])}); blunders "
            f"{_pct(dedup['blunder_rate']['estimate'])} "
            f"({_interval(dedup['blunder_rate'])})"
        )
        print(
            "  by-opponent CI : "
            f"score {_interval(clustered['outcome_score'])}; conversion "
            f"{_interval(clustered['conversion_rate'])}; blunders "
            f"{_interval(clustered['blunder_rate'])}"
        )
    for name, b in bl["by_position"].items():
        print(f"      {name:<9}: {_pct(b['blunder_rate'])} blunder / "
              f"{_pct(b['severe_rate'])} severe over {b['moves']} moves")
    if o["severe_taxonomy"]:
        print("  severe kinds   : " + ", ".join(
            f"{k} {v}" for k, v in o["severe_taxonomy"].items()))
    if o["draw_mechanics"]:
        print("  draws          : " + ", ".join(
            f"{k} {v}" for k, v in o["draw_mechanics"].items()))
    for label, key in (("by checkpoint", "by_checkpoint"), ("by policy", "by_policy")):
        groups = doc.get(key) or {}
        if len(groups) <= 1:
            continue
        print(f"  {label}:")
        for name, m in groups.items():
            c = m["conversion"]
            print(f"      {name}: {m['games']} games, "
                  f"W{m['wins']}/D{m['draws']}/L{m['losses']}, conversion "
                  f"{_pct(c['conversion_rate'])} of {c['reached_winning']}")


def run_audit(username: str | None = None, max_games: int = DEFAULT_MAX_GAMES,
              depth: int = DEFAULT_DEPTH, workers: int = DEFAULT_WORKERS,
              cache_dir: str | None = None, report_path: str | None = None,
              write: bool = True, progress: bool = True,
              checkpoint: str | None = None, policy: str | None = None) -> dict:
    """Fetch -> analyse (cached) -> attribute -> summarise -> write.

    ``checkpoint``/``policy`` narrow the report to the games served by one
    model or one serving configuration. A narrowed report describes a slice,
    not the account, so it is never written to the shared report path."""
    user = resolve_username(username)
    if not user:
        raise SystemExit(
            "no Lichess account to audit: run the bot once, or pass --user")
    raw = fetch_games(user, max_games)
    games = [g for g in (parse_game(r, user) for r in raw) if g]
    if progress:
        print(f"[audit] {len(games)} auditable games of {len(raw)} exported "
              f"for {user}", flush=True)
    if not games:
        raise SystemExit(f"no finished games found for {user}")
    evals = analyse_games(games, depth, workers, cache_dir, progress)
    attribution = load_attribution()
    facts = []
    for g in games:
        f = game_facts(g, evals[g["game_id"]])
        attr = attribution.get(g["game_id"]) or {}
        f["checkpoint_id"] = attr.get("checkpoint_id")
        f["policy_key"] = attr.get("policy_key")
        facts.append(f)
    if checkpoint or policy:
        kept = [f for f in facts
                if (not checkpoint or f["checkpoint_id"] == checkpoint)
                and (not policy or f["policy_key"] == policy)]
        if progress:
            print(f"[audit] slice: {len(kept)} of {len(facts)} games match "
                  f"checkpoint={checkpoint or '*'} policy={policy or '*'}",
                  flush=True)
        if not kept:
            raise SystemExit("no games match that slice")
        facts, write = kept, False
    doc = run_status.load_run(RUN_ID) or {}
    report = build_report(facts, user, depth, doc.get("ratings"))
    if write:
        path = report_path or _default_report_path()
        write_json_atomic(path, report)
        if progress:
            print(f"[audit] wrote {path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m chess_trainer.lichess_audit",
        description="Audit the Lichess bot's games for finishing ability "
                    "(conversion, mate delivery, blunders by position).")
    ap.add_argument("--user", default=None,
                    help="Lichess account to audit (default: the bot's)")
    ap.add_argument("--max", type=int, default=DEFAULT_MAX_GAMES,
                    help=f"games to export (default {DEFAULT_MAX_GAMES})")
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH,
                    help=f"Stockfish depth (default {DEFAULT_DEPTH}); changing "
                         "it invalidates the analysis cache")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"parallel engines (default {DEFAULT_WORKERS})")
    ap.add_argument("--checkpoint", default=None,
                    help="only report games served by this checkpoint id")
    ap.add_argument("--policy", default=None,
                    help="only report games served under this policy key")
    ap.add_argument("--no-write", action="store_true",
                    help="print the report without writing it to disk")
    ap.add_argument("--json", action="store_true",
                    help="print the full report as JSON")
    args = ap.parse_args(argv)

    report = run_audit(
        username=args.user, max_games=args.max, depth=args.depth,
        workers=args.workers, write=not args.no_write,
        checkpoint=args.checkpoint, policy=args.policy,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
