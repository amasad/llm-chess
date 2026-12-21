"""
conversion_corpus -- the won positions the engine keeps failing to finish (task #411)
=====================================================================================

The Lichess conversion audit (:mod:`chess_trainer.lichess_audit`) found that the
engine's decisive weakness is not move quality in general but **finishing**:
only ~56% of the games it reached +300 in were won, only ~60% of its mate-in-one
chances were taken, and its severe-blunder rate is *highest* when it is already
crushing. Every training pool this project has ever used -- SFT corpora, random
openings, the on-policy harvest -- is dominated by balanced middlegames, so the
won-position bucket is a rounding error in them. This module builds a pool that
is *only* that bucket, so the conversion RL lane trains on the distribution the
audit indicts.

Where the positions come from (both are real play, no synthetic openings):

* **the bot's own Lichess games** -- fetched read-only through the audit's
  export path and evaluated with the audit's cached, fixed-depth Stockfish
  analysis, so a position's ``pre_cp`` here is the same number the audit
  bucketed;
* **shipped-policy self-play** -- the archived per-game move lists of the
  always-score (argmax-legal on every ply) wide benches, which is the policy
  that actually ships. Those archives are replayed and analysed through the very
  same cache, keyed by a synthetic game id.

Every position kept satisfies: the engine is to move, Stockfish's evaluation
from its point of view is at least ``WINNING_CP``, the position is not terminal,
and there is a real choice to make (more than one legal move). Each row records
which stratum it belongs to, so training can be stratified rather than swamped
by the most common one:

* ``winning``  -- +300 up to +900 (a piece up: should win, often doesn't);
* ``crushing`` -- +900 and beyond (the bucket where the audit found the *worst*
  severe-blunder rate);
* ``mate``     -- Stockfish sees a forced mate for the engine (the mate-delivery
  failure the audit measured directly).

Build it (incremental -- the per-game analysis cache makes a re-run cheap)::

    PYTHONPATH=chess-trainer python -m chess_trainer.conversion_corpus

The slice is mirrored to object storage under a ``datasets.json`` pointer like
every other built dataset, so it survives the gitignored ``artifacts/`` tree
being wiped between tasks.
"""

from __future__ import annotations

import glob
import json
import os
import random
import time

import chess

from chess_trainer import bench_forensics, dataset_registry, lichess_audit
from chess_trainer.config import CONFIG, Config
from chess_trainer.pointer_file import write_json_atomic


SCHEMA = "conversion-positions/1"
DATASET_KEY = os.environ.get("CONVERSION_CORPUS_KEY", "conversion_positions_v1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ART = os.path.normpath(os.path.join(_HERE, "..", "artifacts"))

# Thresholds come from the audit, not from a second copy: the corpus, the reward
# and the verdict all have to mean the same thing by "winning" and "crushing".
WINNING_CP = lichess_audit.WINNING_CP
CRUSHING_CP = lichess_audit.CRUSHING_CP

STRATA = ("winning", "crushing", "mate")

# Which archived bench games count as "shipped-policy self-play": the
# always-score arms (argmax-legal on every ply), which is what the app serves.
DEFAULT_ARCHIVES = os.path.join(_ART, "runs", "widebench_argmax*.games.archive.jsonl")


def default_path() -> str:
    return os.environ.get(
        "CONVERSION_CORPUS", os.path.join(_ART, "conversion_positions.jsonl"))


def _meta_path(jsonl_path: str) -> str:
    return f"{os.path.splitext(jsonl_path)[0]}.meta.json"


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def games_from_lichess(username: str | None, max_games: int) -> list[dict]:
    """Auditable finished games of the bot account, in the audit's own shape."""
    user = lichess_audit.resolve_username(username)
    if not user:
        print("[corpus] no Lichess account resolved -- skipping the bot-games source")
        return []
    raw = lichess_audit.fetch_games(user, max_games)
    games = [g for g in (lichess_audit.parse_game(r, user) for r in raw) if g]
    print(f"[corpus] lichess: {len(games)} auditable games of {len(raw)} exported "
          f"for {user}")
    for g in games:
        g["source"] = "lichess"
    return games


def games_from_archives(patterns: str) -> list[dict]:
    """Archived bench games (shipped-policy self-play) in the audit's shape.

    ``patterns`` is a comma-separated list of globs. Each record needs a move
    list; the synthetic ``game_id`` is stable across runs so the analysis cache
    keeps working.

    The dicts carry every key :func:`lichess_audit.game_facts` reads, so bench
    archives can go through the audit's blunder-by-eval-bucket pass too, not
    only this module's extraction. The Lichess-only fields (url, timestamps,
    opponent ratings) are ``None``: a bench game has no opponent rating, which
    also keeps these games out of ``performance_rating``. Draw *mechanisms* for
    bench games stay ``bench_forensics``' job -- the audit's ``classify_draw``
    only sees the final position, so a ply-cap draw would read as "agreement".
    """
    games: list[dict] = []
    for pattern in [p.strip() for p in patterns.split(",") if p.strip()]:
        for path in sorted(glob.glob(pattern)):
            label = os.path.basename(path).split(".")[0]
            ckpt, recs = bench_forensics.load_records(path)
            kept = 0
            for i, rec in enumerate(recs):
                moves = rec.get("moves")
                if not moves:
                    continue
                white = rec.get("model_is_white")
                if white is None:
                    white = int(rec.get("game_index", i)) % 2 == 0
                idx = int(rec.get("game_index", i))
                games.append({
                    "game_id": f"bench_{label}_{idx}",
                    "url": None,
                    "ts": None,
                    "opponent": f"stockfish (bench {label})",
                    "opponent_rating": None,
                    "our_rating": None,
                    "rated": False,
                    "speed": "bench",
                    "our_color": "white" if white else "black",
                    "outcome": rec.get("result"),
                    "status": ("forfeit" if rec.get("forfeit_ply") is not None
                               else "bench"),
                    "moves": list(moves),
                    "source": "bench",
                    "bench": label,
                    "checkpoint": ckpt,
                })
                kept += 1
            print(f"[corpus] archive {os.path.basename(path)}: {kept} replayable games "
                  f"({ckpt or 'no header'})")
    return games


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def _stratum(ev: dict) -> str | None:
    """Which won-position stratum this evaluation belongs to (mover's view)."""
    mate = ev.get("mate")
    if isinstance(mate, int) and mate > 0:
        return "mate"
    cp = ev.get("cp")
    if not isinstance(cp, int):
        return None
    if cp >= CRUSHING_CP:
        return "crushing"
    if cp >= WINNING_CP:
        return "winning"
    return None


def extract_rows(games: list[dict], evals: dict[str, list[dict]]) -> list[dict]:
    """Every won position the engine actually had to move in, deduped by FEN.

    Rows carry replay fingerprints when enough source provenance exists.  The
    frozen live conversion gate uses those identities to keep exact games and
    repeated deterministic opponent lines out of training, not merely its one
    selected FEN.
    """
    from chess_trainer import conversion_gate

    rows: list[dict] = []
    seen: set[str] = set()
    for g in games:
        game_evals = evals.get(g["game_id"])
        if not game_evals:
            continue
        our_color = chess.WHITE if g["our_color"] == "white" else chess.BLACK
        board = chess.Board()
        for ply, uci in enumerate(g["moves"]):
            if board.turn == our_color and ply < len(game_evals):
                ev = game_evals[ply] or {}
                stratum = _stratum(ev)
                fen = board.fen()
                if (
                    stratum is not None
                    and fen not in seen
                    and not board.is_game_over()
                    and len(list(board.legal_moves)) > 1
                ):
                    seen.add(fen)
                    history = list(g["moves"][:ply])
                    rows.append({
                        "fen": fen,
                        "pre_cp": ev.get("cp"),
                        "mate": ev.get("mate"),
                        "best": ev.get("best"),
                        "played": uci,
                        "stratum": stratum,
                        "source": g.get("source", "?"),
                        "game_id": g["game_id"],
                        "ply": ply,
                        "history_uci": history,
                        "position_fingerprint": conversion_gate.position_fingerprint(fen),
                        "source_game_fingerprint": conversion_gate.game_fingerprint(
                            g["moves"], g["our_color"]
                        ),
                        "opponent_line_fingerprint":
                            conversion_gate.opponent_line_fingerprint(
                                history, g["our_color"], g.get("opponent")
                            ),
                    })
            board.push(chess.Move.from_uci(uci))
    return rows


def _counts(rows: list[dict], key: str) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[str(r.get(key))] = out.get(str(r.get(key)), 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(
    path: str | None = None,
    *,
    username: str | None = None,
    max_games: int = lichess_audit.DEFAULT_MAX_GAMES,
    archives: str | None = None,
    depth: int = lichess_audit.DEFAULT_DEPTH,
    workers: int = lichess_audit.DEFAULT_WORKERS,
    push: bool = True,
) -> dict:
    """Fetch -> analyse (cached) -> extract -> write the corpus + its meta."""
    path = path or default_path()
    games = games_from_lichess(username, max_games)
    games += games_from_archives(archives if archives is not None else DEFAULT_ARCHIVES)
    if not games:
        raise SystemExit("no source games found -- nothing to build")
    # Analyse in game-sized slices: analyse_games only writes its per-game cache
    # once a whole batch finishes, so a build that is interrupted (the 5-minute
    # shell budget, a workflow restart) keeps everything up to the last slice
    # instead of starting over.
    batch = max(1, int(os.environ.get("CONVERSION_ANALYSE_BATCH", "10")))
    evals: dict[str, list[dict]] = {}
    for start in range(0, len(games), batch):
        evals.update(
            lichess_audit.analyse_games(games[start:start + batch], depth, workers))
        print(f"[corpus] analysed {min(start + batch, len(games))}/{len(games)} games")
    rows = extract_rows(games, evals)
    # The live failure pack is an evaluation holdout.  If it has already been
    # frozen, exclude its positions, complete source games, exact replays and
    # deterministic opponent lines before any corpus is persisted.
    from chess_trainer import conversion_gate

    if os.path.exists(conversion_gate.DEFAULT_PACK_PATH):
        rows, removed = conversion_gate.exclude_holdouts(
            rows, conversion_gate.load_pack()
        )
        if any(removed.values()):
            print(f"[corpus] live conversion holdout removed: {removed}")
    if not rows:
        raise SystemExit("no won positions found in the source games")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    meta = {
        "schema": SCHEMA,
        "rows": len(rows),
        "depth": depth,
        "winning_cp": WINNING_CP,
        "crushing_cp": CRUSHING_CP,
        "games": len(games),
        "by_stratum": _counts(rows, "stratum"),
        "by_source": _counts(rows, "source"),
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json_atomic(_meta_path(path), meta)
    print(f"[corpus] wrote {len(rows)} won positions to {path}")
    print(f"[corpus] by stratum: {meta['by_stratum']}  by source: {meta['by_source']}")
    if push:
        dataset_registry.push(
            DATASET_KEY, path, _meta_path(path),
            rows=len(rows), exhausted=True,
            params={k: meta[k] for k in
                    ("schema", "depth", "winning_cp", "crushing_cp", "games",
                     "by_stratum", "by_source")},
        )
    return meta


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_rows(path: str | None = None) -> list[dict]:
    """The corpus rows, pulling the slice from object storage if it is missing."""
    path = path or default_path()
    if not os.path.exists(path):
        dataset_registry.pull(DATASET_KEY, path, _meta_path(path))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"conversion corpus not found at {path} -- build it with "
            "`python -m chess_trainer.conversion_corpus`"
        )
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                break  # torn trailing line: use the prefix we can trust
    # Enforce the same boundary at consumption time so an older already-built
    # corpus cannot leak a newly-frozen live game into a future training run.
    from chess_trainer import conversion_gate

    if os.path.exists(conversion_gate.DEFAULT_PACK_PATH):
        rows, removed = conversion_gate.exclude_holdouts(
            rows, conversion_gate.load_pack()
        )
        if any(removed.values()):
            print(f"[corpus] filtered live conversion holdout: {removed}")
    return rows


def stratified(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """``n`` rows drawn round-robin across the strata present.

    Round-robin (not proportional) sampling is the point: ``crushing`` and
    ``mate`` are the rarest strata in real games and the ones the audit found
    the engine handling worst, so an unstratified draw would bury them.
    Deterministic in ``seed``; cycles a stratum rather than starving the draw
    when one runs out.
    """
    buckets = {s: [r for r in rows if r.get("stratum") == s] for s in STRATA}
    buckets = {s: rs for s, rs in buckets.items() if rs}
    if not buckets:
        return []
    for s, rs in buckets.items():
        random.Random(hash((seed, s)) & 0xFFFFFFFF).shuffle(rs)
    out: list[dict] = []
    cursors = {s: 0 for s in buckets}
    order = sorted(buckets)
    while len(out) < n:
        for s in order:
            if len(out) >= n:
                break
            rs = buckets[s]
            out.append(rs[cursors[s] % len(rs)])
            cursors[s] += 1
    return out


def load_positions(config: Config = CONFIG, n: int | None = None, seed: int = 0):
    """A stratified pool of :class:`rl_env.RLPosition` for the RL loop."""
    from chess_trainer import rl_env

    n = n or (config.rl_batch_size * 8)
    rows = stratified(load_rows(config.rl_conversion_positions or None), n, seed)
    positions = []
    for r in rows:
        board = chess.Board(r["fen"])
        positions.append(rl_env.RLPosition(
            board=board, prompt=rl_env._render_rl_prompt(board, config)))
    return positions


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m chess_trainer.conversion_corpus",
        description="Build the won-position corpus for the conversion RL lane.")
    ap.add_argument("--user", default=None, help="Lichess account (default: the bot's)")
    ap.add_argument("--max-games", type=int, default=lichess_audit.DEFAULT_MAX_GAMES)
    ap.add_argument("--archives", default=None,
                    help=f"comma-separated globs (default: {DEFAULT_ARCHIVES})")
    ap.add_argument("--depth", type=int, default=lichess_audit.DEFAULT_DEPTH)
    ap.add_argument("--workers", type=int, default=lichess_audit.DEFAULT_WORKERS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    build(args.out, username=args.user, max_games=args.max_games,
          archives=args.archives, depth=args.depth, workers=args.workers,
          push=not args.no_push)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
