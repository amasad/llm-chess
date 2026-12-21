"""Openings training slice: real-game opening lines, broad ECO coverage.

Task #326 data lever. The general corpus is *positions* sampled from the
Lichess eval DB -- it teaches per-position move quality, not opening
*repertoire breadth*, and the shipped engine plays one deterministic groove.
This builder makes a registry slice of opening-phase rows (first
``OPENINGS_MAX_PLIES`` plies) from strong real games so an A/B can test
whether blending it in (fixed-budget swap, same geometry as the CoT blend)
increases opening diversity without hurting strength.

Pipeline (mirrors the commentary slice's shape):

1. **Harvest** -- stream the Lichess Elite DB (2500+ vs 2300+, so no header
   filtering needed), classify each game's ECO with :mod:`openings`, and
   collect ``(fen, played move, uci history)`` candidates. Breadth is forced
   by a per-ECO-code row cap; dedupe is by the FEN's board part (first 4
   fields) within the slice AND against the A/B terse window of the general
   cache when it is available locally (counters differ between sources, so
   full-FEN string dedupe would silently never fire).
2. **Grade** -- Stockfish gate ``cp_loss <= OPENINGS_MAX_CP_LOSS`` (same
   cp<=15 bar as the commentary slice) on the played move.
3. **Format + register** -- terse Example rows (prompt with real move
   history, completion = the move) pushed to the dataset registry.

Env knobs::

  OPENINGS_SOURCE_URL     lichess elite zip (default 2025-01)
  OPENINGS_TARGET         12273   rows (same size as every CoT arm slice)
  OPENINGS_MAX_PLIES      16      opening window harvested per game
  OPENINGS_MIN_PLIES      2       skip ply-0/1 (16k copies of e2e4 teach nothing)
  OPENINGS_PER_ECO_CAP    90      candidate rows per full ECO code (A00..E99)
  OPENINGS_MAX_CP_LOSS    15      Stockfish gate on the played move
  OPENINGS_DEPTH          12      grading depth
  OPENINGS_DEDUP_OFFSET   24880000  A/B terse window start in the general cache
  OPENINGS_DEDUP_ROWS     160000    window size ("" disables window dedupe)
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import urllib.request
import zipfile

import chess
import chess.pgn

from chess_trainer import chess_core, dataset_registry, openings
from chess_trainer import stockfish_engine as sf
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
SOURCE_URL = os.environ.get(
    "OPENINGS_SOURCE_URL",
    "https://database.nikonoel.fr/lichess_elite_2025-01.zip",
)
TARGET = int(os.environ.get("OPENINGS_TARGET", "12273"))
MAX_PLIES = int(os.environ.get("OPENINGS_MAX_PLIES", "16"))
MIN_PLIES = int(os.environ.get("OPENINGS_MIN_PLIES", "2"))
PER_ECO_CAP = int(os.environ.get("OPENINGS_PER_ECO_CAP", "90"))
MAX_CP = int(os.environ.get("OPENINGS_MAX_CP_LOSS", "15"))
DEPTH = int(os.environ.get("OPENINGS_DEPTH", "12"))
DEDUP_OFFSET = int(os.environ.get("OPENINGS_DEDUP_OFFSET", "24880000"))
DEDUP_ROWS = int(os.environ.get("OPENINGS_DEDUP_ROWS", "160000") or 0)

DATASET_KEY = f"openings_elite_cp{MAX_CP}_p{MAX_PLIES}_s{TARGET}"
OUT_PATH = f"{ART}/cache/{DATASET_KEY}.jsonl"
CAND_PATH = f"{ART}/cache/openings_candidates.jsonl"
ZIP_PATH = f"{ART}/cache/" + SOURCE_URL.rsplit("/", 1)[-1]


def _board_key(fen: str) -> str:
    """Board part of a FEN (piece placement, side, castling, ep) -- counters
    differ between sources, so full-FEN dedupe would never fire."""
    return " ".join(fen.split(" ")[:4])


def _window_board_keys() -> set[str]:
    """Board keys of the A/B terse window rows, if the general cache is on
    disk. Missing cache => empty set (recorded in meta; the within-slice
    dedupe still applies)."""
    if not DEDUP_ROWS:
        return set()
    from chess_trainer import public_data_pipeline as g

    src = os.environ.get("PUBLIC_DATA_URL", g.DEFAULT_PUBLIC_URL)
    cache_path, _ = g._cache_paths(src, int(os.environ.get("PUBLIC_MIN_DEPTH", "20")))
    if not os.path.exists(cache_path):
        print(f"[dedupe] general cache {cache_path} not local; window dedupe OFF")
        return set()
    keys: set[str] = set()
    with open(cache_path) as f:
        for i, line in enumerate(f):
            if i >= DEDUP_OFFSET + DEDUP_ROWS:
                break
            if i >= DEDUP_OFFSET and line.strip():
                try:
                    keys.add(_board_key(json.loads(line)["fen"]))
                except (json.JSONDecodeError, KeyError):
                    pass
    print(f"[dedupe] window keys loaded: {len(keys):,}")
    return keys


def _download_zip() -> str:
    os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
    if os.path.exists(ZIP_PATH) and os.path.getsize(ZIP_PATH) > 10_000_000:
        return ZIP_PATH
    print(f"downloading {SOURCE_URL} ...")
    tmp = ZIP_PATH + ".tmp"
    with urllib.request.urlopen(SOURCE_URL, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, ZIP_PATH)
    return ZIP_PATH


def harvest() -> list[dict]:
    """Phase 1: candidates with per-ECO caps and board-key dedupe."""
    if os.path.exists(CAND_PATH):
        cands = [json.loads(ln) for ln in open(CAND_PATH) if ln.strip()]
        print(f"[1/3] candidates cached: {len(cands):,} rows")
        return cands
    window_keys = _window_board_keys()
    seen: set[str] = set()
    per_eco: dict[str, int] = {}
    cands: list[dict] = []
    # Overshoot the target so the Stockfish gate has room to reject.
    need = TARGET * 2
    zpath = _download_zip()
    games = 0
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".pgn")]
        for name in names:
            with z.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
                while len(cands) < need:
                    game = chess.pgn.read_game(text)
                    if game is None:
                        break
                    games += 1
                    moves = [m.uci() for m in game.mainline_moves()]
                    if len(moves) < MAX_PLIES:
                        continue
                    hit = openings.classify(moves[:MAX_PLIES])
                    eco = hit[0] if hit else "???"
                    if per_eco.get(eco, 0) >= PER_ECO_CAP:
                        continue
                    board = game.board()
                    took = 0
                    for ply, uci in enumerate(moves[:MAX_PLIES]):
                        move = chess.Move.from_uci(uci)
                        if ply >= MIN_PLIES:
                            key = _board_key(board.fen())
                            if key not in seen and key not in window_keys:
                                seen.add(key)
                                cands.append({
                                    "fen": board.fen(),
                                    "move": uci,
                                    "history": moves[:ply],
                                    "eco": eco,
                                    "name": hit[1] if hit else "unknown",
                                    "ply": ply,
                                })
                                took += 1
                        board.push(move)
                    if took:
                        per_eco[eco] = per_eco.get(eco, 0) + took
            if len(cands) >= need:
                break
    tmp = CAND_PATH + ".tmp"
    with open(tmp, "w") as f:
        for c in cands:
            f.write(json.dumps(c) + "\n")
    os.replace(tmp, CAND_PATH)
    print(f"[1/3] harvested {len(cands):,} candidates from {games:,} games; "
          f"{len(per_eco)} ECO codes")
    return cands


_worker_engine = None


def _init_worker():
    # NOTE: popen_uci directly, NOT sf.open_engine().__enter__() -- discarding
    # the contextmanager object lets GC finalize the generator, which runs the
    # `finally: engine.quit()` and silently kills the engine mid-run.
    global _worker_engine
    import chess.engine as ce

    from chess_trainer.config import CONFIG
    _worker_engine = ce.SimpleEngine.popen_uci(CONFIG.stockfish_path)


def _grade_one(cand: dict) -> tuple[dict, int | None]:
    board = chess.Board(cand["fen"])
    try:
        loss = sf.move_cp_loss(_worker_engine, board,
                               chess.Move.from_uci(cand["move"]), depth=DEPTH)
    except Exception:
        loss = None
    return cand, loss


def grade(cands: list[dict]) -> list[dict]:
    """Phase 2: Stockfish gate, spread across cores."""
    workers = max(1, (os.cpu_count() or 2) - 1)
    kept: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        for i, (cand, loss) in enumerate(
            pool.imap_unordered(_grade_one, cands, chunksize=32)
        ):
            if loss is not None and loss <= MAX_CP:
                kept.append(cand)
            if (i + 1) % 2000 == 0:
                print(f"  graded {i + 1:,}/{len(cands):,}; kept {len(kept):,}")
    print(f"[2/3] kept {len(kept):,}/{len(cands):,} at cp<={MAX_CP}")
    if len(kept) < TARGET:
        raise SystemExit(
            f"Only {len(kept):,} rows survived (target {TARGET:,}); raise "
            "OPENINGS_PER_ECO_CAP or add months."
        )
    return _trim_round_robin(kept, TARGET)


def _trim_round_robin(kept: list[dict], target: int) -> list[dict]:
    """Trim to ``target`` keeping breadth: round-robin by ECO instead of
    truncating (a plain ``[:target]`` would drop whole ECO codes harvested
    last)."""
    by_eco: dict[str, list[dict]] = {}
    for c in kept:
        by_eco.setdefault(c["eco"], []).append(c)
    out: list[dict] = []
    while len(out) < target:
        progressed = False
        for eco in sorted(by_eco):
            if by_eco[eco] and len(out) < target:
                out.append(by_eco[eco].pop(0))
                progressed = True
        if not progressed:
            break
    return out


def format_rows(kept: list[dict]) -> None:
    """Phase 3: terse Example rows with real move history in the prompt."""
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        for c in kept:
            board = chess_core.board_from_uci_moves(c["history"])
            assert board.fen() == c["fen"], (board.fen(), c["fen"])
            f.write(json.dumps({
                "prompt": chess_core.render_prompt(board),
                "completion": chess_core.render_completion(
                    chess.Move.from_uci(c["move"])),
                "best_move": c["move"],
                "fen": c["fen"],
            }) + "\n")
    os.replace(tmp, OUT_PATH)
    print(f"[3/3] wrote {len(kept):,} rows -> {OUT_PATH}")


def main() -> None:
    if os.path.exists(OUT_PATH):
        n_rows = sum(1 for ln in open(OUT_PATH) if ln.strip())
        if n_rows != TARGET:
            raise SystemExit(f"{OUT_PATH} has {n_rows:,} rows != {TARGET:,}")
        print(f"slice already built: {n_rows:,} rows")
        kept = [json.loads(ln) for ln in open(OUT_PATH) if ln.strip()]
        ecos = None
    else:
        cands = harvest()
        kept = grade(cands)
        ecos = sorted({c["eco"] for c in kept})
        format_rows(kept)
        n_rows = len(kept)
        print(f"ECO coverage: {len(ecos)} codes")

    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    params = {
        "source": SOURCE_URL,
        "target_rows": TARGET,
        "max_plies": MAX_PLIES,
        "min_plies": MIN_PLIES,
        "per_eco_cap": PER_ECO_CAP,
        "max_cp_loss": MAX_CP,
        "depth": DEPTH,
        "window_dedupe": {"offset": DEDUP_OFFSET, "rows": DEDUP_ROWS},
        "format": "terse (real-game opening lines, ECO round-robin)",
    }
    write_json_atomic(meta_path, {"rows": n_rows, "exhausted": True, "params": params})
    dataset_registry.push(DATASET_KEY, OUT_PATH, meta_path,
                          rows=n_rows, exhausted=True, params=params)
    print(f"registered dataset key: {DATASET_KEY} ({n_rows:,} rows)")


if __name__ == "__main__":
    main()
