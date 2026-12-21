"""
tablebase_pipeline -- perfect endgame labels from Syzygy tablebases
===================================================================

The public evaluations corpus (see :mod:`public_data_pipeline`) is drawn from
human games, so it is opening/middlegame-heavy: deep won/lost **endgame
conversion** positions -- the ones that teach an engine to actually *finish* a
game -- are thin. That gap is exactly our completion wall. This module fills it
with the one source of *perfect* endgame labels that needs no search at all:
**Syzygy tablebases**.

A Syzygy tablebase stores, for every legal position with at most N pieces
(N <= 7), the game-theoretic result (win/draw/loss) and a distance metric. We use
the 3-4-5-man set (a ~1GB download, once). Given a position, we probe every legal
move and pick the game-theoretically **optimal** one:

* if we are winning, the move that keeps the win and converts *fastest* (smallest
  DTZ), teaching the model to make progress rather than shuffle;
* if we are losing, the move that resists *longest* (largest DTZ);
* if it is drawn, any move that holds the draw.

The positions themselves are **generated**: we sample a material signature
(e.g. KQ vs K, KR vs KP), drop the pieces on random legal squares, and keep the
decisive ones. We deliberately over-sample *winning* positions -- conversion is
the skill we are short of. Every row comes out in the same
:class:`data_pipeline.Example` format the SFT trainer already reads.

Run standalone (downloads tables if needed, writes a JSONL slice)::

    ENDGAME_POSITIONS=20000 python -u -m chess_trainer.tablebase_pipeline
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from typing import Iterator

import chess
import chess.syzygy

from chess_trainer import chess_core
from chess_trainer import dataset_registry
from chess_trainer.data_pipeline import Example
from chess_trainer.pointer_file import write_json_atomic


DEFAULT_SYZYGY_PATH = "chess-trainer/artifacts/syzygy"
DEFAULT_ENDGAME_DATASET_PATH = "chess-trainer/artifacts/endgame_dataset.jsonl"
# Generated endgame rows are cached here so a rebuild with the same seed/win-bias
# reuses the identical positions instead of re-probing the tablebases from scratch.
DEFAULT_ENDGAME_CACHE_DIR = "chess-trainer/artifacts/cache"
# The Lichess tablebase mirror serves WDL (.rtbw) and DTZ (.rtbz) from separate
# directories over fast HTTP/2. python-chess reads both kinds from one flat local
# dir, so we download them into the same place.
_WDL_URL = "https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/"
_DTZ_URL = "https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/"

# Piece types we drop onto the board (no king -- kings are always placed first).
_PIECE_CHARS = {
    chess.QUEEN: "Q",
    chess.ROOK: "R",
    chess.BISHOP: "B",
    chess.KNIGHT: "N",
    chess.PAWN: "P",
}

# Curated material signatures, biased toward *winning conversions* (the completion
# lever). Each entry is (white_extra_pieces, black_extra_pieces) as piece types;
# kings are implicit. Total pieces stay <= 5 so the 3-4-5-man set covers them.
_MATERIAL_SIGNATURES: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
    # 3-man: the textbook basic checkmates / conversions.
    ((chess.QUEEN,), ()),
    ((chess.ROOK,), ()),
    ((chess.PAWN,), ()),
    # 4-man: convert an extra piece, or the classic two-piece mates.
    ((chess.QUEEN, chess.PAWN), ()),
    ((chess.ROOK, chess.PAWN), ()),
    ((chess.PAWN, chess.PAWN), ()),
    ((chess.BISHOP, chess.BISHOP), ()),
    ((chess.BISHOP, chess.KNIGHT), ()),
    ((chess.QUEEN,), (chess.ROOK,)),
    ((chess.QUEEN,), (chess.PAWN,)),
    ((chess.ROOK,), (chess.PAWN,)),
    ((chess.ROOK,), (chess.BISHOP,)),
    ((chess.ROOK,), (chess.KNIGHT,)),
    ((chess.QUEEN,), (chess.BISHOP,)),
    ((chess.QUEEN,), (chess.KNIGHT,)),
    # 5-man: realistic conversions that show up at the end of real games.
    ((chess.QUEEN, chess.PAWN), (chess.PAWN,)),
    ((chess.ROOK, chess.PAWN), (chess.PAWN,)),
    ((chess.ROOK, chess.PAWN), (chess.ROOK,)),
    ((chess.QUEEN,), (chess.ROOK, chess.PAWN)),
    ((chess.ROOK,), (chess.PAWN, chess.PAWN)),
    ((chess.PAWN, chess.PAWN), (chess.PAWN,)),
    ((chess.BISHOP, chess.PAWN), (chess.PAWN,)),
    ((chess.KNIGHT, chess.PAWN), (chess.PAWN,)),
]


# --------------------------------------------------------------------------- #
# Tablebase download / open
# --------------------------------------------------------------------------- #
def ensure_tablebases(path: str = DEFAULT_SYZYGY_PATH) -> str:
    """Make sure the 3-4-5-man Syzygy set is present, downloading what's missing.

    Fetches the directory listing from the mirror and pulls any ``.rtbw``/``.rtbz``
    file not already on disk. A one-time ~1GB download; subsequent runs are no-ops.
    """
    import re

    os.makedirs(path, exist_ok=True)

    def _needs_download(f: str) -> bool:
        p = os.path.join(path, f)
        return (not os.path.exists(p)) or os.path.getsize(p) == 0

    def _list(url: str, ext: str) -> list[str]:
        try:
            html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
        except Exception as e:  # pragma: no cover - network dependent
            print(f"  (could not list {url}: {e})")
            return []
        return sorted(set(re.findall(r"[A-Z]+v[A-Z]+\." + ext, html)))

    todo: list[tuple[str, str]] = []  # (source_url, filename)
    for base_url, ext in ((_WDL_URL, "rtbw"), (_DTZ_URL, "rtbz")):
        for name in _list(base_url, ext):
            if _needs_download(name):
                todo.append((base_url + name, name))

    if not todo:
        print(f"  tablebases present in {path}")
        return path
    print(f"  downloading {len(todo)} missing tablebase files to {path} ...")
    for i, (src, name) in enumerate(todo, 1):
        try:
            urllib.request.urlretrieve(src, os.path.join(path, name))
        except Exception as e:  # pragma: no cover
            print(f"    failed {name}: {e}")
        if i % 50 == 0:
            print(f"    ... {i}/{len(todo)}")
    return path


# --------------------------------------------------------------------------- #
# Optimal-move selection from a tablebase
# --------------------------------------------------------------------------- #
def optimal_move(tb: chess.syzygy.Tablebase, board: chess.Board) -> tuple[chess.Move | None, int]:
    """Return the tablebase-optimal move for the side to move, and the position's
    WDL from that side's view (-2 loss .. +2 win).

    Ranks each legal move by (a) the resulting WDL for us (higher is better) and
    (b) DTZ as a tie-break: when winning, minimise DTZ (convert fast); when losing,
    maximise it (resist). ``(None, 0)`` if no move can be probed (should not happen
    for an in-table, non-terminal position)."""
    try:
        our_wdl = tb.probe_wdl(board)
    except (KeyError, ValueError):
        return None, 0
    best_move: chess.Move | None = None
    best_key = None
    for mv in board.legal_moves:
        board.push(mv)
        try:
            child_wdl = tb.probe_wdl(board)   # from opponent's view after our move
            child_dtz = tb.probe_dtz(board)
        except (KeyError, ValueError):
            board.pop()
            continue
        board.pop()
        move_wdl = -child_wdl
        # Winning -> prefer the smallest |dtz| (fastest); losing -> the largest.
        dtz_pref = -abs(child_dtz) if move_wdl > 0 else abs(child_dtz)
        key = (move_wdl, dtz_pref)
        if best_key is None or key > best_key:
            best_key = key
            best_move = mv
    return best_move, our_wdl


# --------------------------------------------------------------------------- #
# Random legal position generation
# --------------------------------------------------------------------------- #
def _random_position(
    white_extra: tuple[int, ...],
    black_extra: tuple[int, ...],
    rng: random.Random,
) -> chess.Board | None:
    """Drop kings + the given extra pieces on random legal squares.

    Returns a *valid*, non-terminal board with a move to make, or ``None`` if the
    random placement was illegal (kings adjacent, pawn on the back rank, side not
    to move already in check, etc.) so the caller can just try again."""
    board = chess.Board.empty()
    squares = rng.sample(range(64), 2 + len(white_extra) + len(black_extra))
    it = iter(squares)
    wk, bk = next(it), next(it)
    if chess.square_distance(wk, bk) <= 1:  # kings can never be adjacent
        return None
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    for pt in white_extra:
        sq = next(it)
        if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
            return None
        board.set_piece_at(sq, chess.Piece(pt, chess.WHITE))
    for pt in black_extra:
        sq = next(it)
        if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
            return None
        board.set_piece_at(sq, chess.Piece(pt, chess.BLACK))
    board.turn = rng.choice((chess.WHITE, chess.BLACK))
    board.clear_stack()
    if not board.is_valid():
        return None
    if board.is_game_over():
        return None
    return board


def _generate_raw(
    *,
    num_positions: int,
    syzygy_path: str = DEFAULT_SYZYGY_PATH,
    seed: int = 0,
    win_bias: float = 0.75,
    seen_fens: set[str] | None = None,
) -> Iterator[Example]:
    """Yield ``num_positions`` endgame (position -> tablebase-optimal move) rows.

    ``win_bias`` is the target fraction of *winning-for-side-to-move* positions
    (the conversion lever); drawn/losing positions are kept only up to
    ``1 - win_bias`` so the slice teaches finishing, not just defending. Dedupes by
    FEN, composing with ``seen_fens`` from the general corpus."""
    rng = random.Random(seed)
    seen = seen_fens if seen_fens is not None else set()
    accepted = 0
    wins = 0
    non_wins = 0
    non_win_cap = int(num_positions * (1.0 - win_bias)) + 1
    attempts = 0
    max_attempts = num_positions * 400 + 100_000
    with chess.syzygy.open_tablebase(syzygy_path) as tb:
        while accepted < num_positions and attempts < max_attempts:
            attempts += 1
            white_extra, black_extra = rng.choice(_MATERIAL_SIGNATURES)
            # Randomly swap colours so black also gets winning material sometimes.
            if rng.random() < 0.5:
                white_extra, black_extra = black_extra, white_extra
            board = _random_position(white_extra, black_extra, rng)
            if board is None:
                continue
            fen = board.fen()
            if fen in seen:
                continue
            move, wdl = optimal_move(tb, board)
            if move is None:
                continue
            is_win = wdl > 0
            if not is_win:
                if non_wins >= non_win_cap:
                    continue
                non_wins += 1
            else:
                wins += 1
            seen.add(fen)
            accepted += 1
            yield Example(
                prompt=chess_core.render_prompt(board),
                completion=chess_core.render_completion(move),
                best_move=move.uci(),
                fen=fen,
            )
            if accepted % 2000 == 0:
                print(f"  ... {accepted} endgame rows (wins={wins}, non-wins={non_wins})")
    print(f"Endgame generation done: {accepted} rows (wins={wins}, non-wins={non_wins}, attempts={attempts})")


def _cache_dir() -> str:
    return os.environ.get("ENDGAME_CACHE_DIR", DEFAULT_ENDGAME_CACHE_DIR)


def _cache_key(seed: int, win_bias: float) -> str:
    """Stable identity for a (seed, win_bias) slice.

    Generation is deterministic in ``seed`` (and shaped by ``win_bias``), so those
    two params key the cache. ``num_positions`` does not: the generated sequence is
    a stable prefix, so a larger request extends the same cache and a smaller one
    reads a leading slice of it. Reused verbatim as the object-storage key (see
    :mod:`dataset_registry`) so a slice has one identity everywhere.
    """
    return f"endgame_seed{seed}_wb{win_bias:.3f}"


def _cache_paths(seed: int, win_bias: float) -> tuple[str, str]:
    """Cache file + metadata sidecar for a (seed, win_bias) pair."""
    base = os.path.join(_cache_dir(), _cache_key(seed, win_bias))
    return base + ".jsonl", base + ".meta.json"


def _count_cache_rows(cache_path: str) -> int:
    if not os.path.exists(cache_path):
        return 0
    with open(cache_path) as f:
        return sum(1 for line in f if line.strip())


def _write_endgame_cache(
    cache_path: str, meta_path: str, target: int, syzygy_path: str, seed: int, win_bias: float
) -> int:
    """(Re)generate the deterministic cache to ``target`` rows and return the count.

    Generation is a pure function of (seed, win_bias) with an empty dedupe set, so
    the leading rows of a larger cache are byte-for-byte identical to a smaller one
    -- growing the cache never changes positions already served. Returns the number
    actually written, which can be below ``target`` if the generator hits its
    internal attempt cap (no more decisive positions to be found)."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(
        f"Endgame cache miss: generating {target} rows "
        f"(seed={seed}, win_bias={win_bias}) -> {cache_path}"
    )
    written = 0
    with open(cache_path, "w") as cf:
        for ex in _generate_raw(
            num_positions=target,
            syzygy_path=syzygy_path,
            seed=seed,
            win_bias=win_bias,
            seen_fens=set(),
        ):
            cf.write(ex.to_json() + "\n")
            written += 1
    write_json_atomic(meta_path, {"seed": seed, "win_bias": win_bias, "rows": written})
    # Park the (re)generated slice in object storage so a later workspace can
    # pull it back without needing the ~1GB Syzygy tablebases at all. No-op when
    # object storage is disabled.
    dataset_registry.push(
        _cache_key(seed, win_bias),
        cache_path,
        meta_path,
        rows=written,
        exhausted=False,
        params={"seed": seed, "win_bias": win_bias},
    )
    return written


def _iter_endgame_cache(
    cache_path: str,
    meta_path: str,
    syzygy_path: str,
    seed: int,
    win_bias: float,
    initial_target: int,
) -> Iterator[Example]:
    """Yield cached endgame rows in order, growing the cache on demand.

    Serves the cache from the front; when the consumer needs more than is stored,
    the (deterministic) cache is regenerated at a larger size and iteration
    resumes past what was already served. Stops when regeneration produces no new
    rows (the generator's attempt cap -- no more positions to be had)."""
    served = 0
    target = initial_target
    while True:
        rows = _count_cache_rows(cache_path)
        if rows < target:
            # Regeneration rewrites the whole (deterministic) cache from scratch,
            # so falling even a handful of rows short of the consumer's need --
            # e.g. after dedupe against the general corpus -- would trigger a
            # SECOND full regeneration at double the size. Overshoot by a small
            # headroom so one regeneration almost always satisfies the request.
            gen_target = target + max(10_000, target // 50)
            rows = _write_endgame_cache(
                cache_path, meta_path, gen_target, syzygy_path, seed, win_bias
            )
        if served >= rows:
            return  # regeneration produced nothing new -> source exhausted
        with open(cache_path) as f:
            for i, line in enumerate(f):
                if i < served:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # A cache pulled from object storage can be a torn upload
                    # (worker pushed mid-write). Skip the bad line; if the
                    # cache comes up short, the normal regrow path handles it.
                    print(f"  WARNING: corrupt cache line {i} in {cache_path}; skipping",
                          flush=True)
                    continue
                yield Example(
                    prompt=obj["prompt"],
                    completion=obj["completion"],
                    best_move=obj["best_move"],
                    fen=obj["fen"],
                )
        served = rows
        target = rows * 2  # in case the consumer still needs more after dedupe


def generate_examples(
    *,
    num_positions: int,
    syzygy_path: str = DEFAULT_SYZYGY_PATH,
    seed: int = 0,
    win_bias: float = 0.75,
    seen_fens: set[str] | None = None,
    use_cache: bool | None = None,
) -> Iterator[Example]:
    """Yield ``num_positions`` endgame (position -> tablebase-optimal move) rows.

    By default the generated positions are cached (keyed on ``seed`` + ``win_bias``)
    so a rebuild with the same knobs reuses the identical rows instead of
    re-probing the tablebases. Set ``use_cache=False`` (or ``ENDGAME_CACHE=0``) to
    always regenerate. See :func:`_generate_raw` for the generation semantics and
    the meaning of ``win_bias``.

    Dedupe against ``seen_fens`` is applied to the *served* rows; if a cached row
    collides with ``seen_fens`` the cache is grown so the request still yields
    ``num_positions`` rows (matching the uncached path), short only when the
    generator genuinely runs out of decisive positions.
    """
    seen = seen_fens if seen_fens is not None else set()
    if use_cache is None:
        use_cache = os.environ.get("ENDGAME_CACHE", "1") != "0"

    if not use_cache:
        yield from _generate_raw(
            num_positions=num_positions,
            syzygy_path=syzygy_path,
            seed=seed,
            win_bias=win_bias,
            seen_fens=seen,
        )
        return

    cache_path, meta_path = _cache_paths(seed, win_bias)
    # In a fresh workspace the local slice is gone (gitignored); a previous build
    # may have parked it in object storage -- pull it back so we reuse the exact
    # positions without needing the ~1GB Syzygy tablebases. No-op if disabled.
    dataset_registry.pull(_cache_key(seed, win_bias), cache_path, meta_path)
    accepted = 0
    for ex in _iter_endgame_cache(
        cache_path, meta_path, syzygy_path, seed, win_bias, num_positions
    ):
        if ex.fen in seen:
            continue
        seen.add(ex.fen)
        yield ex
        accepted += 1
        if accepted >= num_positions:
            break
    # A run served entirely from a complete cache never regenerates, so the push
    # inside _write_endgame_cache never fires. If a previous run was interrupted
    # between finishing the cache and uploading it, the slice would silently stay
    # local-only -- verify (and push if missing/stale) before finishing.
    dataset_registry.ensure_pushed(
        _cache_key(seed, win_bias),
        cache_path,
        meta_path,
        params={"seed": seed, "win_bias": win_bias},
    )


def build(
    out_path: str = DEFAULT_ENDGAME_DATASET_PATH,
    *,
    num_positions: int | None = None,
    syzygy_path: str | None = None,
    seed: int = 0,
) -> int:
    """Ensure tablebases, generate the endgame slice, write JSONL. Returns rows."""
    num_positions = num_positions if num_positions is not None else int(
        os.environ.get("ENDGAME_POSITIONS", "20000")
    )
    syzygy_path = syzygy_path or os.environ.get("SYZYGY_PATH", DEFAULT_SYZYGY_PATH)
    ensure_tablebases(syzygy_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Generating {num_positions} endgame rows -> {out_path}")
    count = 0
    with open(out_path, "w") as f:
        for ex in generate_examples(num_positions=num_positions, syzygy_path=syzygy_path, seed=seed):
            f.write(ex.to_json() + "\n")
            count += 1
    print(f"Wrote {count} endgame examples to {out_path}")
    return count


if __name__ == "__main__":
    build()
