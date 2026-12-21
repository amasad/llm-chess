"""
value_data_pipeline -- (position, candidate move) -> win%-bucket examples
=========================================================================

Training data for the **action-value distillation** lane (arXiv 2402.04494,
"Grandmaster-Level Chess Without Search"): instead of asking the model "what is
the best move?", each row asks "if the side to move plays *this* candidate
move, what are its winning chances?" -- with the answer discretized into one of
:data:`chess_core.VALUE_BUCKETS` single-letter buckets. At play time a harness
enumerates the legal moves, queries the model once per candidate, and plays the
argmax; legality is guaranteed by construction, which is why results trained on
this data are always reported as a separate **harness-assisted** policy class.

Where the labels come from (in order of preference)
---------------------------------------------------
1. **ChessBench (DeepMind, "searchless chess" data release)** -- billions of
   (FEN, move, Stockfish win%) records, free and already labeled. The files are
   in the *bagz* format: records back-to-back, an offset index at the tail, each
   record an Apache-Beam-coded tuple ``(fen, move, win_prob)``:

       varint(len) fen_utf8 | varint(len) move_utf8 | float64_big_endian

   We stream a shard over HTTP and stop as soon as the slice is full -- the
   index at the tail is never needed for sequential reads, so a partial
   download decodes fine.
2. **Stockfish self-labeling (coverage fallback only)** -- when the public
   stream cannot be reached or runs dry, we generate positions by self-play
   (same explore policy as :mod:`data_pipeline`) and score *every legal move*
   with one multipv search, converting centipawns to win% with the standard
   logistic. This is slow on this box (two cores) and exists only so the lane
   degrades loudly-but-gracefully; the ChessBench path is the intended source.

Rows come out as ordinary :class:`data_pipeline.Example` records (prompt /
completion / best_move / fen), so the existing dataset cache + object-storage
pointer flow (:mod:`dataset_registry`) and the Fireworks SFT uploader work
unchanged. ``best_move`` holds the *candidate* move being scored and the
completion is the single bucket letter.

Run standalone (streams ChessBench, writes a JSONL slice)::

    VALUE_MAX_EXAMPLES=60000 python -u -m chess_trainer.value_data_pipeline
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.request
from typing import Iterator

import chess

from chess_trainer import chess_core
from chess_trainer import dataset_registry
from chess_trainer.data_pipeline import Example


# One train shard of the ChessBench action-value data (~2148 shards total).
# Any shard works -- rows are i.i.d. (position, move, win%) records; a single
# shard holds millions of them, far beyond our feasibility-slice sizes.
DEFAULT_CHESSBENCH_URL = (
    "https://storage.googleapis.com/searchless_chess/data/train/"
    "action_value-00000-of-02148_data.bag"
)

DEFAULT_VALUE_DATASET_PATH = "chess-trainer/artifacts/value_dataset.jsonl"
DEFAULT_VALUE_CACHE_DIR = "chess-trainer/artifacts/cache"


# --------------------------------------------------------------------------- #
# ChessBench source: HTTP-streamed bagz decoding
# --------------------------------------------------------------------------- #
def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    """Decode one base-128 varint at ``buf[i:]``; returns (value, next_index).

    Raises ``IndexError`` when the buffer ends mid-varint (caller refills)."""
    shift = 0
    result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, i
        shift += 7


def _decode_record(buf: bytes, i: int) -> tuple[str, str, float, int]:
    """Decode one Beam-coded (fen, move, win_prob) record at ``buf[i:]``.

    Returns ``(fen, move, win_prob, next_index)``. Raises ``IndexError`` when
    the buffer is too short (caller reads more bytes and retries)."""
    n, i = _read_varint(buf, i)
    if i + n > len(buf):
        raise IndexError("short buffer (fen)")
    fen = buf[i : i + n].decode("utf-8")
    i += n
    n, i = _read_varint(buf, i)
    if i + n > len(buf):
        raise IndexError("short buffer (move)")
    move = buf[i : i + n].decode("utf-8")
    i += n
    if i + 8 > len(buf):
        raise IndexError("short buffer (win_prob)")
    (win_prob,) = struct.unpack(">d", buf[i : i + 8])
    return fen, move, win_prob, i + 8


def stream_chessbench_records(
    url_or_path: str, *, chunk_size: int = 1 << 20
) -> Iterator[tuple[str, str, float]]:
    """Yield (fen, move, win_prob) tuples from a ChessBench action-value bag.

    Sequential decode from byte 0: records are stored back-to-back, so we never
    need the offset index at the file tail. Works on a local file or an HTTP
    URL (streamed; the caller stops iterating once it has enough, so only the
    consumed prefix is ever downloaded). Stops cleanly at the first undecodable
    position -- that is the index region at the end of a fully-consumed file.
    """
    if os.path.exists(url_or_path):
        raw = open(url_or_path, "rb")
    else:
        req = urllib.request.Request(
            url_or_path, headers={"User-Agent": "chess-trainer/1.0"}
        )
        raw = urllib.request.urlopen(req, timeout=60)
    buf = b""
    pos = 0
    eof = False
    try:
        while True:
            try:
                fen, move, wp, pos = _decode_record(buf, pos)
            except IndexError:
                if eof:
                    return  # tail = the offset index; sequential data is done
                chunk = raw.read(chunk_size)
                if not chunk:
                    eof = True
                    continue
                buf = buf[pos:] + chunk
                pos = 0
                continue
            except (UnicodeDecodeError, ValueError):
                return  # ran into the index region -- no more records
            yield fen, move, wp
            if pos > chunk_size:
                buf = buf[pos:]
                pos = 0
    finally:
        try:
            raw.close()
        except Exception:
            pass


def _valid_value_row(fen: str, move: str, win_prob: float) -> bool:
    """Cheap sanity gate: the FEN parses, the move is legal there, win% sane."""
    if not (0.0 <= win_prob <= 1.0):
        return False
    try:
        board = chess.Board(fen)
        mv = chess.Move.from_uci(move)
    except ValueError:
        return False
    return board.is_valid() and mv in board.legal_moves


def _chessbench_examples(
    source: str, seen: set[str], *, validate_every: int = 50
) -> Iterator[Example]:
    """Yield value Examples from a ChessBench stream, deduped by (fen, move).

    Full legality validation costs a board construction per row; the source is
    machine-generated and clean, so we spot-check every ``validate_every``-th
    row (and hard-fail the stream if a spot check ever fails -- a decoder bug
    must never silently poison a dataset)."""
    n = 0
    for fen, move, wp in stream_chessbench_records(source):
        key = f"{fen}|{move}"
        if key in seen:
            continue
        n += 1
        if (n - 1) % validate_every == 0 and not _valid_value_row(fen, move, wp):
            raise RuntimeError(
                f"ChessBench spot-check failed at row {n}: "
                f"fen={fen!r} move={move!r} win_prob={wp!r} -- decoder bug?"
            )
        seen.add(key)
        yield Example(
            prompt=chess_core.render_value_prompt(fen, move),
            completion=chess_core.render_value_completion(wp),
            best_move=move,
            fen=fen,
        )


# --------------------------------------------------------------------------- #
# Stockfish self-labeling (coverage fallback ONLY)
# --------------------------------------------------------------------------- #
def stockfish_value_examples(
    *, max_examples: int, seen: set[str], seed: int = 0, depth: int | None = None
) -> Iterator[Example]:
    """Self-label (position, move) pairs with a local Stockfish multipv search.

    Coverage fallback for when the ChessBench stream is unreachable: wanders
    through self-play games (same explore pattern as :mod:`data_pipeline`) and,
    at each new position, scores EVERY legal move with one ``multipv`` search,
    emitting one row per move. Slow on this box -- the ChessBench path is the
    intended source; this only keeps the lane alive offline."""
    import random

    from chess_trainer import stockfish_engine as sf
    from chess_trainer.config import CONFIG

    depth = depth if depth is not None else CONFIG.teacher_depth
    rng = random.Random(seed)
    emitted = 0
    with sf.open_engine() as engine:
        while emitted < max_examples:
            board = chess.Board()
            for _ply in range(120):
                if board.is_game_over() or emitted >= max_examples:
                    break
                fen = board.fen()
                legal = list(board.legal_moves)
                infos = engine.analyse(
                    board, chess.engine.Limit(depth=depth), multipv=len(legal), game=object()
                )
                for info in infos:
                    pv = info.get("pv")
                    score = info.get("score")
                    if not pv or score is None:
                        continue
                    move = pv[0]
                    key = f"{fen}|{move.uci()}"
                    if key in seen:
                        continue
                    cp = score.pov(board.turn).score(mate_score=10000)
                    wp = chess_core.centipawns_to_win_prob(float(cp))
                    seen.add(key)
                    emitted += 1
                    yield Example(
                        prompt=chess_core.render_value_prompt(board, move),
                        completion=chess_core.render_value_completion(wp),
                        best_move=move.uci(),
                        fen=fen,
                    )
                    if emitted >= max_examples:
                        break
                board.push(rng.choice(legal))


# --------------------------------------------------------------------------- #
# Cache + object-storage pointer flow (same shape as public_data_pipeline)
# --------------------------------------------------------------------------- #
def _cache_dir() -> str:
    return os.environ.get("VALUE_CACHE_DIR", DEFAULT_VALUE_CACHE_DIR)


def _cache_key(source: str) -> str:
    """Stable identity for a ChessBench slice: the source shard keys the cache
    (rows stream deterministically from its head), and the bucket count keys it
    too -- rebucketing changes every completion. ``max_examples`` does not: a
    larger request tops the same cache up."""
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    return f"chessbench_av_k{chess_core.VALUE_BUCKETS}_{digest}"


def _cache_paths(source: str) -> tuple[str, str]:
    base = os.path.join(_cache_dir(), _cache_key(source))
    return base + ".jsonl", base + ".meta.json"


def _cached_generate(source: str, target: int, seen: set[str]) -> Iterator[Example]:
    """Serve ``target`` rows, local cache first, topping up from the stream.

    Mirrors :func:`public_data_pipeline._cached_generate`: pull the slice from
    object storage if the local cache is gone, serve cached rows, then stream
    the public shard to grow the cache, pushing the grown slice back up."""
    cache_path, meta_path = _cache_paths(source)
    key = _cache_key(source)
    dataset_registry.pull(key, cache_path, meta_path)

    cached_keys: set[str] = set()
    accepted = 0
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = f"{obj['fen']}|{obj['best_move']}"
                cached_keys.add(k)
                if k in seen:
                    continue
                seen.add(k)
                yield Example(
                    prompt=obj["prompt"],
                    completion=obj["completion"],
                    best_move=obj["best_move"],
                    fen=obj["fen"],
                )
                accepted += 1
                if accepted >= target:
                    return

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(
        f"Value cache miss: streaming ChessBench to top up "
        f"(served {accepted}/{target} from cache) -> {cache_path}"
    )
    with open(cache_path, "a") as cf:
        for ex in _chessbench_examples(source, cached_keys):
            cf.write(ex.to_json() + "\n")
            k = f"{ex.fen}|{ex.best_move}"
            if k in seen:
                continue
            seen.add(k)
            yield ex
            accepted += 1
            if accepted >= target:
                break
            if accepted % 5000 == 0:
                print(f"  ... {accepted}/{target} value rows")
    with open(meta_path, "w") as mf:
        json.dump(
            {"source": source, "buckets": chess_core.VALUE_BUCKETS, "rows": len(cached_keys)},
            mf,
        )
    dataset_registry.push(
        key,
        cache_path,
        meta_path,
        rows=len(cached_keys),
        exhausted=False,
        params={"source": source, "buckets": chess_core.VALUE_BUCKETS},
    )


def generate_examples(
    *,
    max_examples: int,
    source: str | None = None,
    use_cache: bool | None = None,
) -> Iterator[Example]:
    """Stream up to ``max_examples`` value rows, ChessBench first.

    If the ChessBench stream fails outright (network, decode), we do NOT
    silently substitute self-labeled data mid-slice -- that would mix two label
    distributions under one cache key. The failure is raised; run with
    ``VALUE_SOURCE=stockfish`` to opt into the self-labeling fallback."""
    if os.environ.get("VALUE_SOURCE", "").lower() == "stockfish":
        print("VALUE_SOURCE=stockfish: self-labeling with local Stockfish (slow).")
        yield from stockfish_value_examples(max_examples=max_examples, seen=set())
        return

    source = source or os.environ.get("CHESSBENCH_URL", DEFAULT_CHESSBENCH_URL)
    if use_cache is None:
        use_cache = os.environ.get("VALUE_DATA_CACHE", "1") != "0"
    seen: set[str] = set()
    if use_cache and not os.path.exists(source):
        yield from _cached_generate(source, max_examples, seen)
        return
    accepted = 0
    for ex in _chessbench_examples(source, seen):
        yield ex
        accepted += 1
        if accepted >= max_examples:
            break


def build(
    out_path: str = DEFAULT_VALUE_DATASET_PATH,
    *,
    max_examples: int | None = None,
) -> int:
    """Build the value-distillation JSONL slice. Returns the row count.

    Refuses to leave a mostly-empty dataset behind: if the stream dies early
    the partial file is removed and the error raised, so a training run can
    never silently fine-tune on a sliver."""
    max_examples = max_examples if max_examples is not None else int(
        os.environ.get("VALUE_MAX_EXAMPLES", "60000")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Building value dataset -> {out_path} (max_examples={max_examples})")
    count = 0
    try:
        with open(out_path, "w") as f:
            for ex in generate_examples(max_examples=max_examples):
                f.write(ex.to_json() + "\n")
                count += 1
    except BaseException:
        if count < max_examples // 2:
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise
    print(f"Wrote {count} value examples to {out_path}")
    return count


if __name__ == "__main__":
    build()
