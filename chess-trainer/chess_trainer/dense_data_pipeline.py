"""
dense_data_pipeline -- FEN -> enumerate-and-score CoT traces
============================================================

Training data for the **dense enumerate-and-score CoT** lane (project task:
merge the value lane's dense within-position ranking signal with the policy
lane's honest raw-text legality). Each row teaches the model, from the FEN
alone, to:

1. list EVERY legal move, one per line, in ascending alphanumeric UCI order,
2. score each with one coarse A-Z win-probability bucket
   (:data:`chess_core.VALUE_BUCKETS` = 26 single-token letters), and
3. commit the argmax move inside ``<move></move>`` tags.

The full format spec lives in ``chess-trainer/DENSE_COT_FORMAT.md`` and the
render/parse helpers in :mod:`chess_core` (``render_dense_completion``,
``parse_dense_trace``, ``dense_argmax``).

Where the positions and labels come from
----------------------------------------
Positions stream from the ChessBench action-value shards via the existing
bagz decoder (:func:`value_data_pipeline.stream_chessbench_records`).

**Discovered constraint:** ChessBench train AND test shards are globally
shuffled at the (position, move) level -- consecutive records almost never
share a FEN, so the "all legal moves of one position" grouping the paper's
loader enjoys is NOT recoverable from a stream. We therefore use ChessBench
as the *position source and per-record anchor*, and score every legal move
ourselves with one local Stockfish multipv search per position (depth
``config.dense_label_depth``, cp -> win% via the standard logistic
:func:`chess_core.centipawns_to_win_prob`). Scoring all moves with ONE
engine at ONE depth keeps the within-position ranking internally consistent,
which is the signal this lane exists to teach. The ChessBench win% for the
shard's own (fen, move) record is kept as a per-row sanity anchor: the mean
absolute bucket gap between our shallow label and ChessBench's deep label is
reported at build time (it is diagnostic; depth differences make exact
agreement impossible).

Validation (hard-fail, per the task spec)
-----------------------------------------
Every rendered row is re-parsed with the strict :func:`parse_dense_trace`
parser and rejected -- by raising, never skipping -- if:
* the parsed move set differs from python-chess's legal set,
* any line fails the strict ``uci:LETTER`` shape, or
* the committed move is not the trace's own argmax.

Rows come out as ordinary :class:`data_pipeline.Example` records (prompt /
completion / best_move / fen) so the dataset cache + object-storage pointer
flow (:mod:`dataset_registry`) and the Fireworks SFT uploader work unchanged.

Run standalone::

    DENSE_MAX_POSITIONS=120000 python -u -m chess_trainer.dense_data_pipeline
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Iterator

import chess
import chess.engine

from chess_trainer import chess_core
from chess_trainer import dataset_registry
from chess_trainer.config import CONFIG
from chess_trainer.data_pipeline import Example
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.value_data_pipeline import (
    DEFAULT_CHESSBENCH_URL,
    DEFAULT_VALUE_CACHE_DIR,
    stream_chessbench_records,
)

DEFAULT_DENSE_DATASET_PATH = "chess-trainer/artifacts/dense_cot_dataset.jsonl"


class DenseRowError(ValueError):
    """A built row failed validation. Always fatal: a corpus that disagrees
    with python-chess about legality would teach the exact failure mode this
    lane exists to remove."""


# --------------------------------------------------------------------------- #
# Labeling: one multipv search scores every legal move of a position
# --------------------------------------------------------------------------- #
def score_all_moves(
    engine, board: chess.Board, depth: int
) -> list[tuple[str, int]]:
    """Score every legal move of ``board`` with one multipv search.

    Returns ``(uci, bucket)`` pairs covering EXACTLY the legal set, buckets
    from the side-to-move's perspective after playing the move. Raises
    :class:`DenseRowError` if the engine's multipv lines do not cover the
    legal set (the row must be dropped loudly, never patched silently)."""
    legal = {m.uci() for m in board.legal_moves}
    if not legal:
        raise DenseRowError(f"no legal moves: {board.fen()}")
    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=depth),
        multipv=len(legal),
        game=object(),  # force ucinewgame: reproducible fixed-depth labels
    )
    if isinstance(infos, dict):
        infos = [infos]
    scored: dict[str, int] = {}
    for info in infos:
        pv = info.get("pv")
        score = info.get("score")
        if not pv or score is None:
            continue
        uci = pv[0].uci()
        pov = score.pov(board.turn)
        if pov.is_mate():
            mate = pov.mate() or 0
            win_prob = 1.0 if mate > 0 else 0.0
        else:
            win_prob = chess_core.centipawns_to_win_prob(float(pov.score()))
        scored[uci] = chess_core.win_prob_to_bucket(win_prob)
    if set(scored) != legal:
        raise DenseRowError(
            f"multipv coverage mismatch at {board.fen()}: "
            f"missing={sorted(legal - set(scored))[:5]} "
            f"extra={sorted(set(scored) - legal)[:5]}"
        )
    return sorted(scored.items())


def build_example(engine, fen: str, depth: int) -> Example:
    """One validated dense-CoT row for ``fen``. Raises DenseRowError on any
    disagreement between the rendered trace and python-chess."""
    board = chess.Board(fen)
    scored = score_all_moves(engine, board, depth)
    prompt = chess_core.render_dense_prompt(board)
    completion = chess_core.render_dense_completion(scored)
    # Hard validation: re-parse our own output with the strict parser.
    trace = chess_core.parse_dense_trace(completion)
    legal = {m.uci() for m in board.legal_moves}
    if trace.malformed_lines:
        raise DenseRowError(f"malformed lines in rendered trace: {fen}")
    if trace.listed_ucis != legal or len(trace.moves) != len(legal):
        raise DenseRowError(f"rendered move list != python-chess legal set: {fen}")
    if trace.final_uci != chess_core.dense_argmax(trace.moves):
        raise DenseRowError(f"committed move is not the trace argmax: {fen}")
    return Example(
        prompt=prompt, completion=completion, best_move=trace.final_uci, fen=fen
    )


# --------------------------------------------------------------------------- #
# Streaming generation from ChessBench positions
# --------------------------------------------------------------------------- #
def _fetch_records(
    source: str, seen_fens: set[str], n: int, max_retries: int = 8
) -> list[tuple[str, str, float]]:
    """Fetch up to ``n`` FRESH (fen, move, win%) records in one fast pass.

    Reading the HTTP stream at labeling pace (hours per shard) gets the
    connection dropped mid-corpus; instead we slurp a batch of records
    quickly, close the stream, and label offline. On a network error the
    stream is reopened from the shard head and already-seen FENs are skipped
    (decode-only, cheap), so fetching is restart-idempotent."""
    batch: list[tuple[str, str, float]] = []
    batch_fens: set[str] = set()
    attempt = 0
    while len(batch) < n:
        try:
            for fen, mv, wp in stream_chessbench_records(source):
                if fen in seen_fens or fen in batch_fens:
                    continue
                batch_fens.add(fen)
                batch.append((fen, mv, wp))
                if len(batch) >= n:
                    break
            break  # stream exhausted (or batch full)
        except (OSError, EOFError) as e:
            attempt += 1
            if attempt > max_retries:
                raise
            print(
                f"  ChessBench stream error ({type(e).__name__}: {e}); "
                f"retry {attempt}/{max_retries} with {len(batch)} buffered"
            )
    return batch


def _dense_examples(source: str, seen_fens: set[str]) -> Iterator[Example]:
    """Stream validated dense rows from ChessBench positions (deduped by FEN).

    Records are fetched in fast batches (see :func:`_fetch_records`), then
    labeled offline. The shard's own (fen, move, win%) record is used as a
    sanity anchor: an anchor move that python-chess calls illegal is a
    decoder bug and raises; the bucket gap between our shallow label and
    ChessBench's deep label is accumulated and reported (diagnostic only)."""
    from chess_trainer import stockfish_engine as sf

    depth = CONFIG.dense_label_depth
    fetch_size = int(os.environ.get("DENSE_FETCH_BATCH", "25000"))
    anchor_gap_sum = 0
    anchor_n = 0
    produced = 0
    with sf.open_engine() as engine:
        while True:
            records = _fetch_records(source, seen_fens, fetch_size)
            if not records:
                return  # shard exhausted
            for fen, anchor_move, anchor_wp in records:
                seen_fens.add(fen)
                board = chess.Board(fen)
                if board.is_game_over():
                    continue
                legal = {m.uci() for m in board.legal_moves}
                if anchor_move not in legal:
                    raise DenseRowError(
                        f"ChessBench anchor move {anchor_move} illegal at {fen} "
                        "(bagz decode bug?)"
                    )
                ex = build_example(engine, fen, depth)
                # Anchor diagnostic: our bucket for the shard's labeled move
                # vs ChessBench's own deep-search bucket.
                ours = dict(chess_core.parse_dense_trace(ex.completion).moves)
                gap = abs(
                    ours[anchor_move] - chess_core.win_prob_to_bucket(anchor_wp)
                )
                anchor_gap_sum += gap
                anchor_n += 1
                produced += 1
                if produced % 2000 == 0:
                    print(
                        f"  ... {produced} dense rows "
                        f"(mean anchor bucket gap {anchor_gap_sum / anchor_n:.2f})"
                    )
                yield ex
    if anchor_n:
        print(
            f"Anchor diagnostic: mean |ours - ChessBench| bucket gap "
            f"{anchor_gap_sum / anchor_n:.2f} over {anchor_n} rows "
            f"(depth {depth} vs ChessBench's deep search; diagnostic only)"
        )


# --------------------------------------------------------------------------- #
# Cache + object-storage mirror (dataset-pointer convention)
# --------------------------------------------------------------------------- #
def _cache_dir() -> str:
    return os.environ.get("DENSE_CACHE_DIR", DEFAULT_VALUE_CACHE_DIR)


def _cache_key(source: str) -> str:
    """Identity of a dense slice: source shard + bucket count + label depth.
    A larger ``max_positions`` request tops the same cache up."""
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    return (
        f"dense_cot_k{chess_core.VALUE_BUCKETS}"
        f"_d{CONFIG.dense_label_depth}_{digest}"
    )


def _cache_paths(source: str) -> tuple[str, str]:
    base = os.path.join(_cache_dir(), _cache_key(source))
    return base + ".jsonl", base + ".meta.json"


def _cached_generate(source: str, target: int) -> Iterator[Example]:
    """Serve ``target`` rows: object storage / local cache first, then top up
    from the stream, pushing the grown slice back up (mirrors the value and
    public pipelines)."""
    cache_path, meta_path = _cache_paths(source)
    key = _cache_key(source)
    dataset_registry.pull(key, cache_path, meta_path)

    seen_fens: set[str] = set()
    served = 0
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
                if obj["fen"] in seen_fens:
                    continue
                seen_fens.add(obj["fen"])
                if served < target:
                    yield Example(
                        prompt=obj["prompt"],
                        completion=obj["completion"],
                        best_move=obj["best_move"],
                        fen=obj["fen"],
                    )
                    served += 1
    if served >= target:
        return

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(
        f"Dense cache miss: labeling ChessBench positions to top up "
        f"(served {served}/{target} from cache) -> {cache_path}"
    )
    with open(cache_path, "a") as cf:
        for ex in _dense_examples(source, seen_fens):
            cf.write(ex.to_json() + "\n")
            yield ex
            served += 1
            if served >= target:
                break
    write_json_atomic(
        meta_path,
        {
            "source": source,
            "buckets": chess_core.VALUE_BUCKETS,
            "label_depth": CONFIG.dense_label_depth,
            "rows": len(seen_fens),
        },
    )
    dataset_registry.push(
        key,
        cache_path,
        meta_path,
        rows=len(seen_fens),
        exhausted=False,
        params={
            "source": source,
            "buckets": chess_core.VALUE_BUCKETS,
            "label_depth": CONFIG.dense_label_depth,
        },
    )


def generate_examples(
    *, max_examples: int, source: str | None = None
) -> Iterator[Example]:
    source = source or os.environ.get("CHESSBENCH_URL", DEFAULT_CHESSBENCH_URL)
    yield from _cached_generate(source, max_examples)


def build(
    out_path: str = DEFAULT_DENSE_DATASET_PATH,
    *,
    max_examples: int | None = None,
) -> int:
    """Build the dense-CoT JSONL slice. Returns the row count.

    Refuses to leave a mostly-empty dataset behind: if generation dies before
    half the target, the partial file is removed and the error raised."""
    max_examples = (
        max_examples
        if max_examples is not None
        else CONFIG.dense_max_positions
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(
        f"Building dense enumerate-and-score dataset -> {out_path} "
        f"(max_examples={max_examples}, depth={CONFIG.dense_label_depth})"
    )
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
    if count < max_examples // 2:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise DenseRowError(
            f"dense corpus came out mostly empty ({count}/{max_examples}); "
            "refusing to ship it"
        )
    print(f"Wrote {count} dense examples to {out_path}")
    return count


if __name__ == "__main__":
    build(os.environ.get("DENSE_DATASET_PATH", DEFAULT_DENSE_DATASET_PATH))
