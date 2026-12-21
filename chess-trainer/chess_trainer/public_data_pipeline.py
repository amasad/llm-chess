"""
public_data_pipeline -- SFT data from public, already-scored chess positions
============================================================================

The original :mod:`data_pipeline` *manufactures* training data by playing games
with a weak Stockfish and relabeling every position with a stronger search. That
is correct but slow: every label costs a Stockfish search, and this box only has
two usable cores. The insight that unlocks scale is that **the labeling is
already public**.

The Lichess *evaluations* database (``lichess_db_eval.jsonl.zst`` at
database.lichess.org, CC0; also mirrored as ``Lichess/chess-position-evaluations``
on Hugging Face) holds hundreds of millions of unique positions, each with a
principal variation from a deep Stockfish search. The **first move of the best
principal variation is the best move** -- exactly the label our SFT trainer wants.
So instead of *computing* labels we *download* them, and the two-core Stockfish
bottleneck no longer applies to the general corpus.

Format of the source (one JSON object per line)::

    {"fen": "7r/1p3k2/... b - -",
     "evals": [{"pvs": [{"cp": 69, "line": "f7g7 e6e2 ..."}, ...],
                "knodes": 4189972, "depth": 46}, ...]}

* ``evals`` is a list of independent analyses of the same position; we keep the
  **deepest** one (the strongest label).
* ``pvs`` inside an analysis is multi-PV, sorted **best line first**; ``pvs[0]``'s
  first move is the best move for the side to move (the ``cp``/``mate`` sign
  convention is irrelevant to us -- we only read the move).
* The FEN carries only four fields (no half/full-move clocks); we normalise it so
  python-chess can parse it.

We emit the *exact* same :class:`data_pipeline.Example` rows the terse SFT trainer
already consumes, so ``sft_train`` needs no changes: this is just a new *source*
of (position -> best move) pairs, not a new format.

Run standalone (streams the public DB, writes a JSONL slice)::

    PUBLIC_MAX_POSITIONS=50000 PUBLIC_MIN_DEPTH=20 \\
      python -u -m chess_trainer.public_data_pipeline
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import urllib.request
from typing import Iterator

import chess

from chess_trainer import chess_core
from chess_trainer import dataset_registry
from chess_trainer.data_pipeline import Example
from chess_trainer.pointer_file import write_json_atomic


# The canonical public source. A single ~20GB .zst we stream and stop early on --
# we never download the whole thing, only enough lines to fill the requested slice.
DEFAULT_PUBLIC_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"

DEFAULT_PUBLIC_DATASET_PATH = "chess-trainer/artifacts/public_general_dataset.jsonl"

# Accepted rows are cached here so a rebuild (to change size or composition) reuses
# a local slice instead of re-streaming the multi-GB public DB over the network.
DEFAULT_PUBLIC_CACHE_DIR = "chess-trainer/artifacts/cache"


# ---------------------------------------------------------------------------
# Realistic move counters (train/play prompt-distribution fix, task #155 /
# docs/research/PICK_OFFLIST_NOTE.md).
#
# The Lichess eval corpus omits the halfmove/fullmove clocks, so every training
# FEN is rendered with the neutral "0 1" -- while play-time FENs count up to
# 90+. That is a token pattern the model never sees in training. By default
# (since task #183; opt out with PUBLIC_REALISTIC_COUNTERS=0) we resample the
# two counters into a broadly plausible band so trained models
# also see realistic counter tokens. The resample is DETERMINISTIC per FEN
# (hash-seeded), so rebuilding a slice reproduces the same counters and an A/B
# pair differs only in the counter tokens.
# ---------------------------------------------------------------------------

REALISTIC_COUNTERS_ENV = "PUBLIC_REALISTIC_COUNTERS"


def resample_counters(fen: str, salt: str = "") -> str:
    """Rewrite a FEN's halfmove/fullmove counters with plausible values.

    Deterministic per (FEN, salt): the board fields seed the RNG, so the same
    position always gets the same counters. Plausibility rules:

    * fullmove floor grows with captured material (each capture costs at least
      one move by the capturing side), then a uniform 0..60 offset on top --
      covering the 1..~90 range real games reach.
    * halfmove is small-skewed (captures/pawn pushes reset it constantly in
      real games), capped at 40, never exceeding the plies actually played,
      and forced to 0 when an en-passant square is set (ep implies a pawn just
      moved two squares).
    """
    parts = fen.split()
    board_fields = parts[:4]
    rng = random.Random(
        int(hashlib.sha1((" ".join(board_fields) + "|" + salt).encode()).hexdigest()[:12], 16)
    )
    piece_field = board_fields[0]
    men = sum(1 for c in piece_field if c.isalpha())
    captured = max(0, 32 - men)
    fullmove = 1 + captured // 2 + rng.randint(0, 60)
    plies_played = 2 * (fullmove - 1) + (1 if board_fields[1] == "b" else 0)
    if board_fields[3] != "-":
        halfmove = 0
    else:
        halfmove = min(int(rng.expovariate(1 / 6.0)), 40, plies_played)
    return " ".join(board_fields + [str(halfmove), str(fullmove)])


def realistic_counter_example(ex: Example, salt: str = "") -> Example:
    """Re-render one corpus example with resampled counters in its FEN.

    The prompt is regenerated from the counter-rewritten board so prompt and
    ``fen`` stay consistent; the label (completion / best_move) is untouched --
    counters never change which move is best.
    """
    new_fen = resample_counters(ex.fen, salt)
    board = chess.Board(new_fen)
    return Example(
        prompt=chess_core.render_prompt(board),
        completion=ex.completion,
        best_move=ex.best_move,
        fen=board.fen(),
    )


def _realistic_counters_enabled(flag: bool | None) -> bool:
    """Default ON (task #183): the counters A/B (docs/research/COUNTERS_AB.md)
    showed realistic counters are at-worst-neutral, so every new corpus build
    gets the distribution hygiene for free. Opt out with
    ``PUBLIC_REALISTIC_COUNTERS=0`` (or ``realistic_counters=False``) --
    orchestrators that must stay byte-reproducible with pre-#183 builds pin
    the old behavior that way."""
    if flag is not None:
        return flag
    return os.environ.get(REALISTIC_COUNTERS_ENV, "1") != "0"


def _board_from_lichess_fen(fen: str) -> chess.Board | None:
    """Parse a (possibly 4-field) Lichess eval FEN into a validated board.

    Lichess eval FENs omit the half-move and full-move clocks; python-chess wants
    all six fields. We append neutral clocks and reject anything that does not
    parse into a *valid* position (so a corrupt row can never poison the dataset).
    """
    parts = fen.split()
    if len(parts) == 4:
        fen = fen + " 0 1"
    elif len(parts) == 5:
        fen = fen + " 1"
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if not board.is_valid():
        return None
    return board


def _best_move_from_evals(evals: list[dict], board: chess.Board) -> chess.Move | None:
    """Return the best move for the side to move from a row's ``evals`` list.

    Picks the deepest analysis, reads the first move of its best PV, and verifies
    the move is actually legal in the position (a cheap guard against a malformed
    line). Returns ``None`` when no usable, legal move can be extracted.
    """
    if not evals:
        return None
    deepest = max(evals, key=lambda e: e.get("depth", 0) or 0)
    pvs = deepest.get("pvs") or []
    if not pvs:
        return None
    line = (pvs[0].get("line") or "").split()
    if not line:
        return None
    try:
        move = chess.Move.from_uci(line[0])
    except ValueError:
        return None
    return move if move in board.legal_moves else None


def _open_public_stream(url_or_path: str):
    """Yield decoded text lines from a .zst source, local file or remote URL.

    Remote sources are streamed (never fully downloaded): we decompress on the fly
    and the caller stops reading as soon as it has enough rows.
    """
    import zstandard

    if os.path.exists(url_or_path):
        raw = open(url_or_path, "rb")
    else:
        req = urllib.request.Request(url_or_path, headers={"User-Agent": "chess-trainer/1.0"})
        raw = urllib.request.urlopen(req, timeout=60)
    dctx = zstandard.ZstdDecompressor()
    reader = dctx.stream_reader(raw)
    text = io.TextIOWrapper(reader, encoding="utf-8")
    try:
        for line in text:
            yield line
    finally:
        try:
            raw.close()
        except Exception:
            pass


def _stream_examples(source: str, min_depth: int, seen: set[str]) -> Iterator[Example]:
    """Yield accepted best-move examples from ``source`` (no ``max_positions`` cap).

    The raw stream loop: parse each row, apply the depth gate, dedupe by canonical
    FEN against ``seen`` (mutated as we go), and emit an :class:`Example`. The
    caller decides when it has enough and stops iterating.
    """
    accepted = 0
    scanned = 0
    for line in _open_public_stream(source):
        line = line.strip()
        if not line:
            continue
        scanned += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = row.get("fen")
        evals = row.get("evals")
        if not fen or not evals:
            continue
        # Cheap depth gate before we pay for board construction / legality checks.
        best_depth = max((e.get("depth", 0) or 0) for e in evals)
        if best_depth < min_depth:
            continue
        board = _board_from_lichess_fen(fen)
        if board is None:
            continue
        canonical = board.fen()
        if canonical in seen:
            continue
        move = _best_move_from_evals(evals, board)
        if move is None:
            continue
        seen.add(canonical)
        accepted += 1
        yield Example(
            prompt=chess_core.render_prompt(board),
            completion=chess_core.render_completion(move),
            best_move=move.uci(),
            fen=canonical,
        )
        if accepted % 5000 == 0:
            print(f"  ... {accepted} accepted / {scanned} scanned")


def _cache_dir() -> str:
    return os.environ.get("PUBLIC_CACHE_DIR", DEFAULT_PUBLIC_CACHE_DIR)


def _cache_key(source: str, min_depth: int) -> str:
    """Stable identity for a (source, min_depth) slice.

    Both the source URL and the depth gate change *which* rows qualify, so they
    key the cache; ``max_positions`` does not (it is only a count of the leading
    accepted rows), so a larger request tops the same cache up rather than
    invalidating it. This string is reused verbatim as the object-storage key
    (see :mod:`dataset_registry`) so a slice has one identity everywhere.
    """
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    return f"public_eval_d{min_depth}_{digest}"


def _cache_paths(source: str, min_depth: int) -> tuple[str, str]:
    """Cache file + metadata sidecar for a (source, min_depth) pair."""
    base = os.path.join(_cache_dir(), _cache_key(source, min_depth))
    return base + ".jsonl", base + ".meta.json"


def _load_meta_exhausted(meta_path: str) -> bool:
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path) as f:
            return bool(json.load(f).get("exhausted"))
    except (OSError, json.JSONDecodeError):
        return False


def _cached_generate(
    source: str, min_depth: int, target: int, seen: set[str]
) -> Iterator[Example]:
    """Yield ``target`` deduped examples, serving the local cache first.

    Cached rows are served first (deduped against ``seen``); if that doesn't reach
    ``target`` -- because some cached FENs collide with ``seen`` -- we keep
    streaming the public DB, appending each newly accepted row to the cache and
    yielding it if it isn't already in ``seen``, until ``target`` rows have been
    yielded or the DB is exhausted. This preserves the count semantics of the
    uncached path (a request is only short when the source genuinely runs dry).
    """
    cache_path, meta_path = _cache_paths(source, min_depth)
    key = _cache_key(source, min_depth)
    # 0. In a fresh workspace the local slice is gone (it's gitignored) but a
    #    previous build may have parked it in object storage -- pull it back so we
    #    reuse it instead of re-streaming the ~20GB DB. No-op if disabled/missing.
    dataset_registry.pull(key, cache_path, meta_path)
    cached_fens: set[str] = set()
    accepted = 0

    # 1. Serve whatever is already cached.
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
                fen = obj.get("fen")
                cached_fens.add(fen)
                if fen in seen:
                    continue
                seen.add(fen)
                yield Example(
                    prompt=obj["prompt"],
                    completion=obj["completion"],
                    best_move=obj["best_move"],
                    fen=fen,
                )
                accepted += 1
                if accepted >= target:
                    # Served entirely from cache: no regeneration -> no push side
                    # effect. If a previous run was interrupted before uploading,
                    # verify the slice is mirrored (pushes only if missing/stale).
                    dataset_registry.ensure_pushed(
                        key, cache_path, meta_path,
                        params={"source": source, "min_depth": min_depth},
                    )
                    return

    # The cache didn't satisfy the request. If the DB was already exhausted at this
    # depth there is nothing more to fetch, so return what we have.
    if _load_meta_exhausted(meta_path):
        dataset_registry.ensure_pushed(
            key, cache_path, meta_path,
            params={"source": source, "min_depth": min_depth},
        )
        return

    # 2. Top the cache up from the public DB, yielding non-``seen`` rows as we go.
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(
        f"Cache miss: streaming public DB to top up cache "
        f"(served {accepted}/{target} from cache, min_depth={min_depth}) -> {cache_path}"
    )
    exhausted = False
    with open(cache_path, "a") as cf:
        # ``_stream_examples`` dedupes against ``cached_fens`` so we never append a
        # row already in the cache; every accepted row is written for reuse.
        for ex in _stream_examples(source, min_depth, cached_fens):
            cf.write(ex.to_json() + "\n")
            if ex.fen in seen:
                continue
            seen.add(ex.fen)
            yield ex
            accepted += 1
            if accepted >= target:
                break
        else:
            # Stream ran dry before we reached ``target``: the DB has no more rows
            # at this depth. Record it so future builds don't re-stream in vain.
            exhausted = True
    write_json_atomic(
        meta_path,
        {
            "source": source,
            "min_depth": min_depth,
            "rows": len(cached_fens),
            "exhausted": exhausted,
        },
    )
    # Park the freshly-grown slice in object storage so the next workspace can
    # pull it instead of re-streaming. No-op when object storage is disabled.
    dataset_registry.push(
        key,
        cache_path,
        meta_path,
        rows=len(cached_fens),
        exhausted=exhausted,
        params={"source": source, "min_depth": min_depth},
    )


def generate_examples(
    *,
    max_positions: int,
    min_depth: int = 20,
    source: str | None = None,
    seen_fens: set[str] | None = None,
    use_cache: bool | None = None,
    realistic_counters: bool | None = None,
) -> Iterator[Example]:
    """Stream the public evaluations DB into deduplicated best-move examples.

    Stops after ``max_positions`` accepted rows. Positions whose deepest analysis
    is shallower than ``min_depth`` are skipped (weaker labels), as are duplicates
    of any FEN in ``seen_fens`` (so this composes with an existing dataset).

    By default accepted rows are cached locally (keyed on source + ``min_depth``)
    so a rebuild reuses the slice instead of re-streaming the ~20GB DB. Set
    ``use_cache=False`` (or ``PUBLIC_DATA_CACHE=0``) to always stream fresh; a
    local-file ``source`` is never cached (it is already on disk).

    By default each yielded example is re-rendered with plausible halfmove/
    fullmove counters (see :func:`resample_counters`); pass
    ``realistic_counters=False`` (or set ``PUBLIC_REALISTIC_COUNTERS=0``) to
    keep the corpus' normalised "0 1" counters -- required when a rebuild must
    stay byte-identical with a pre-#183 corpus. The transform happens *after* the cache
    layer, so one cache slice (always stored counter-normalised) serves both
    variants, and dedupe keys stay canonical.
    """
    source = source or os.environ.get("PUBLIC_DATA_URL", DEFAULT_PUBLIC_URL)
    seen = seen_fens if seen_fens is not None else set()
    if use_cache is None:
        use_cache = os.environ.get("PUBLIC_DATA_CACHE", "1") != "0"
    resample = _realistic_counters_enabled(realistic_counters)

    if use_cache and not os.path.exists(source):
        base: Iterator[Example] = _cached_generate(source, min_depth, max_positions, seen)
    else:
        # Uncached: a custom local slice, or caching explicitly disabled.
        def _uncached() -> Iterator[Example]:
            accepted = 0
            for ex in _stream_examples(source, min_depth, seen):
                yield ex
                accepted += 1
                if accepted >= max_positions:
                    break
        base = _uncached()

    for ex in base:
        yield realistic_counter_example(ex) if resample else ex


def build(
    out_path: str = DEFAULT_PUBLIC_DATASET_PATH,
    *,
    max_positions: int | None = None,
    min_depth: int | None = None,
) -> int:
    """Stream the public DB and write a deduplicated JSONL slice. Returns rows."""
    max_positions = max_positions if max_positions is not None else int(
        os.environ.get("PUBLIC_MAX_POSITIONS", "50000")
    )
    min_depth = min_depth if min_depth is not None else int(
        os.environ.get("PUBLIC_MIN_DEPTH", "20")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(
        f"Streaming public evaluations -> {out_path} "
        f"(max_positions={max_positions}, min_depth={min_depth})"
    )
    count = 0
    with open(out_path, "w") as f:
        for ex in generate_examples(max_positions=max_positions, min_depth=min_depth):
            f.write(ex.to_json() + "\n")
            count += 1
    print(f"Wrote {count} public general examples to {out_path}")
    return count


if __name__ == "__main__":
    build()
