"""
cot_placement -- WHERE the commentary-CoT rows sit inside an SFT corpus
========================================================================

The ~8% commentary-CoT blend is settled as a *dose*
(docs/research/COT_BLEND_STANDARD -- ``cot_blend``); this module is about the
orthogonal question of **placement**: given one fixed multiset of rows, does
it matter whether the CoT rows are spread uniformly, delivered as a block at
the very start, or front-weighted with a decaying density?

Three orderings of the SAME rows:

``inter``   uniform shuffle -- the production default (CoT interleaved).
``staged``  every CoT row first, then every terse row (commentary-first
            curriculum: "teach the ideas, then the moves").
``front``   linearly decaying CoT density: heaviest in the first segment,
            tapering to ~nothing in the last.

Why it is a module and not three inline shuffles: an ordering A/B is only
worth running if the arms are provably the same data. Every builder here goes
through :func:`multiset_digest` -- a sha256 over the *sorted* per-row digests,
so it is invariant to order and sensitive to any row substitution,
duplication or loss. The campaign hard-fails when the arms' digests differ,
which is the one gate that makes "same rows, different order" a claim rather
than an intention.

Nothing here samples, scores or trains; it is pure list surgery over JSONL
lines, so the ordering rules are unit-testable without a provider.

Sibling implementation: the *continuation* placement campaign
(``cotorder_run``) grew the same order-independent gate inline as
``_line_digest``. The two are independent by history -- that campaign was
running on a parallel branch while this module was written -- and they answer
the question in different regimes (continuation vs fresh base), so neither
imports the other. They agree on the property that matters: a digest over
sorted per-row hashes, compared across arms of one campaign.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Iterable, Sequence

# The orderings under test. ``inter`` is the incumbent (production) default.
PLACEMENTS = ("inter", "staged", "front")
# How many equal slices the corpus is cut into when shaping a density curve.
# 20 is fine-grained enough for a decaying dose to be visible in a density
# report, coarse enough that each segment still holds thousands of rows.
DEFAULT_SEGMENTS = 20


# --------------------------------------------------------------------------- #
# Row classification + digests
# --------------------------------------------------------------------------- #
def is_cot_row(row: str | dict) -> bool:
    """True for a CoT row, using the project-wide rule (``sft_train.corpus_modes``).

    A CoT completion commits the move inside a ``<move>...</move>`` tag; a
    terse completion is the bare " e2e4\\n". A malformed line is not a CoT row
    (the corpus builder validates rows separately -- this predicate must never
    raise on junk it is only counting).
    """
    if isinstance(row, dict):
        return "<move>" in (row.get("completion") or "")
    try:
        obj = json.loads(row)
    except (json.JSONDecodeError, TypeError):
        return False
    return "<move>" in (obj.get("completion") or "")


def row_digest(line: str) -> str:
    """Stable digest of one JSONL row (whitespace-normalised)."""
    return hashlib.sha1(line.strip().encode("utf-8")).hexdigest()


def multiset_digest(lines: Iterable[str]) -> str:
    """Order-independent digest of a row *multiset*.

    Sorting the per-row digests makes the result invariant to ordering (the
    whole point: the arms differ only in order) while staying sensitive to a
    dropped, duplicated or substituted row -- duplicates are kept, so this is
    a multiset digest, not a set digest.
    """
    digests = sorted(row_digest(ln) for ln in lines if ln.strip())
    h = hashlib.sha256()
    for d in digests:
        h.update(d.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def read_rows(path: str) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def digest_file(path: str) -> str:
    """:func:`multiset_digest` of a JSONL file (streams; no full list kept)."""
    with open(path) as f:
        return multiset_digest(f)


def write_rows(path: str, rows: Sequence[str]) -> int:
    """Write rows to ``path`` atomically; returns the row count."""
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, path)
    return len(rows)


# --------------------------------------------------------------------------- #
# Segmenting + the front-weighted density curve
# --------------------------------------------------------------------------- #
def segment_sizes(total: int, segments: int = DEFAULT_SEGMENTS) -> list[int]:
    """Split ``total`` rows into ``segments`` near-equal slices (largest first)."""
    if segments <= 0:
        raise ValueError("segments must be positive")
    base, rem = divmod(total, segments)
    return [base + (1 if i < rem else 0) for i in range(segments)]


def front_weighted_counts(sizes: Sequence[int], n_cot: int) -> list[int]:
    """How many CoT rows land in each segment under a linear decay.

    Weights are ``segments - i`` -- the first segment carries ~2x the mean CoT
    density and the last ~0.1x, a decaying dose rather than a block. Exactness
    matters more than elegance here (the arms must hold the SAME multiset), so
    the allocation is largest-remainder with a per-segment capacity cap and a
    forward spill pass; the returned counts always sum to ``n_cot``.
    """
    segments = len(sizes)
    total = sum(sizes)
    if n_cot > total:
        raise ValueError(f"n_cot={n_cot} exceeds capacity {total}")
    weights = [segments - i for i in range(segments)]
    wsum = sum(weights)
    exact = [n_cot * w / wsum for w in weights]
    counts = [min(int(x), sizes[i]) for i, x in enumerate(exact)]
    # Largest-remainder pass, then a forward spill so capped segments never
    # silently shrink the blend.
    order = sorted(range(segments), key=lambda i: (-(exact[i] - int(exact[i])), i))
    short = n_cot - sum(counts)
    for i in order:
        if short <= 0:
            break
        room = sizes[i] - counts[i]
        if room > 0:
            counts[i] += 1
            short -= 1
    i = 0
    while short > 0 and i < segments:
        room = sizes[i] - counts[i]
        take = min(room, short)
        counts[i] += take
        short -= take
        i += 1
    if short > 0:  # unreachable while n_cot <= total, but never guess silently
        raise ValueError(f"could not place {short} CoT rows within capacity")
    return counts


# --------------------------------------------------------------------------- #
# The orderings
# --------------------------------------------------------------------------- #
def order_rows(
    terse: Sequence[str],
    cot: Sequence[str],
    placement: str,
    *,
    seed: int = 0,
    segments: int = DEFAULT_SEGMENTS,
) -> list[str]:
    """Return the corpus rows in the order ``placement`` prescribes.

    Every placement consumes the identical pools, so the arms are the same
    multiset by construction (and the digest gate proves it). Pools are
    shuffled with the SAME seed for every arm first, so within-block order is
    a shared constant and the only difference between arms is where the CoT
    rows sit.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}; expected one of "
                         f"{', '.join(PLACEMENTS)}")
    terse_pool = list(terse)
    cot_pool = list(cot)
    random.Random(seed).shuffle(terse_pool)
    random.Random(seed + 1).shuffle(cot_pool)

    if placement == "staged":
        return cot_pool + terse_pool

    if placement == "inter":
        rows = terse_pool + cot_pool
        random.Random(seed + 2).shuffle(rows)
        return rows

    # front: decaying CoT density across equal segments.
    sizes = segment_sizes(len(terse_pool) + len(cot_pool), segments)
    counts = front_weighted_counts(sizes, len(cot_pool))
    rows: list[str] = []
    ci = ti = 0
    rng = random.Random(seed + 3)
    for size, k in zip(sizes, counts):
        seg = cot_pool[ci:ci + k] + terse_pool[ti:ti + (size - k)]
        ci += k
        ti += size - k
        rng.shuffle(seg)   # no CoT-then-terse pattern *within* a segment
        rows.extend(seg)
    assert ci == len(cot_pool) and ti == len(terse_pool), (ci, ti)
    return rows


def staged_stages(
    terse: Sequence[str],
    cot: Sequence[str],
    *,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """The ``staged`` arm split at its stage boundary: (CoT stage, terse stage).

    Training the staged arm as two consecutive runs is what makes the
    commentary stage *benchable on its own* -- the campaign gets an exact
    stage-boundary checkpoint instead of hoping a mid-run watcher bench lands
    near it. Concatenated, the two stages are byte-identical to
    ``order_rows(..., "staged")``, so the digest gate still applies.
    """
    rows = order_rows(terse, cot, "staged", seed=seed)
    return rows[:len(cot)], rows[len(cot):]


def density_report(rows: Sequence[str], segments: int = DEFAULT_SEGMENTS) -> dict:
    """CoT share per segment -- the provenance that an ordering really happened.

    A corpus file can claim any placement; this reads the shares back off the
    rows themselves, so the campaign doc records what was actually written.
    """
    sizes = segment_sizes(len(rows), segments)
    shares: list[float] = []
    counts: list[int] = []
    i = 0
    for size in sizes:
        seg = rows[i:i + size]
        n = sum(1 for r in seg if is_cot_row(r))
        counts.append(n)
        shares.append(round(n / size, 4) if size else 0.0)
        i += size
    total_cot = sum(counts)
    return {
        "segments": segments,
        "cot_rows": total_cot,
        "cot_fraction": round(total_cot / len(rows), 4) if rows else 0.0,
        "per_segment_cot_rows": counts,
        "per_segment_cot_share": shares,
        "first_segment_share": shares[0] if shares else 0.0,
        "last_segment_share": shares[-1] if shares else 0.0,
    }
