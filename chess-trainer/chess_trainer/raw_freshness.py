"""
raw_freshness.py -- proving a raw-prose row was never trained on
================================================================

The raw-text lane is the only commentary supply left with genuinely unused
rows, but "unused" is a claim about *history*, not about a file: the slice keys
(``rawtext_chunks_v1..v4``) are cumulative supersets, so pointing a new build at
the newest key silently re-serves everything the raw A/B already trained on.

This module makes the exclusion **provable instead of assumed**:

* :func:`ab_consumed` recovers the exact rows the raw-vs-structured A/B
  (docs/research/RAWTEXT_VERDICT.md) trained on. That selection was a seeded
  shuffle over ``rawtext_chunks_v1`` truncated at a recorded token target, so it
  is deterministic -- it is *replayed* here and then **verified** against the
  row/prompt/completion token counts the results doc recorded. A mismatch is a
  hard failure: an unverified exclusion set is worse than none, because it
  looks like proof.
* :func:`fresh_rows` filters a pool against one or more such exclusions and
  refuses to return a pool containing a repeat.

Two exclusion levels, because slice versions do not nest as cleanly as their
"cumulative superset" description suggests:

* **row key** -- ``sha1`` of the whitespace-collapsed lowercased completion,
  the same identity ``rawtext_pipeline`` dedupes on. Necessary, not sufficient:
  of the 19,134 rows the A/B trained, only 18,237 survive into v4 under that
  key. The other 897 were re-chunked, so their *text* is still in v4 under
  different boundaries and a key-only filter would hand it back.
* **source document** -- the ``docs`` provenance every row carries. Dropping
  every row derived from a document the A/B trained on removes the re-chunked
  overlap too. Strictly stronger, and the default here.

Nothing in this module mutates a slice: it selects, counts, and reports, so the
registry keys stay the shared cumulative supersets every other campaign reads.
"""

from __future__ import annotations

import json
import os
import random

from chess_trainer import dataset_registry, rawtext_pipeline

ART = "chess-trainer/artifacts"

# The raw-vs-structured A/B: the one prior run that consumed raw prose rows.
AB_RESULTS_PATH = "chess-trainer/docs/research/rawtext_results.json"
AB_POOL_KEY = "rawtext_chunks_v1"
AB_SEED = 434  # rawtext_run.SEED -- one seed for every shuffle in that campaign
AB_LABEL = "rawtext A/B (RAWTEXT_VERDICT.md) raw arm"


# --------------------------------------------------------------------------- #
# row identity
# --------------------------------------------------------------------------- #
def row_key(row: dict) -> str:
    """The pipeline's own chunk identity: normalised hash of the completion."""
    return rawtext_pipeline._norm_key(row.get("completion", ""))


def row_docs(row: dict) -> tuple[str, ...]:
    """Provenance ids of the source documents a chunk was cut from."""
    docs = row.get("docs") or []
    return tuple(str(d) for d in docs if d)


# --------------------------------------------------------------------------- #
# the selection geometry (shared with rawtext_run so a replay cannot drift)
# --------------------------------------------------------------------------- #
def select_by_token_budget(costs: list[int], target: int, *, seed: int) -> list[int]:
    """Seeded shuffle, then take rows until the running total is closest to
    ``target``.

    This is the geometry the raw A/B used to size its slice, factored out so
    that :func:`ab_consumed` replays *the same code*, not a re-implementation
    of it that could drift into a plausible-looking wrong answer.
    """
    order = list(range(len(costs)))
    random.Random(seed).shuffle(order)
    chosen: list[int] = []
    running = 0
    for i in order:
        cost = costs[i]
        if running + cost > target and chosen:
            # Stop at whichever side of the target lands closer.
            if abs(running + cost - target) < abs(running - target):
                chosen.append(i)
                running += cost
            break
        chosen.append(i)
        running += cost
    return chosen


# --------------------------------------------------------------------------- #
# pool loading
# --------------------------------------------------------------------------- #
def load_pool(key: str, path: str | None = None) -> list[dict]:
    """Pull a raw slice from the dataset registry and parse it."""
    path = path or f"{ART}/{key}.jsonl"
    meta = path.replace(".jsonl", ".meta.json")
    if not os.path.exists(path):
        dataset_registry.pull(key, path, meta)
    if not os.path.exists(path):
        raise SystemExit(
            f"raw slice {key!r} could not be pulled from the dataset registry "
            f"({path}); refusing to guess what was already trained on."
        )
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _token_costs(rows: list[dict], tok) -> tuple[list[int], list[int]]:
    """(prompt tokens, completion tokens) per row."""
    lp = [len(x) for x in tok([r.get("prompt", "") for r in rows],
                              add_special_tokens=False)["input_ids"]]
    lc = [len(x) for x in tok([r.get("completion", "") for r in rows],
                              add_special_tokens=False)["input_ids"]]
    return lp, lc


# --------------------------------------------------------------------------- #
# the one prior consumption we have to prove against
# --------------------------------------------------------------------------- #
def ab_consumed(results_path: str = AB_RESULTS_PATH) -> dict:
    """Recover -- and verify -- the exact raw rows the raw A/B trained on.

    Returns ``{"label", "pool_key", "rows", "keys", "docs", "verified"}``.
    Raises ``SystemExit`` when the replay does not reproduce the recorded
    numbers exactly, because a *nearly* right exclusion set silently permits
    repeats while carrying the authority of a proof.
    """
    if not os.path.exists(results_path):
        raise SystemExit(
            f"{results_path} is missing: without the A/B's recorded slice "
            "numbers the replay cannot be verified, and an unverified "
            "exclusion set must not be used as proof of freshness."
        )
    with open(results_path) as f:
        budget = ((json.load(f) or {}).get("corpus_report") or {}).get("budget") or {}
    recorded = budget.get("raw_slice") or {}
    target = budget.get("target_tokens")
    match_on = budget.get("match_on", "total")
    for field in ("rows", "prompt_tokens", "loss_tokens", "total_tokens"):
        if not isinstance(recorded.get(field), int):
            raise SystemExit(
                f"{results_path} records no {field} for the A/B's raw slice; "
                "cannot verify a replay against it.")
    if not isinstance(target, int):
        raise SystemExit(f"{results_path} records no budget.target_tokens.")

    pool = load_pool(AB_POOL_KEY)
    tok = rawtext_pipeline.get_tokenizer()
    lp, lc = _token_costs(pool, tok)
    costs = [a + b for a, b in zip(lp, lc)] if match_on == "total" else list(lc)
    chosen = select_by_token_budget(costs, target, seed=AB_SEED)

    got = {
        "rows": len(chosen),
        "prompt_tokens": sum(lp[i] for i in chosen),
        "loss_tokens": sum(lc[i] for i in chosen),
    }
    got["total_tokens"] = got["prompt_tokens"] + got["loss_tokens"]
    mismatch = {k: (got[k], recorded[k]) for k in got if got[k] != recorded[k]}
    if mismatch:
        raise SystemExit(
            "Replay of the raw A/B's consumed rows does NOT reproduce the "
            f"recorded slice ({results_path}): "
            + ", ".join(f"{k} replay={v[0]:,} recorded={v[1]:,}"
                        for k, v in sorted(mismatch.items()))
            + ". The exclusion set cannot be trusted; do not build a "
            "'fresh-only' corpus against it."
        )

    keys = {row_key(pool[i]) for i in chosen}
    docs: set[str] = set()
    for i in chosen:
        docs.update(row_docs(pool[i]))
    print(f"[raw_freshness] {AB_LABEL}: replayed {len(chosen):,} consumed rows "
          f"({got['total_tokens']:,} tokens) from {AB_POOL_KEY} and VERIFIED "
          f"them against {os.path.basename(results_path)} -- "
          f"{len(keys):,} row keys, {len(docs):,} source documents.")
    return {
        "label": AB_LABEL,
        "pool_key": AB_POOL_KEY,
        "seed": AB_SEED,
        "match_on": match_on,
        "target_tokens": target,
        "rows": len(chosen),
        "keys": keys,
        "docs": docs,
        "verified": {"replayed": got, "recorded": {k: recorded[k] for k in got}},
    }


# --------------------------------------------------------------------------- #
# fresh selection
# --------------------------------------------------------------------------- #
def fresh_rows(
    pool_key: str,
    exclusions: list[dict],
    *,
    pool_path: str | None = None,
    doc_level: bool = True,
) -> tuple[list[str], dict]:
    """Return the rows of ``pool_key`` no listed prior consumption touched.

    ``exclusions`` are dicts as produced by :func:`ab_consumed` (``label``,
    ``keys``, ``docs``). Every returned row is checked to be unique within the
    result and absent from every exclusion; a violation is a hard failure, so a
    caller can treat the return value as "no row here has ever been trained on"
    without re-deriving the argument.
    """
    pool = load_pool(pool_key, pool_path)
    if not pool:
        raise SystemExit(f"raw slice {pool_key!r} is empty.")

    ex_keys: set[str] = set()
    ex_docs: set[str] = set()
    for ex in exclusions:
        ex_keys |= set(ex.get("keys") or ())
        if doc_level:
            ex_docs |= set(ex.get("docs") or ())

    per_exclusion = [{"label": ex.get("label"), "pool_key": ex.get("pool_key"),
                      "consumed_rows": ex.get("rows"),
                      "consumed_keys": len(ex.get("keys") or ()),
                      "consumed_docs": len(ex.get("docs") or ()),
                      "verified": ex.get("verified")}
                     for ex in exclusions]

    fresh: list[str] = []
    seen: set[str] = set()
    dropped_key = dropped_doc = dropped_dup = 0
    by_source: dict[str, int] = {}
    for row in pool:
        k = row_key(row)
        if k in ex_keys:
            dropped_key += 1
            continue
        if doc_level and any(d in ex_docs for d in row_docs(row)):
            dropped_doc += 1
            continue
        if k in seen:
            dropped_dup += 1
            continue
        seen.add(k)
        fresh.append(json.dumps(row, allow_nan=False))
        src = row.get("source", "?")
        by_source[src] = by_source.get(src, 0) + 1

    if not fresh:
        raise SystemExit(
            f"every row of {pool_key!r} was excluded as already-trained; there "
            "is no fresh raw supply left in this slice.")

    report = {
        "pool_key": pool_key,
        "pool_rows": len(pool),
        "doc_level_exclusion": doc_level,
        "excluded_by_row_key": dropped_key,
        "excluded_by_source_document": dropped_doc,
        "dropped_duplicate_rows": dropped_dup,
        "fresh_rows": len(fresh),
        "fresh_rows_by_source": dict(sorted(by_source.items())),
        "proven_against": per_exclusion,
    }
    print(f"[raw_freshness] {pool_key}: {len(pool):,} rows -> {len(fresh):,} "
          f"never-trained rows (excluded {dropped_key:,} by row key, "
          f"{dropped_doc:,} by source document, {dropped_dup:,} in-pool "
          f"duplicates).")
    return fresh, report


def assert_no_repeats(lines: list[str], exclusions: list[dict],
                      *, doc_level: bool = True) -> None:
    """Hard-fail if any row repeats another or a previously-trained row.

    The last line of defence before a corpus is written: :func:`fresh_rows`
    already guarantees this, but a build may slice, shuffle or concatenate
    pools afterwards, and "we trained on nothing twice" is the one claim this
    whole lane rests on.
    """
    ex_keys: set[str] = set()
    ex_docs: set[str] = set()
    for ex in exclusions:
        ex_keys |= set(ex.get("keys") or ())
        if doc_level:
            ex_docs |= set(ex.get("docs") or ())
    seen: set[str] = set()
    for i, line in enumerate(lines):
        row = json.loads(line)
        k = row_key(row)
        if k in seen:
            raise SystemExit(
                f"[raw_freshness] row {i} repeats an earlier row in the same "
                "slice; refusing to emit a corpus with a repeated row.")
        if k in ex_keys:
            raise SystemExit(
                f"[raw_freshness] row {i} was already trained on (row key "
                "matches a recorded prior consumption); refusing to repeat it.")
        if doc_level and any(d in ex_docs for d in row_docs(row)):
            raise SystemExit(
                f"[raw_freshness] row {i} comes from a source document a prior "
                "run trained on; refusing to re-serve re-chunked text.")
        seen.add(k)
