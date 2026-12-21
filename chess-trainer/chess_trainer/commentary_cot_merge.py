"""
commentary_cot_merge.py -- merge every harvested lane into the next slice
=========================================================================

Task #482, step 6. The earlier versions each had their own builder because
each added one source (v2 the HF studies snapshot, v3 the Lichess crawl,
v4-v6 more of the same, v7/v8 the video lane). This pass adds several at once
-- the untouched annotated archives and a much wider video harvest -- so the
merge is factored out here: collect candidates from every lane, deduplicate
against *every* earlier version rather than just the immediate parent, grade
with the gate unchanged, and register the result.

Two things it does that the per-lane builders did not:

* **Dedup against the whole chain.** The per-lane builders deduped against
  their parent slice only. That was sound while each version was a strict
  superset of the last, but a lane that re-derives an old position from a new
  archive could otherwise reintroduce it. Here every registered version's
  FENs are pulled and unioned before anything is graded.
* **Per-source accounting.** Each candidate keeps its ``src``; the funnel
  records how many rows each archive/channel contributed at every stage, so
  the per-source yield table is a by-product of the build rather than an
  archaeology exercise afterwards.

The gate itself is untouched: same comment filter, same NAG/mistake rule,
same ``cp_loss <= COMMENTARY_MAX_CP_LOSS`` at ``COMMENTARY_DEPTH``. Supply is
the only variable in this task; loosening the gate would make the new slice
incomparable with every existing one.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_cot_merge
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random

import chess

from chess_trainer import chess_core
from chess_trainer import commentary_cot_pipeline as base
from chess_trainer import dataset_registry
from chess_trainer import harvest_stop
from chess_trainer.commentary_funnel import Funnel
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
DIR = f"{ART}/commentary_harvest"
MAX_CP = base.MAX_CP

VER = int(os.environ.get("COMMENTARY_HARVEST_V", "9"))
BASE_KEY = f"commentary_cot_cp{MAX_CP}_v{VER - 1}"
BASE_PATH = f"{ART}/commentary_cot_slice_v{VER - 1}.jsonl"
OUT_PATH = f"{ART}/commentary_cot_slice_v{VER}.jsonl"
OUT_KEY = f"commentary_cot_cp{MAX_CP}_v{VER}"

CANDIDATES_PATH = f"{DIR}/merged_candidates.jsonl"
GRADED_LOG = f"{DIR}/graded.jsonl"
GRADED_NAME = f"commentary_cot_graded_merge_v{VER}.jsonl"
FUNNEL_PATH = f"{ART}/commentary_funnel_merge.json"
STATS_PATH = f"{DIR}/merge_stats.json"

# Every earlier version, oldest first. Dedup runs against the union of all of
# them, not just the parent.
PRIOR_KEYS = [f"commentary_cot_cp{MAX_CP}_all"] + [
    f"commentary_cot_cp{MAX_CP}_v{i}" for i in range(2, VER)]

# Candidate lanes: (source label, path). Missing lanes are skipped with a
# loud note -- a silently absent lane is how a harvest quietly under-delivers.
LANES = (
    # The source used through v8. Its candidates are mostly already covered by
    # the prior versions and will dedup away, but "mostly" was never measured:
    # earlier versions subsampled and graded at different times, so any
    # position that never made it in is free supply.
    ("baseline", f"{ART}/commentary_cot_candidates.jsonl"),
    ("archives", f"{ART}/annotated_archives/archive_candidates.jsonl"),
    ("video", f"{ART}/video_harvest/candidates.jsonl"),
    ("crawl", f"{ART}/lichess_crawl/candidates.jsonl"),
)


def _log(*a) -> None:
    print(*a, flush=True)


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


# --------------------------------------------------------------------------- #
# prior versions
# --------------------------------------------------------------------------- #
def prior_fens() -> tuple[set[str], list[dict]]:
    """FENs covered by every registered version + the parent slice's rows."""
    fens: set[str] = set()
    base_rows: list[dict] = []
    for key in PRIOR_KEYS + [BASE_KEY]:
        path = f"{ART}/_prior_{key}.jsonl"
        if key == BASE_KEY:
            path = BASE_PATH
        if not os.path.exists(path):
            try:
                dataset_registry.pull(key, path, path.replace(".jsonl", ".meta.json"))
            except Exception as e:
                _log(f"  prior {key}: unavailable ({type(e).__name__}: {e})")
                continue
        if not os.path.exists(path):
            _log(f"  prior {key}: unavailable")
            continue
        n = 0
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("fen"):
                    fens.add(r["fen"])
                n += 1
                if key == BASE_KEY:
                    rows.append(r)
        _log(f"  prior {key}: {n:,} rows")
        if key == BASE_KEY:
            base_rows = rows
        elif path.startswith(f"{ART}/_prior_"):
            os.remove(path)  # only its FENs were needed
    if not base_rows:
        raise SystemExit(
            f"Base slice {BASE_KEY!r} not found locally or in the registry; "
            f"refusing to build v{VER} without the proven base.")
    _log(f"prior coverage: {len(fens):,} distinct FENs across "
         f"{len(PRIOR_KEYS) + 1} registered versions")
    return fens, base_rows


# --------------------------------------------------------------------------- #
# candidates
# --------------------------------------------------------------------------- #
def build_candidates(base_fens: set[str], funnel: Funnel) -> int:
    if os.path.exists(CANDIDATES_PATH):
        n = sum(1 for ln in open(CANDIDATES_PATH) if ln.strip())
        _log(f"[1/3] candidates already merged: {n:,} rows")
        return n
    seen: set[str] = set()
    n = 0
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for lane, path in LANES:
            if not os.path.exists(path):
                _log(f"  lane {lane}: no candidates file at {path} -- skipped")
                continue
            k = 0
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    src = row.get("src") or lane
                    funnel.bump("lane_candidates", src=src)
                    fen = row.get("fen")
                    if not fen or not row.get("comment") or not row.get("move"):
                        funnel.bump("malformed", src=src)
                        continue
                    if fen in seen:
                        funnel.bump("dedup_within_run", src=src)
                        continue
                    seen.add(fen)
                    if fen in base_fens:
                        funnel.bump("dedup_vs_prior_versions", src=src)
                        continue
                    funnel.bump("unique_candidates", src=src)
                    # Stamp the resolved source onto the row. The baseline
                    # lane's candidates predate per-source tagging, so without
                    # this they reach grading as "?" and drop out of the
                    # per-source yield table at exactly the stage that matters.
                    row["src"] = src
                    out.write(json.dumps(row) + "\n")
                    n += 1
                    k += 1
            _log(f"  lane {lane}: {k:,} new unique-FEN candidates")
    os.replace(tmp, CANDIDATES_PATH)
    _log(f"[1/3] {n:,} merged candidates -> {CANDIDATES_PATH}")
    _update_stats(candidates_new=n, prior_fens=len(base_fens))
    return n


# --------------------------------------------------------------------------- #
# prior graded logs -- never pay Stockfish twice for the same position
# --------------------------------------------------------------------------- #
def _read_graded(path: str, into: dict[str, int | None]) -> int:
    """Fold one append-only graded log (``{fen, cp_loss}`` lines) into ``into``."""
    n = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                into[rec["fen"]] = rec.get("cp_loss")
            except (json.JSONDecodeError, KeyError):
                continue  # torn tail from a mid-write reboot
            n += 1
    return n


def prior_graded_log_names(exclude: str | None = None) -> list[str]:
    """Every graded-log name any commentary lane has ever mirrored.

    The registry (git-tracked) is the authoritative list; a static set of the
    known lane names is unioned in so a log that exists in object storage
    without a pointer entry is still found. The calling lane's own log is
    excluded (``exclude``, default this merge's) -- it is that run's *resume*
    state and is consulted separately.
    """
    names: set[str] = set()
    for entry in dataset_registry.list_datasets():
        key = entry.get("key", "")
        if key.startswith("log:commentary_cot_graded_"):
            names.add(key[len("log:"):])
    names.update({
        "commentary_cot_graded_all.jsonl",       # base pipeline (ALL mode)
        "commentary_cot_graded_studies.jsonl",   # v2 studies (never self-mirrored)
        "commentary_cot_graded_lichess.jsonl",   # v3 crawl
        "commentary_cot_graded_books.jsonl",     # PD books lane
    })
    for i in range(2, VER + 1):
        names.add(f"commentary_cot_graded_lichess_v{i}.jsonl")
        names.add(f"commentary_cot_graded_video_v{i}.jsonl")
        names.add(f"commentary_cot_graded_merge_v{i}.jsonl")
    names.discard(exclude if exclude is not None else GRADED_NAME)
    return sorted(names)


def prior_graded(exclude: str | None = None) -> dict[str, int | None]:
    """fen -> cp_loss union of every prior graded log, rejects included.

    The gate keeps ~0.4% of what it grades, so nearly all the money spent on
    Stockfish buys *rejections* -- and the merge used to re-buy every one of
    them because dedup only ran against the kept rows inside registered
    slices. The append-only graded logs record every position ever scored;
    consulting their union makes re-grading a position that any lane already
    paid for impossible.
    """
    union: dict[str, int | None] = {}
    n_logs = 0
    os.makedirs(DIR, exist_ok=True)  # video's union call may run before merge
    for name in prior_graded_log_names(exclude):
        found = False
        # Local and mirrored copies of the same log can diverge (a stale
        # local file vs progress mirrored from another workspace, or vice
        # versa), so both are read and unioned -- never one by existence.
        tmp = f"{DIR}/_prior_graded_{name}"
        if os.path.exists(tmp) or dataset_registry.pull_log(name, tmp):
            n = _read_graded(tmp, union)
            _log(f"  prior graded log {name} (mirror): {n:,} lines")
            os.remove(tmp)
            found = True
        local = f"{ART}/{name}"  # pipeline/v2/v3/books write logs at this path
        if os.path.exists(local):
            n = _read_graded(local, union)
            _log(f"  prior graded log {name} (local): {n:,} lines")
            # Migration for lanes that never mirrored their log (v2 studies):
            # a local copy found here gets pushed so the union survives this
            # environment. push_log refuses to shorten a longer mirror.
            dataset_registry.push_log(name, local)
            found = True
        if found:
            n_logs += 1
    _log(f"prior graded coverage: {len(union):,} distinct FENs "
         f"across {n_logs} logs")
    return union


# --------------------------------------------------------------------------- #
# grading (gate unchanged)
# --------------------------------------------------------------------------- #
def grade_candidates(funnel: Funnel) -> list[dict]:
    rows = []
    with open(CANDIDATES_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(base.SEED).shuffle(rows)

    dataset_registry.pull_log(GRADED_NAME, GRADED_LOG)
    done: dict[str, int | None] = {}
    if os.path.exists(GRADED_LOG):
        _read_graded(GRADED_LOG, done)
    prior = prior_graded()
    todo = [r for r in rows
            if r["fen"] not in done and r["fen"] not in prior]
    n_skip = sum(1 for r in rows
                 if r["fen"] not in done and r["fen"] in prior)
    if done:
        _log(f"  resume: {len(done):,} already graded this merge")
    _log(f"  {n_skip:,} candidates already graded by earlier logs "
         f"(skipped); {len(todo):,} to grade")

    push_every = int(os.environ.get("COMMENTARY_GRADE_PUSH_EVERY", "20000"))
    if todo:
        try:
            with open(GRADED_LOG, "a") as log, \
                    mp.Pool(base.PROCS, initializer=base._worker_init) as pool:
                for i, (row, res) in enumerate(
                        zip(todo, pool.imap(base._grade_one, todo, chunksize=8))):
                    loss = None if res is None else res[1]
                    done[row["fen"]] = loss
                    log.write(json.dumps({"fen": row["fen"], "cp_loss": loss}) + "\n")
                    if (i + 1) % 2000 == 0:
                        log.flush()
                        _log(f"  graded {i + 1:,}/{len(todo):,}")
                        # Arm-file abort boundary (task #504), at a flush so
                        # the mirror below sees every paid row.
                        harvest_stop.check("merge grading")
                    if push_every and (i + 1) % push_every == 0:
                        log.flush()
                        dataset_registry.push_log(GRADED_NAME, GRADED_LOG)
        except harvest_stop.HarvestStopped:
            # The with-block closed (so flushed) the log on the way out;
            # mirror what was paid for before propagating the stop.
            dataset_registry.push_log(GRADED_NAME, GRADED_LOG)
            raise
        dataset_registry.push_log(GRADED_NAME, GRADED_LOG)

    kept = []
    n_prior_kept = n_prior_rej = 0
    for r in rows:
        src = r.get("src", "?")
        fen = r["fen"]
        if fen in done:
            loss = done[fen]
        elif fen in prior:
            # Reused from an earlier lane's graded log: Stockfish was never
            # consulted this run. Same frozen gate, separate funnel stages so
            # the money saved is visible.
            loss = prior[fen]
            if loss is None or loss > MAX_CP:
                funnel.bump("prior_graded_rejected", src=src)
                n_prior_rej += 1
                continue
            funnel.bump("prior_graded_kept", src=src)
            n_prior_kept += 1
            r["cp_loss"] = loss
            funnel.bump("kept", src=src)
            kept.append(r)
            continue
        else:
            funnel.bump("grade_missing", src=src)
            continue
        if loss is None:
            funnel.bump("grade_unscorable", src=src)
            continue
        if loss > MAX_CP:
            funnel.bump("grade_cp_reject", src=src)
            continue
        r["cp_loss"] = loss
        funnel.bump("kept", src=src)
        kept.append(r)
    rate = len(kept) / max(len(rows), 1)
    _log(f"[2/3] gate cp_loss <= {MAX_CP} @ depth {base.DEPTH}: "
         f"{len(kept):,}/{len(rows):,} kept ({rate:.1%}); "
         f"{n_prior_kept + n_prior_rej:,} reused from prior graded logs "
         f"({n_prior_kept:,} previously kept, {n_prior_rej:,} previously rejected)")
    _update_stats(graded=len(rows), kept=len(kept), keep_rate=round(rate, 4),
                  prior_reused_kept=n_prior_kept,
                  prior_reused_rejected=n_prior_rej,
                  graded_fresh=len(todo))
    return kept


def format_new_rows(kept: list[dict]) -> list[dict]:
    """Exact CoT-format rows, same schema as every earlier slice version."""
    out = []
    for row in kept:
        board = chess.Board(row["fen"])
        try:
            b2 = chess_core.board_from_uci_moves(row.get("moves") or [])
            if b2.fen() == row["fen"]:
                board = b2
        except ValueError:
            pass  # FEN-setup studies: history unavailable, prompt says (none)
        move = chess.Move.from_uci(row["move"])
        out.append({
            "prompt": chess_core.render_prompt(board, cot=True),
            "completion": chess_core.render_cot_completion(row["comment"], move),
            "best_move": row["move"],
            "fen": row["fen"],
            "ply": row["ply"],
            "src": row.get("src", ""),
        })
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    os.makedirs(DIR, exist_ok=True)
    funnel = Funnel.load(FUNNEL_PATH, f"merge -> v{VER}")
    funnel.path = FUNNEL_PATH

    base_fens, base_rows = prior_fens()
    n_cand = build_candidates(base_fens, funnel)
    if n_cand == 0:
        raise SystemExit("No new candidates survived dedup -- nothing to build.")
    kept = grade_candidates(funnel)
    funnel.save()
    if not kept:
        raise SystemExit("0 rows survived the gate -- not registering a slice.")

    new_rows = format_new_rows(kept)
    n_total = len(base_rows) + len(new_rows)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        for r in base_rows + new_rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, OUT_PATH)
    _log(f"[3/3] wrote {n_total:,} rows ({len(base_rows):,} base + "
         f"{len(new_rows):,} new) -> {OUT_PATH}")

    stats = {}
    if os.path.exists(STATS_PATH):
        try:
            stats = json.load(open(STATS_PATH))
        except (OSError, json.JSONDecodeError):
            stats = {}
    params = {
        "base_key": BASE_KEY,
        "base_rows": len(base_rows),
        "new_rows": len(new_rows),
        "new_sources": "untouched annotated archives (chessclip sub-collections) "
                       "+ wide video-transcript harvest against a TWIC-scale "
                       "games index",
        "deduped_against": PRIOR_KEYS + [BASE_KEY],
        "max_cp_loss": MAX_CP,
        "depth": base.DEPTH,
        "seed": base.SEED,
        "format": "cot reason-then-move (human commentary)",
        "gate": "unchanged from v2..v8 (comment filter, NAG/mistake rule, "
                "cp_loss <= MAX_CP at COMMENTARY_DEPTH)",
        "per_source_yield": funnel.yield_table(),
        "harvest_stats": stats,
    }
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": n_total, "exhausted": True, "params": params})
    dataset_registry.push(OUT_KEY, OUT_PATH, meta_path,
                          rows=n_total, exhausted=True, params=params)
    _log(f"registered dataset key: {OUT_KEY} ({n_total:,} rows)")
    _update_stats(total_rows=n_total, new_rows=len(new_rows), out_key=OUT_KEY)
    _log(funnel.render(f"merge -> {OUT_KEY}"))


if __name__ == "__main__":
    main()
