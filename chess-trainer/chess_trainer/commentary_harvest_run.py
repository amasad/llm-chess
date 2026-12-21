"""
commentary_harvest_run.py -- the task #482 commentary supply campaign
====================================================================

One phased, restart-proof driver for growing the grounded commentary slice
past the point where a corpus build has to repeat rows. The 5x scale run
blended 8% CoT into 10M rows from a 162,687-row slice -- each of its five
2M-row shards reported "unique", but the same rows went into all five, so the
corpus repeated ~5x and no future scale point can separate a data effect from
a repetition effect.

Phases (``HARVEST_PHASES``, comma-separated; default: all, in order). Each
writes a marker under ``artifacts/commentary_harvest/`` so a reaped or
restarted workflow resumes instead of redoing work:

``baseline``  re-run the *existing* source through the newly instrumented
              gate to establish the funnel every later claim is measured
              against. No new data, just numbers.
``archives``  sweep the cheap untouched sources first: the four
              sub-collections of the chessclip sibling tarball.
``twic``      acquire the big weekly archives (The Week In Chess). No
              comments -- this is games-index supply.
``index``     rebuild the games index from everything acquired. This is the
              single highest-leverage step for video yield.
``video``     re-run the video harvest wide against the bigger index.
``merge``     merge + dedup against every earlier slice version + grade
              (gate unchanged) + register + mirror as the next version.
``rawtext``   top up the raw-prose overflow slice from the transcripts the
              video phase just fetched (free: they are already on disk).
``report``    per-source yield table, measured ceiling, research notes.

Ownership (task #504): the run reports through the standard run-status
machinery. Creating the writer acquires the single-writer lease (pid +
boot-id, atomic flock, dead-owner takeover), so a second harvester started
against a live one -- a rebooted container racing a surviving process, or a
manual start -- refuses *before any side effect* and exits with
``EXIT_LEASE_HELD`` (3). The launcher treats that as "leave the live owner
alone", not as a crash to retry.

Abort contract: the launcher exports ``HARVEST_ARM_FILE``; phase boundaries
and the long inner loops (TWIC issues, crawl exports, video fetches, grading
flushes) poll it via :mod:`chess_trainer.harvest_stop`. Removing the arm file
stops the run at the next such boundary -- append-only logs are pushed first
-- and the run exits ``EXIT_ARM_STOP`` (4) with the status doc marked
``stopped``. Standalone runs (env unset) are unaffected.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_harvest_run
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

from chess_trainer import harvest_stop
from chess_trainer import run_status

ART = "chess-trainer/artifacts"
DIR = f"{ART}/commentary_harvest"
FUNNEL_BASELINE = f"{ART}/commentary_funnel_baseline.json"
FUNNEL_ARCHIVES = f"{ART}/commentary_funnel_archives.json"
FUNNEL_MERGE = f"{ART}/commentary_funnel_merge.json"
RESULTS_PATH = "chess-trainer/docs/research/commentary_supply_results.json"

ALL_PHASES = ("baseline", "archives", "twic", "crawl", "index", "video",
              "merge", "rawtext", "report")

# One shared run doc/lease for the whole campaign; every re-arm and every
# supervisor retry attaches to it (sessions increment) instead of forking a
# fresh doc that would hide the resume history.
RUN_ID = os.environ.get("HARVEST_RUN_ID", "commentary-harvest")

# Exit codes the launcher's supervisor distinguishes from a crash:
EXIT_LEASE_HELD = 3   # a LIVE owner holds the lease -- do not retry
EXIT_ARM_STOP = 4     # arm file removed -- clean abort, do not retry

# python-chess logs every unparseable SAN at ERROR; these archives are full of
# them and the noise buries the funnel output.
logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)


def _log(*a) -> None:
    print(*a, flush=True)


def _marker(name: str) -> str:
    return f"{DIR}/phase_{name}.done"


def _done(name: str) -> bool:
    return os.path.exists(_marker(name))


def _finish(name: str, **fields) -> None:
    os.makedirs(DIR, exist_ok=True)
    with open(_marker(name), "w") as f:
        json.dump({"phase": name, "at": time.time(), **fields}, f, indent=2)


def _read_marker(name: str) -> dict:
    try:
        with open(_marker(name)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


# --------------------------------------------------------------------------- #
# phase 1 -- baseline funnel on the already-consumed source
# --------------------------------------------------------------------------- #
def phase_baseline() -> None:
    """Instrument before harvesting: the funnel for the source we already had."""
    from chess_trainer import commentary_cot_pipeline as P
    from chess_trainer.commentary_funnel import Funnel

    f = Funnel("baseline: chessgpt_data/annotated_pgn", FUNNEL_BASELINE)
    shards = P._download_shards()
    f.note_source("chessgpt_annotated", kind="annotated",
                  url="hf:Waterhorse/chess_data chessgpt_data/annotated_pgn",
                  note="the only structured source used through slice v8",
                  mb=round(sum(os.path.getsize(p) for p in shards) / 1e6, 1),
                  files=len(shards))
    # Writes the candidates as well as counting them: the merge treats this
    # source as its own lane, so anything the earlier versions never graded is
    # picked up instead of being re-measured and thrown away.
    P.build_candidates(shards, funnel=f)
    f.save()
    _log(f.render("baseline (source used through v8)"))
    _finish("baseline", unique_candidates=f.get("unique_candidates"))


# --------------------------------------------------------------------------- #
# phase 2 -- cheap untouched sources
# --------------------------------------------------------------------------- #
def phase_archives() -> None:
    from chess_trainer import commentary_archives as A
    from chess_trainer.commentary_funnel import Funnel

    f = Funnel.load(FUNNEL_ARCHIVES, "annotated archives")
    f.path = FUNNEL_ARCHIVES
    srcs = A.annotated_sources()
    if not srcs:
        raise SystemExit("[archives] no annotated archives could be fetched")
    n = A.build_archive_candidates(srcs, funnel=f)
    _finish("archives", candidates=n,
            sources={k: len(v) for k, v in srcs.items()})


# --------------------------------------------------------------------------- #
# phase 3 -- big weekly archives (games-index supply)
# --------------------------------------------------------------------------- #
def phase_twic() -> None:
    from chess_trainer import commentary_archives as A

    paths = A.ensure_twic()
    mb = sum(os.path.getsize(p) for p in paths) / 1e6
    _log(f"[twic] {len(paths):,} issues, {mb:,.0f} MB")
    _finish("twic", issues=len(paths), mb=round(mb, 1))


# --------------------------------------------------------------------------- #
# phase 4 -- rebuild the games index
# --------------------------------------------------------------------------- #
def _iter_log_pgns(path: str, field: str):
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line).get(field)
            except (json.JSONDecodeError, AttributeError):
                continue
            if t:
                yield t


def phase_crawl() -> None:
    """Continue the Lichess study/broadcast crawl that produced v2..v8.

    Two reasons this runs before the index rather than after: the exports are
    annotated PGN (structured commentary supply) *and* ground-truth games the
    video lane can align against, and the index build is resumable per file,
    so putting the crawl first means one index pass covers both.

    The per-study export is throttled to ~8/min, so volume comes from the
    author bulk export (one request = a user's entire public study list) and
    from broadcast rounds (one request = a whole tournament round). The seed
    study fetch exists to discover author names; it is deliberately small.
    """
    os.environ.setdefault("LICHESS_SEED_STUDIES", "300")
    os.environ.setdefault("LICHESS_MAX_AUTHORS", "2000")
    os.environ.setdefault("LICHESS_MAX_ROUNDS", "2500")
    os.environ.setdefault("LICHESS_BC_PAGES", "60")
    from chess_trainer import commentary_cot_v3 as V3
    V3.crawl()
    raw = f"{ART}/lichess_crawl/exports_raw.jsonl"
    n = mb = 0
    if os.path.exists(raw):
        mb = os.path.getsize(raw) / 1e6
        with open(raw, errors="replace") as fh:
            n = sum(1 for ln in fh if ln.strip())
    cands = build_crawl_candidates()
    _finish("crawl", exports=n, mb=round(mb, 1), candidates=cands)


CRAWL_CANDIDATES = f"{ART}/lichess_crawl/candidates.jsonl"


def build_crawl_candidates() -> int:
    """Gate the crawl's PGN exports into merge candidates, fully counted.

    Uses the shared ``iter_game_candidates`` walk rather than the v3 module's
    private one, so the crawl lane's rejections land in the same funnel stages
    as every other lane and the per-source yield table can compare them.
    """
    import io
    import chess.pgn
    from chess_trainer import commentary_cot_pipeline as P
    from chess_trainer.commentary_funnel import Funnel

    raw = f"{ART}/lichess_crawl/exports_raw.jsonl"
    if not os.path.exists(raw):
        _log("  [crawl] no exports log -- no candidates")
        return 0
    f = Funnel("lichess crawl", f"{ART}/commentary_funnel_crawl.json")
    f.note_source("lichess_crawl", kind="annotated",
                  url="https://lichess.org/api (studies + broadcast rounds)",
                  note="continued crawl of the exports that produced v2..v8",
                  mb=round(os.path.getsize(raw) / 1e6, 1))
    seen: set[str] = set()
    n = 0
    tmp = CRAWL_CANDIDATES + ".tmp"
    os.makedirs(os.path.dirname(CRAWL_CANDIDATES), exist_ok=True)
    with open(tmp, "w") as out:
        for rec_text in _iter_log_pgns(raw, "pgn"):
            stream = io.StringIO(rec_text)
            while True:
                try:
                    game = chess.pgn.read_game(stream)
                except Exception:
                    break
                if game is None:
                    break
                f.bump("games_seen", src="lichess_crawl")
                for fen, moves, move, ply, comment in P.iter_game_candidates(
                        game, funnel=f, src="lichess_crawl"):
                    if fen in seen:
                        f.bump("dedup_within_run", src="lichess_crawl")
                        continue
                    seen.add(fen)
                    f.bump("unique_candidates", src="lichess_crawl")
                    out.write(json.dumps({
                        "fen": fen, "moves": moves, "move": move,
                        "ply": ply, "comment": comment,
                        "src": "lichess_crawl",
                    }) + "\n")
                    n += 1
    os.replace(tmp, CRAWL_CANDIDATES)
    f.save()
    _log(f.render("lichess crawl"))
    _log(f"  [crawl] {n:,} unique-FEN candidates -> {CRAWL_CANDIDATES}")
    return n


def phase_index() -> None:
    from chess_trainer import commentary_archives as A
    from chess_trainer import commentary_games_index as G
    from chess_trainer import commentary_cot_pipeline as P
    from chess_trainer import dataset_registry

    files: dict[str, list[str]] = {}
    files.update(A.ensure_chessclip())
    twic_dir = A.TWIC_DIR
    if os.path.isdir(twic_dir):
        tw = sorted(os.path.join(twic_dir, f) for f in os.listdir(twic_dir)
                    if f.endswith(".pgn"))
        if tw:
            files["twic"] = tw

    # The jsonl-of-PGN logs (crawl, broadcasts, ChessGPT shards) are spilled
    # to chunked PGN files rather than held in memory -- they are GB-scale.
    spill = f"{ART}/annotated_archives/index_spill"
    for name, path, field, mirror in (
        ("lichess_crawl", f"{ART}/lichess_crawl/exports_raw.jsonl", "pgn",
         "lichess_crawl_exports_raw.jsonl"),
        ("lichess_broadcast", f"{ART}/video_harvest/broadcast_pgns.jsonl", "pgn",
         "video_harvest_broadcast_pgns.jsonl"),
    ):
        if not os.path.exists(path):
            try:
                dataset_registry.pull_log(mirror, path)
            except Exception as e:
                _log(f"  [index] {mirror}: {type(e).__name__} {e}")
        if not os.path.exists(path):
            continue
        chunks = G.materialize_blobs(name, _iter_log_pgns(path, field), spill)
        if chunks:
            files[name] = chunks
            _log(f"  [index] {name}: {len(chunks)} PGN chunk file(s)")

    def _shard_texts():
        for shard in P._download_shards():
            yield from _iter_log_pgns(shard, "text")

    chunks = G.materialize_blobs("chessgpt_annotated", _shard_texts(), spill)
    if chunks:
        files["chessgpt_annotated"] = chunks
        _log(f"  [index] chessgpt_annotated: {len(chunks)} PGN chunk file(s)")

    counts = G.build(files, rebuild=os.environ.get("INDEX_REBUILD", "0") == "1")
    idx = G.GamesIndex()
    _log(f"[index] final: {idx.n_games:,} games, {len(idx):,} pairs, "
         f"{len(idx.surnames()):,} surnames")
    _finish("index", games=idx.n_games, pairs=len(idx), sources=counts)
    idx.close()


# --------------------------------------------------------------------------- #
# phase 5 -- video harvest, wide
# --------------------------------------------------------------------------- #
def phase_video() -> None:
    from chess_trainer import commentary_cot_video as V
    V.main()
    stats = {}
    if os.path.exists(V.STATS_PATH):
        with open(V.STATS_PATH) as f:
            stats = json.load(f)
    _finish("video", **{k: v for k, v in stats.items()
                        if isinstance(v, (int, float, str))})


# --------------------------------------------------------------------------- #
# phase 6 -- merge, dedup, grade, register
# --------------------------------------------------------------------------- #
def phase_merge() -> None:
    from chess_trainer import commentary_cot_merge as M
    M.main()
    _finish("merge")


# --------------------------------------------------------------------------- #
# phase 7 -- report
# --------------------------------------------------------------------------- #
def phase_rawtext() -> None:
    """Top up the raw-prose overflow slice.

    The transcripts were fetched anyway (the video lane retains every one,
    aligned or not), so the marginal cost of a bigger raw slice is chunking
    time. It matters because raw prose is what ``COT_FILL=raw`` uses to cover
    a structured shortfall: a bigger raw slice is what keeps the blend from
    having to repeat while the structured lane catches up.
    """
    os.environ.setdefault("RAWTEXT_VERSION", os.environ.get("RAWTEXT_V", "v3"))
    os.environ.setdefault("RAWTEXT_SOURCES", "pgn,video")
    from chess_trainer import rawtext_pipeline as R
    R.main()
    _finish("rawtext", version=os.environ["RAWTEXT_VERSION"])


def phase_report() -> None:
    from chess_trainer import commentary_supply_report as R
    R.main()
    _finish("report")


PHASES = {
    "baseline": phase_baseline,
    "archives": phase_archives,
    "twic": phase_twic,
    "crawl": phase_crawl,
    "index": phase_index,
    "video": phase_video,
    "merge": phase_merge,
    "rawtext": phase_rawtext,
    "report": phase_report,
}


def main() -> int:
    want = [p.strip() for p in
            os.environ.get("HARVEST_PHASES", ",".join(ALL_PHASES)).split(",")
            if p.strip()]
    bad = [p for p in want if p not in PHASES]
    if bad:
        raise SystemExit(f"unknown phase(s) {bad}; known: {list(PHASES)}")
    force = {p.strip() for p in os.environ.get("HARVEST_FORCE", "").split(",")}

    # Acquire the single-writer lease BEFORE any side effect (downloads,
    # log appends, grading). A live foreign owner means a surviving prior
    # harvester is still working; refusing here is the whole point.
    try:
        rs = run_status.RunStatus(
            RUN_ID, kind="harvest", total_steps=len(want),
            phase="starting", phases=",".join(want))
    except run_status.LeaseHeldError as e:
        _log(f"[harvest] {e}")
        _log("[harvest] a LIVE harvester already owns this run; refusing to "
             "start a second (exit 3). Remove nothing -- the owner resumes "
             "its own work.")
        return EXIT_LEASE_HELD

    os.makedirs(DIR, exist_ok=True)
    _log(f"[harvest] phases: {' -> '.join(want)}")

    def _stopped(where: str) -> int:
        _log(f"[harvest] arm file removed -- clean stop at {where}. "
             f"Re-arm to resume from the phase markers (exit 4).")
        rs.update(phase=f"stopped:{where}", state="stopped", force=True)
        return EXIT_ARM_STOP

    for i, name in enumerate(want):
        if harvest_stop.stop_requested():
            return _stopped(f"before phase {name}")
        if _done(name) and name not in force:
            _log(f"[harvest] {name}: already done "
                 f"({_read_marker(name)}); skipping")
            rs.update(step=i + 1, force=True)
            continue
        t0 = time.time()
        _log(f"\n{'=' * 70}\n[harvest] phase {name}\n{'=' * 70}")
        rs.update(step=i, phase=name, force=True)
        try:
            PHASES[name]()
        except harvest_stop.HarvestStopped as e:
            return _stopped(e.where)
        except BaseException as e:
            rs.fail(f"phase {name}: {type(e).__name__}: {e}")
            raise
        rs.update(step=i + 1, force=True)
        _log(f"[harvest] phase {name} finished in {time.time() - t0:.0f}s")
    _log("[harvest] all requested phases complete")
    rs.finish(note=f"phases complete: {','.join(want)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
