"""
scale30m_run.py -- 10M -> 30M endgame-weighted SFT continuation (the 100M gate)
===============================================================================

The next point on the data-scale curve (1M -> 2M -> 10M -> **30M cumulative**),
with a deliberately different composition. We do NOT start over: training
**resumes from the 10M campaign's final Tinker state checkpoint** (the
``scale10m_sft`` lineage) and continues for one epoch over a ~20M-position
**incremental** corpus the model has never seen:

* **General slice** -- the Lichess-evals cache is a deduplicated, append-only
  stream, so rows ``[10M, 10M+N)`` are disjoint-by-construction from the rows
  the 10M run trained on (rows ``[0, 10M)``). We top the cache up past the 10M
  offset and take only the new tail.
* **Endgame slice** -- a fresh Syzygy generation under a NEW seed, explicitly
  deduped against (a) the entire seed-0 endgame cache the 10M/endgame-heavy
  runs drew from and (b) every <=5-piece FEN in the general cache (old + new),
  so the slice is provably new data. It is ~30-35%% of the new slice, landing
  the cumulative 30M corpus at ~20-25%% endgame (up from 2%%) -- the published
  +350-Elo completion lever.

Phases (each resumable, mirroring scale10m_run):

  0. Arm-file gate / in-flight campaign resume.
  1. Seed the ``scale30m_sft`` state pointer from ``scale10m_sft`` (never
     touching the registry default), then **verify the resumed state loads**:
     save a sampler from the resumed training client and bench it (8+4 games)
     against the 10M baseline BEFORE burning days of training.
  2. Build the incremental corpus (counts + disjointness recorded in the
     report; hard-fail on a short general stream or an empty/short endgame
     slice), mirrored to object storage via the dataset registry.
  3. Globally shuffle + shard (~2.1M-row shards).
  4. Train the shards sequentially on **Tinker**, every shard chained with
     SFT_RESUME=1 (shard 0 resumes the 10M state), all reporting into ONE
     campaign run doc so status/Bench Watcher see a single trajectory.
  5. Final 20+20 benchmark (greedy + the shipped best-of-N legal majority
     vote), milestone registry annotation (default untouched), per-shard
     auto-entry pruning, and a written scale-curve verdict with an explicit
     100M go/no-go recommendation.

Launch (arm-file guarded workflow "Scale 30M SFT Run")::

    touch chess-trainer/artifacts/.arm-scale30m
    # then restart the workflow

Once in flight (campaign file says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted; override in the workflow command):
  CKPT_PREFIX            scale30m_        pointer namespace (set before import!)
  RESUME_FROM_POINTER    scale10m_sft     flat state pointer we warm-start from
  LORA_RANK              128              must match the 10M run
  GENERAL_OFFSET_ROWS    10000000         cache rows consumed by the 10M run
  GENERAL_NEW_ROWS       13700000         new general rows (cache tail)
  ENDGAME_NEW_ROWS       6300000          new Syzygy rows (seed 1)
  ENDGAME_SEED           1                fresh endgame cache lineage
  PUBLIC_MIN_DEPTH       20               must match the 10M run's cache key
  CORPUS_OUT             artifacts/scale30m_sft_dataset.jsonl
  SHARD_ROWS             2100000
  SFT_BATCH_SIZE         128
  SFT_EPOCHS             1                (per shard; shards chain into 1 epoch)
  SFT_BENCH_EVERY        3000             bench-watcher cadence (campaign steps)
  SFT_CHECKPOINT_EVERY   250              durable-resume cadence (per shard)
  SFT_CHECKPOINT_MAX_SECONDS 1800         wall-clock checkpoint ceiling
  BENCH_GAMES            20               final benchmark games per policy
  RESUME_CHECK_GAMES     8                step-0 resume sanity bench games
  RUN_ID                 scale30m_sft
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
import uuid

_DEFAULTS = {
    "CKPT_PREFIX":          "scale30m_",
    "RESUME_FROM_POINTER":  "scale10m_sft",
    "LORA_RANK":            "128",
    "GENERAL_OFFSET_ROWS":  "10000000",
    "GENERAL_NEW_ROWS":     "13700000",
    "ENDGAME_NEW_ROWS":     "6300000",
    "ENDGAME_SEED":         "1",
    "PUBLIC_MIN_DEPTH":     "20",
    "CORPUS_OUT":           "chess-trainer/artifacts/scale30m_sft_dataset.jsonl",
    "SHARD_ROWS":           "2100000",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "3000",
    "SFT_CHECKPOINT_EVERY": "250",
    # Wall-clock ceiling between durable checkpoints (task #504): 250 steps
    # is 13 minutes on a fast pool and 3+ hours on a congested one, and a
    # box that reboots more often than the step interval makes the run
    # immortal-but-frozen. Pinned here so the campaign env states it even if
    # the config default drifts.
    "SFT_CHECKPOINT_MAX_SECONDS": "1800",
    "BENCH_GAMES":          "20",
    "RESUME_CHECK_GAMES":   "8",
    "RUN_ID":               "scale30m_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-scale30m"
CORPUS_OUT    = os.environ["CORPUS_OUT"]
SHARD_ROWS    = int(os.environ["SHARD_ROWS"])
BENCH_GAMES   = int(os.environ["BENCH_GAMES"])
RUN_ID        = os.environ["RUN_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
GEN_NEW       = int(os.environ["GENERAL_NEW_ROWS"])
END_NEW       = int(os.environ["ENDGAME_NEW_ROWS"])
END_SEED      = int(os.environ["ENDGAME_SEED"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]

CAMPAIGN_PATH = f"{ART}/scale30m_campaign.json"
REPORT_PATH   = f"{ART}/scale30m_corpus_report.json"
MANIFEST_PATH = f"{ART}/scale30m_shards.json"
RESULTS_PATH  = os.environ.get(
    "SCALE_RESULTS_PATH", "chess-trainer/docs/research/scale30m_results.json"
)
VERDICT_PATH  = "chess-trainer/docs/research/SCALE30M_VERDICT.md"

# late imports after env is pinned (checkpoints reads CKPT_PREFIX at import)
from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame
from chess_trainer import stockfish_engine as sf
from chess_trainer import verdict_tables
from chess_trainer.build_public_corpus import _require_tablebases
from chess_trainer.config import Config
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import await_future, make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report


# --------------------------------------------------------------------------- #
# small JSON helpers (atomic write; tolerant read)
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(CAMPAIGN_PATH, doc)
    return doc


# --------------------------------------------------------------------------- #
# Arm-file gate (fresh launch) / campaign resume (reboot mid-run)
# --------------------------------------------------------------------------- #
def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 1a: seed the scale30m_ state pointer from the 10M final state
# --------------------------------------------------------------------------- #
def _seed_resume_pointer() -> str:
    existing = checkpoints.load_pointer(checkpoints.SFT)
    if existing:
        print(f"[1/6] Resume pointer already seeded: {checkpoints.SFT} -> {existing}")
        return existing
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(
            f"Resume source pointer {RESUME_FROM!r} not found in checkpoints.json; "
            "cannot warm-start the 30M continuation. Refusing to initialize fresh "
            "weights -- that would re-spend the 10M investment."
        )
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    checkpoints.save_pointer(checkpoints.SFT, src)
    print(f"[1/6] Seeded {checkpoints.SFT} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 1b: verify the resumed state loads cleanly (step-0 sanity bench)
# --------------------------------------------------------------------------- #
def _resume_check(state_path: str, cfg: Config, rs: RunStatus) -> None:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("resume_check", {}).get("ok"):
        print("[2/6] Resume check already passed; skipping.")
        return
    games = int(os.environ["RESUME_CHECK_GAMES"])
    print(f"[2/6] Resume check: loading state, saving a sampler, benching {games}+{games//2} games ...")
    rs.update(phase="resume_check", force=True)
    sc = make_service_client()
    training_client = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "resume-check state_path"))
    sampler_result = await_future(
        training_client.save_weights_for_sampler(
            f"scale30m-resume-check-{uuid.uuid4().hex[:8]}"
        ),
        "save_weights_for_sampler(resume check)",
    )
    sampling_client = sc.create_sampling_client(model_path=sampler_result.path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cfg, games, skill_level=0
        )
    print_report(greedy, 0, policy_label="resume-check greedy")
    print_report(sampled, 0, policy_label="resume-check sampled")
    g, s = greedy.as_metrics(), sampled.as_metrics()
    # The 10M base survives deep into games (greedy median forfeit ply ~42-51,
    # completion 20-30%). A state that failed to load behaves like an untrained
    # model: near-immediate forfeits. Gate on that signature, not on one noisy
    # completion sample.
    broken = (
        g.get("completion_rate", 0) == 0
        and (g.get("median_forfeit_ply") or 0) < 15
    )
    row = {"greedy": g, "sampled": s, "sampler_path": sampler_result.path,
           "ok": not broken, "games": games}
    _update_campaign(resume_check=row)
    rs.record_bench(0, greedy=g, sampled=s, source="resume_check",
                    sampler_path=sampler_result.path)
    if broken:
        raise SystemExit(
            "Resume check FAILED: the resumed 10M state benches like an untrained "
            f"model (greedy completion 0%, median forfeit ply "
            f"{g.get('median_forfeit_ply')}). Refusing to burn days of training "
            "on a state that did not load. Investigate the pointer "
            f"({state_path}) before re-arming."
        )
    print(f"  resume check OK: greedy completion {g.get('completion_rate', 0)*100:.0f}%, "
          f"median forfeit ply {g.get('median_forfeit_ply')} "
          f"(10M baseline: 20-30%, ply 42-51)")


# --------------------------------------------------------------------------- #
# Phase 2: incremental corpus (disjoint from the 10M run's data)
# --------------------------------------------------------------------------- #
class _HashSet:
    """Set-shim storing 64-bit string hashes instead of the strings.

    ``_stream_examples`` needs ``in`` and ``.add`` over ~24M FENs; storing the
    strings costs several GB, hashes cost ~1GB. A (vanishingly rare) hash
    collision only drops a candidate row -- harmless for a dedupe gate.
    """

    __slots__ = ("_h",)

    def __init__(self) -> None:
        self._h: set[int] = set()

    def __contains__(self, s: str) -> bool:
        return hash(s) in self._h

    def add(self, s: str) -> None:
        self._h.add(hash(s))

    def __len__(self) -> int:
        return len(self._h)


def _piece_count(fen: str) -> int:
    return sum(1 for c in fen.split()[0] if c.isalpha())


def _iter_cache_fens(cache_path: str):
    """Yield (index, fen, raw_line) for every row of a JSONL cache file."""
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                fen = json.loads(line)["fen"]
            except (json.JSONDecodeError, KeyError):
                continue
            yield i, fen, line
            i += 1


def _topup_general_cache(need_total: int) -> tuple[str, str]:
    """Grow the public general cache to ``need_total`` rows; return its paths."""
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from object "
            f"storage (key {key}); the 10M slice this run must be disjoint from "
            "is gone. Refusing to rebuild it blind -- offsets would no longer "
            "identify the trained rows."
        )
    rows = _count_rows(cache_path)
    if rows < GEN_OFFSET:
        raise SystemExit(
            f"General cache has {rows:,} rows < the 10M offset ({GEN_OFFSET:,}); "
            "this is not the cache the 10M run trained from. Refusing."
        )
    if rows >= need_total:
        print(f"  general cache already has {rows:,} rows (need {need_total:,}); no top-up.")
        return cache_path, meta_path

    print(f"  topping up general cache {rows:,} -> {need_total:,} rows "
          f"(streaming the public DB; dedupe via 64-bit hashes) ...")
    seen = _HashSet()
    for _, fen, _line in _iter_cache_fens(cache_path):
        seen.add(fen)
    t0 = time.time()
    added = 0
    with open(cache_path, "a") as cf:
        for ex in general._stream_examples(source, MIN_DEPTH, seen):
            cf.write(ex.to_json() + "\n")
            added += 1
            if rows + added >= need_total:
                break
        else:
            raise SystemExit(
                f"Public DB ran dry at {rows + added:,} rows (< {need_total:,}) at "
                f"depth {MIN_DEPTH}. Refusing to train a mislabeled scale point."
            )
    total = rows + added
    with open(meta_path, "w") as mf:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "rows": total, "exhausted": False}, mf)
    print(f"  top-up done: +{added:,} rows in {(time.time()-t0)/3600:.1f} h")
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": MIN_DEPTH})
    del seen
    return cache_path, meta_path


def _build_corpus() -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='scale30m_run',
        report=report, corpora=[CORPUS_OUT])

    if (
        report
        and report.get("general_rows") is not None
        and report.get("endgame_rows") is not None
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[3/6] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    print("[3/6] Building INCREMENTAL corpus (disjoint from the 10M run) ...")
    t0 = time.time()
    need_total = GEN_OFFSET + GEN_NEW
    cache_path, _meta = _topup_general_cache(need_total)

    # Old endgame lineage: the ENTIRE seed-0 cache (the 10M + endgame-heavy runs
    # consumed prefixes of it). Everything in it is off-limits for the new slice.
    old_cache, old_meta = endgame._cache_paths(0, 0.75)
    dataset_registry.pull(endgame._cache_key(0, 0.75), old_cache, old_meta)
    old_end_fens: set[str] = set()
    if os.path.exists(old_cache):
        for _, fen, _l in _iter_cache_fens(old_cache):
            old_end_fens.add(fen)
    print(f"  old endgame (seed-0) FENs to exclude: {len(old_end_fens):,}")

    # One pass over the general cache: write the NEW tail rows to the corpus
    # (skipping any FEN in the old endgame lineage) and collect every <=5-piece
    # FEN (old + new rows) so the new endgame slice can dedupe against them.
    n_general = 0
    skipped_old_end = 0
    small_fens: set[str] = set()
    piece_hist: dict[int, int] = {}
    os.makedirs(os.path.dirname(CORPUS_OUT), exist_ok=True)
    with open(CORPUS_OUT, "w") as out:
        for i, fen, line in _iter_cache_fens(cache_path):
            if i >= need_total:
                break
            pc = _piece_count(fen)
            if pc <= 5:
                small_fens.add(fen)
            if i < GEN_OFFSET:
                continue
            if fen in old_end_fens:
                skipped_old_end += 1
                continue
            out.write(line + "\n")
            n_general += 1
            piece_hist[pc] = piece_hist.get(pc, 0) + 1

        # Fresh endgame slice under NEW seeds, deduped against every position
        # any prior run could have trained on. Generated in CHUNKS, each its
        # own cache lineage (seed 1000, 1001, ...): a tablebase-probing run of
        # this size takes ~20h and the cache is only durable once complete, so
        # one giant request would lose ALL progress on any workflow restart;
        # ~250k-row chunks cap the loss at under an hour.
        chunk_rows = int(os.environ.get("ENDGAME_CHUNK_ROWS", "250000"))
        print(f"\n  == Endgame slice (Syzygy, seed base {END_SEED}, "
              f"{chunk_rows:,}-row chunks) ==")
        syzygy_path = os.environ.get("SYZYGY_PATH", endgame.DEFAULT_SYZYGY_PATH)
        endgame.ensure_tablebases(syzygy_path)
        _require_tablebases(syzygy_path)
        seen = old_end_fens | small_fens
        dedupe_set_size = len(seen)
        n_endgame = 0
        chunk_seeds: list[int] = []
        # Seeds owned by parallel worker tasks (they generate + push to object
        # storage). For those, prefer waiting for the pushed chunk over hours
        # of duplicate local tablebase probing -- bounded, so a dead worker
        # can't stall the run forever.
        worker_seeds: set[int] = set()
        _wf = os.path.join(ART, "endgame_worker_seeds.json")
        if os.path.exists(_wf):
            try:
                with open(_wf) as f:
                    worker_seeds = set(json.load(f).get("seeds", []))
            except (OSError, json.JSONDecodeError):
                pass
        wait_cap_s = float(os.environ.get("ENDGAME_WORKER_WAIT_MIN", "15")) * 60

        while n_endgame < END_NEW:
            want = min(chunk_rows, END_NEW - n_endgame)
            seed_i = END_SEED * 1000 + len(chunk_seeds)
            chunk_seeds.append(seed_i)
            cache_path, meta_path = endgame._cache_paths(seed_i, 0.75)
            def _pulled_chunk_valid() -> bool:
                """A worker may still be uploading when we pull -- reject
                truncated downloads (meta/line-count mismatch or a cut-off
                final line) instead of crashing on corrupt JSON later."""
                try:
                    with open(meta_path) as f:
                        meta_rows = int(json.load(f).get("rows", -1))
                    n = 0
                    with open(cache_path) as f:
                        for line in f:
                            json.loads(line)
                            n += 1
                    return n == meta_rows and n > 0
                except (OSError, ValueError, json.JSONDecodeError):
                    return False

            if seed_i in worker_seeds and not os.path.exists(cache_path):
                key = endgame._cache_key(seed_i, 0.75)
                waited = 0.0
                while True:
                    if dataset_registry.pull(key, cache_path, meta_path):
                        if _pulled_chunk_valid():
                            break
                        print(f"  seed={seed_i}: pulled chunk is incomplete "
                              f"(mid-upload?); discarding and re-waiting.", flush=True)
                        os.remove(cache_path)
                        if os.path.exists(meta_path):
                            os.remove(meta_path)
                    if waited >= wait_cap_s:
                        print(f"  seed={seed_i}: worker chunk never landed after "
                              f"{waited/60:.0f} min; generating locally.", flush=True)
                        break
                    if waited == 0:
                        print(f"  seed={seed_i}: waiting for worker chunk ...", flush=True)
                    time.sleep(120)
                    waited += 120
            got = 0
            for ex in endgame.generate_examples(
                num_positions=want, syzygy_path=syzygy_path,
                seed=seed_i, seen_fens=seen,
            ):
                out.write(ex.to_json() + "\n")
                seen.add(ex.fen)
                n_endgame += 1
                got += 1
                pc = _piece_count(ex.fen)
                piece_hist[pc] = piece_hist.get(pc, 0) + 1
            print(f"  endgame chunk seed={seed_i}: +{got:,} rows "
                  f"({n_endgame:,}/{END_NEW:,})")
            if got == 0:
                break  # generator ran dry; the shortfall gates below fire

    if n_endgame == 0:
        os.remove(CORPUS_OUT)
        raise SystemExit(
            "Requested endgame rows but generated 0 -- the Syzygy slice failed. "
            "Refusing to ship a general-only corpus for an endgame-weighted run."
        )
    if n_endgame < int(END_NEW * 0.99):
        raise SystemExit(
            f"Endgame slice came up short: {n_endgame:,} < {END_NEW:,} (generator "
            "exhausted?). Refusing to train a mislabeled composition."
        )

    total = n_general + n_endgame
    cum_total = GEN_OFFSET + 200_000 + total  # 10M run corpus + this slice
    cum_end = 200_000 + n_endgame
    report = {
        "out_path": CORPUS_OUT,
        "general_offset": GEN_OFFSET,
        "general_rows": n_general,
        "endgame_rows": n_endgame,
        "endgame_seed": END_SEED,
        "endgame_chunk_seeds": chunk_seeds,
        "total_rows": total,
        "endgame_fraction": round(n_endgame / total, 4),
        "cumulative_rows": cum_total,
        "cumulative_endgame_rows": cum_end,
        "cumulative_endgame_fraction": round(cum_end / cum_total, 4),
        "disjointness": {
            "general": "cache tail rows [offset, offset+new) of a dedup-by-FEN "
                       "append-only cache -- disjoint from rows [0, offset) by construction",
            "general_skipped_old_endgame_collisions": skipped_old_end,
            "endgame": f"fresh seed {END_SEED}, deduped against the full seed-0 "
                       "cache and every <=5-piece general-cache FEN",
            "endgame_dedupe_set_size": dedupe_set_size,
        },
        "piece_count_hist_le7": {k: v for k, v in sorted(piece_hist.items()) if k <= 7},
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    _write_json(REPORT_PATH, report)
    print(f"  corpus ready in {report['build_minutes']:.1f} min: "
          f"{total:,} rows ({report['endgame_fraction']*100:.1f}% endgame in the "
          f"new slice; cumulative {report['cumulative_endgame_fraction']*100:.1f}%)")
    return report


# --------------------------------------------------------------------------- #
# Phase 3: shuffle + shard (identical recipe to scale10m_run)
# --------------------------------------------------------------------------- #
def _shard_corpus(total_rows: int) -> dict:
    manifest = _read_json(MANIFEST_PATH)
    if manifest and manifest.get("total_rows") == total_rows and all(
        os.path.exists(s["path"]) and _count_rows(s["path"]) == s["rows"]
        for s in manifest["shards"]
    ):
        print(f"[4/6] Shards already built ({len(manifest['shards'])}); skipping.")
        return manifest

    n_shards = max(1, math.ceil(total_rows / SHARD_ROWS))
    print(f"[4/6] Shuffling + sharding {total_rows:,} rows into {n_shards} shards ...")
    rng = random.Random(0)
    paths = [CORPUS_OUT + f".shard{i}" for i in range(n_shards)]
    files = [open(p + ".tmp", "w") for p in paths]
    try:
        with open(CORPUS_OUT) as f:
            for line in f:
                if line.strip():
                    files[rng.randrange(n_shards)].write(line)
    finally:
        for fh in files:
            fh.close()
    shards = []
    for i, p in enumerate(paths):
        with open(p + ".tmp") as f:
            lines = [l for l in f if l.strip()]
        rng2 = random.Random(1000 + i)
        rng2.shuffle(lines)
        with open(p, "w") as f:
            f.writelines(lines)
        os.remove(p + ".tmp")
        rows = len(lines)
        del lines
        shards.append({
            "index": i,
            "path": p,
            "rows": rows,
            "steps": (rows + BATCH - 1) // BATCH,
            "status_path": f"{ART}/scale30m_shard{i}_status.json",
        })
        print(f"  shard {i}: {rows:,} rows -> {p}")
    manifest = {
        "total_rows": total_rows,
        "shard_rows_max": SHARD_ROWS,
        "batch": BATCH,
        "total_steps": sum(s["steps"] for s in shards),
        "shards": shards,
    }
    _write_json(MANIFEST_PATH, manifest)
    return manifest


# --------------------------------------------------------------------------- #
# Phase 4: chained shard training (EVERY shard resumes full state)
# --------------------------------------------------------------------------- #
def _train_shards(manifest: dict, rs: RunStatus) -> dict:
    total_steps = manifest["total_steps"]
    offset = 0
    last_status: dict | None = None
    for shard in manifest["shards"]:
        i = shard["index"]
        status = _read_json(shard["status_path"])
        if status and status.get("done") and status.get("checkpoint_id"):
            print(f"[5/6] shard {i} already trained "
                  f"(ckpt {status['checkpoint_id']}); skipping.")
            offset += shard["steps"]
            last_status = status
            continue

        print(f"[5/6] Training shard {i} "
              f"({shard['rows']:,} rows, {shard['steps']:,} steps, "
              f"campaign offset {offset:,}/{total_steps:,}) ...")
        env = dict(os.environ)
        env.update({
            "SFT_DATASET_PATH": shard["path"],
            "SFT_STATUS_PATH":  shard["status_path"],
            "RUN_ID":           RUN_ID,
            "RUN_TOTAL_STEPS":  str(total_steps),
            "RUN_STEP_OFFSET":  str(offset),
            "RUN_FINISH":       "0",
            # Unlike scale10m_run, shard 0 ALSO resumes: the scale30m_sft
            # pointer was seeded from the 10M final state, so the whole run is
            # a continuation, never a fresh initialization.
            "SFT_RESUME":       "1",
        })
        env.pop("DATASET_PATH", None)
        rs.update(phase=f"train_shard_{i}", force=True)
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
        )
        if proc.returncode != 0:
            raise SystemExit(f"shard {i} trainer exited with {proc.returncode}")
        status = _read_json(shard["status_path"])
        if not (status and status.get("done") and status.get("checkpoint_id")
                and status.get("sampler_path")):
            raise SystemExit(
                f"shard {i} trainer returned 0 but its status file "
                f"({shard['status_path']}) is not marked done with a checkpoint; "
                "refusing to guess."
            )
        offset += shard["steps"]
        last_status = status
    assert last_status is not None
    return last_status


# --------------------------------------------------------------------------- #
# Phase 5: verdict (scale curve + 100M go/no-go)
# --------------------------------------------------------------------------- #
# Prior scale points (full-epoch registry benches; greedy/sampled completion).
_CURVE = [
    ("1M",  "scale_sft-07822463",   0.25, 0.50),
    ("2M",  "scale2m_sft-addce69c", 0.10, 0.70),
    ("10M", "scale10m_sft-057113c7 (best mid-epoch)", 0.30, 0.75),
]
_EG15 = ("eg15 (2M @15% endgame, 74% epoch)", 0.15, 0.50)


def _write_verdict(report: dict, g: dict, s: dict, ckpt_id: str) -> str:
    g30 = g.get("completion_rate", 0.0)
    s30 = s.get("completion_rate", 0.0)
    m30 = g.get("match_score", 0.0)
    # Slope the 10->30M step should roughly deliver if the 2->10M trend held:
    # sampled gained ~+5-10pt per ~3x data (70 -> 75/80); greedy 10 -> 30.
    slope_held = s30 >= 0.85 or g30 >= 0.40
    flat = s30 <= 0.78 and g30 <= 0.32
    if slope_held:
        rec, why = "GO", ("the 10->30M step still moved completion at least as much "
                          "as the decelerating trend predicts")
    elif flat:
        rec, why = "NO-GO", ("the curve flattened: 3x more data (plus a 10x heavier "
                             "endgame mix) failed to beat the 10M point meaningfully; "
                             "100M (~3.3x more) cannot be expected to break the wall")
    else:
        rec, why = "BORDERLINE", ("gains are real but below trend; a 100M commit "
                                  "should wait for a wide-bench confirm of this point")
    lines = [
        "# Scale-curve verdict: the 30M endgame-weighted point (100M gate)",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}`",
        f"- Incremental slice: {report['general_rows']:,} general + "
        f"{report['endgame_rows']:,} endgame ({report['endgame_fraction']*100:.1f}% "
        f"endgame), cumulative corpus {report['cumulative_rows']:,} rows at "
        f"{report['cumulative_endgame_fraction']*100:.1f}% endgame.",
        "",
        "## The curve (20-game full benches, greedy / sampled completion)",
        "",
        "| point | greedy | sampled |",
        "|---|---|---|",
    ]
    for name, _id, cg, cs in _CURVE:
        lines.append(f"| {name} | {cg*100:.0f}% | {cs*100:.0f}% |")
    lines += [
        f"| **30M (this run)** | **{g30*100:.0f}%** | **{s30*100:.0f}%** |",
        f"| {_EG15[0]} | {_EG15[1]*100:.0f}% | {_EG15[2]*100:.0f}% |",
        "",
        f"Match score (greedy): {m30:.3f} (10M best: 0.025).",
        "",
        "## Endgame-composition finding",
        "",
        f"The new slice was {report['endgame_fraction']*100:.0f}% endgame (vs 2% "
        "in every prior scale point). Compare the greedy delta here against the "
        "raw-scale expectation (~+5-10pt per ~3x data): any excess is the "
        "composition lever, any shortfall says composition cannot substitute "
        "for scale.",
        "",
        f"## 100M recommendation: **{rec}**",
        "",
        f"{why}.",
        "",
        "(Auto-generated at campaign completion; small-sample caveat: 20+20 "
        "games per policy. Confirm with a wide bench before acting on a "
        "borderline call.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return rec


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"SCALE-30M CONTINUATION  new slice={GEN_NEW:,}+{END_NEW:,} "
          f"(resume from {RESUME_FROM})  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="corpus", force=True)
        corpus = _build_corpus()
        manifest = _shard_corpus(corpus["total_rows"])
        rs.update(total_steps=manifest["total_steps"], phase="train", force=True)

        final = _train_shards(manifest, rs)
        ckpt_id = final["checkpoint_id"]
        sampler_path = final["sampler_path"]
        train_secs = sum(
            float((_read_json(s["status_path"]) or {}).get("train_seconds_total") or 0.0)
            for s in manifest["shards"]
        )
        print(f"  campaign training complete: {train_secs/3600:.1f} h cumulative; "
              f"final ckpt {ckpt_id}")

        # ── Final 20+20 benchmark (greedy + shipped vote policy) ──
        print(f"\n[6/6] Final benchmark ({BENCH_GAMES}+{BENCH_GAMES} games) ...")
        rs.update(phase="benchmark", force=True)
        sc = make_service_client()
        sampling_client = sc.create_sampling_client(model_path=sampler_path)
        tokenizer = sampling_client.get_tokenizer()
        with sf.open_engine() as engine:
            greedy, sampled = run_both_policies(
                sampling_client, tokenizer, engine, cfg, BENCH_GAMES, skill_level=0
            )
        print_report(greedy, 0, policy_label="greedy")
        n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
        print_report(sampled, 0,
                     policy_label=f"shipped: best-of-{n} legal vote @ T={t}")
        g, s = greedy.as_metrics(), sampled.as_metrics()
        rs.record_bench(manifest["total_steps"], greedy=g, sampled=s,
                        source="final", sampler_path=sampler_path)

        # ── Milestone annotation + prune per-shard auto-entries ──
        label = (
            f"SFT 30M cumulative (10M base + {corpus['general_rows']//1_000_000}."
            f"{(corpus['general_rows']//100_000)%10}M Lichess-eval + "
            f"{corpus['endgame_rows']//1_000_000}."
            f"{(corpus['endgame_rows']//100_000)%10}M Syzygy, rank-{cfg.lora_rank}) "
            f"greedy={g.get('completion_rate',0)*100:.0f}% "
            f"sampled={s.get('completion_rate',0)*100:.0f}%"
        )
        metrics = {
            "corpus_incremental": {k: corpus[k] for k in
                                   ("general_rows", "endgame_rows", "total_rows",
                                    "endgame_fraction", "general_offset",
                                    "endgame_seed")},
            "corpus_cumulative": {
                "total_rows": corpus["cumulative_rows"],
                "endgame_rows": corpus["cumulative_endgame_rows"],
                "endgame_fraction": corpus["cumulative_endgame_fraction"],
            },
            "warm_start": RESUME_FROM,
            "provider": "tinker",
            "lora_rank": cfg.lora_rank,
            "epochs": 1,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "shards": len(manifest["shards"]),
            "train_time_hours": round(train_secs / 3600, 2),
            "vs_stockfish_skill": 0,
            "games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "baseline_scale10m_best": {
                "checkpoint": "scale10m_sft-057113c7",
                "greedy_completion": 0.30, "sampled_completion": 0.75,
                "match_score": 0.025,
            },
            "baseline_scale10m_final": {
                "checkpoint": "scale10m_sft-2e7157aa",
                "greedy_completion": 0.20, "sampled_completion": 0.80,
            },
            "baseline_endgame_heavy": {
                "checkpoint": "eg15_sft-993f6d9e",
                "corpus": "2M @ 15% endgame, 74% of an epoch",
                "greedy_completion": 0.15, "sampled_completion": 0.50,
            },
        }
        checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics=metrics)
        pruned = []
        for shard in manifest["shards"]:
            st = _read_json(shard["status_path"]) or {}
            cid = st.get("checkpoint_id")
            if cid and cid != ckpt_id and checkpoints.get_checkpoint(cid):
                checkpoints.remove_checkpoint(cid)
                pruned.append(cid)
        print(f"  milestone: {ckpt_id}\n  label:     {label}\n  pruned:    {pruned}")

        rec = _write_verdict(corpus, g, s, ckpt_id)
        results = {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler_path,
            "corpus_report": corpus,
            "shards": manifest["shards"],
            "train_time_h": round(train_secs / 3600, 2),
            "bench_games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "pruned_shard_checkpoints": pruned,
            "verdict_100m": rec,
            "verdict_path": VERDICT_PATH,
        }
        _write_json(RESULTS_PATH, results)
        _update_campaign(state="done", checkpoint_id=ckpt_id, verdict_100m=rec)
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nSCALE30M_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
