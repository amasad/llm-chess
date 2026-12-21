"""Fresh-recipe continuation probe: does continued training still pay? (#556)

One 2,000,000-row continuation of the production default where EVERY slice is
fresh, run to a pre-registered verdict. The data-scale lane was closed by the
5x run (arms rated 1448/1460 vs the champion's 1523) whose ~8% CoT slice was
~98% re-seen; the agreement-CoT campaign then proved repeating a spent CoT
slice is actively harmful AND made fresh CoT renewable. The closure caveat
names "a fresh-CoT scale step" as the one untested escape hatch. This module
runs exactly that step:

  terse: 1,840,000 rows drawn strictly beyond the lineage's consumed
         general-cache offset (scanner + declared-consumption + ledger max,
         live-guarded, declared);
  CoT:   160,000 unique agreement-filtered traces from the SHIPPED checkpoint
         (the sealed 12,800-row #541 slice seeds it -- fresh to this lineage;
         only the discarded A/B arm ever trained on it -- and the remainder is
         generated here at seed base 52000);
  train: 4 chained 500k shards resumed from the champion's STATE pointer
         (prefix ``freshcont_``), so shard finals are live mid-trajectory
         candidates with sampler paths;
  rate:  50-game argmax screens on every shard final; the final AND the best
         mid-trajectory checkpoint get sampled wide benches + the CoT
         interface bench; three Elo ladders (final, best-mid, parent control
         re-rated under the identical instrument in this campaign).

The decision rule is PRE-REGISTERED in docs/research/FRESHCONT_PREREG.md and
this launcher REFUSES to start without it (sha256-stamped into the campaign
doc). Bands, in brief: PASS iff max(final, best-mid) - parent_control >= +50
Elo AND verdict_fallback.corroborate upholds the win on the wide-bench-argmax
axis; anything else is FAIL and the scale lane's closure caveat is resolved
CLOSED (refresh-style continuation training recorded dead). The CoT-interface
guard is reported and gates PROMOTION, never the Elo verdict.

Launch (deliberately two-step; the arm file is consumed at start):

    touch chess-trainer/artifacts/.arm-freshcont
    # restart the Freshcont Continuation workflow

Environment knobs (defaults are the pre-registered values):

  FRESHCONT_TOTAL_ROWS     2000000   corpus rows (terse + CoT)
  FRESHCONT_COT_ROWS       160000    unique agreement-CoT budget (~8%)
  FRESHCONT_SHARDS         4         chained training shards
  FRESHCONT_SEED_SLICE_KEY agreecot_commscale5_cp15_s41000 (sealed #541 slice)
  FRESHCONT_WINDOW_CHUNKS  200       degradation-guard window
  FRESHCONT_WINDOW_MIN_YIELD 40      min net-unique rows/chunk over the window
  FRESHCONT_RESUME_CHECK_GAMES 10    step-0 resume sanity bench games
  FRESHCONT_ELO_BAND       50        pre-registered PASS band (Elo)
  FRESHCONT_STALE_ARMS     scale5x arms for Comparison B (fill-at-scale)
  AGREE_SEED_BASE          52000     generation seed base (chunk namespace)
  AGREE_PROCS              6         generation workers (spawn, own engines)

Every phase is durable: the campaign doc + per-shard trainer status docs +
sealed chunk files + the rung-resume ladder caches make any reboot resume
without replaying finished work. A trainer wedge (exit 75) is retried in
place; any other nonzero exit fails loud.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import replace

NAME = "freshcont"

# --------------------------------------------------------------------------- #
# Env defaults -- BEFORE any chess_trainer import. checkpoints reads
# CKPT_PREFIX at import time; agree_cot_run derives every path and constant
# from AGREE_* / RUN_ID / RESUME_FROM_POINTER at import time.
# --------------------------------------------------------------------------- #
_DEFAULTS = {
    "CKPT_PREFIX":               f"{NAME}_",
    "RUN_ID":                    NAME,
    "RESUME_FROM_POINTER":       "commscale5_sft",
    # -- generation (the #541 machinery, reused via agree_cot_run) --
    "AGREE_NAMESPACE":           f"{NAME}_gen",
    "AGREE_SEED_BASE":           "52000",
    "AGREE_COT_ROWS":            "160000",
    # Raised 1600 -> 2100 on 2026-08-12 after the pre-registered exhaustion
    # guard tripped at 1604 chunks / 136,983 unique rows. Investigation (per
    # the guard's contract): per-chunk unique yield declined GRADUALLY from
    # 81.4 to 71.9 across successive ~200-chunk windows -- ordinary FEN-dedupe
    # accumulation, no tail collapse; the trailing window sits ~72/chunk,
    # far above the 40/chunk degradation floor. The 1600 cap was calibrated
    # to the #541 pilot's ~125-146 rows/chunk, which does not hold at 13x
    # pilot scale. ~1,924 chunks projected at trailing yield; 2100 leaves
    # headroom while the trailing-window guard still protects the tail.
    # Target, gates, and decision bands are unchanged; the campaign doc
    # records this raise under "max_chunks_raise".
    "AGREE_MAX_CHUNKS":          "2100",
    "AGREE_PROCS":               "6",
    "AGREE_RECORDED_POOL_MAX":   "12000",
    # -- corpus --
    "FRESHCONT_TOTAL_ROWS":      "2000000",
    "FRESHCONT_COT_ROWS":        "160000",
    "FRESHCONT_SHARDS":          "4",
    "FRESHCONT_SEED_SLICE_KEY":  "agreecot_commscale5_cp15_s41000",
    "FRESHCONT_SEED_SLICE_ROWS": "12800",
    "FRESHCONT_WINDOW_CHUNKS":   "200",
    "FRESHCONT_WINDOW_MIN_YIELD": "40",
    # -- training (the lineage's production hyperparameters) --
    "LORA_RANK":                 "128",
    "SFT_BATCH_SIZE":            "128",
    "SFT_EPOCHS":                "1",
    "SFT_BENCH_EVERY":           "500",
    "SFT_CHECKPOINT_EVERY":      "250",
    "FRESHCONT_RESUME_CHECK_GAMES": "10",
    # -- instrument --
    "WIDE_BENCH_GAMES":          "50",
    "FRESHCONT_ELO_GAMES":       "50",
    "FRESHCONT_ELO_BAND":        "50",
    "FRESHCONT_STALE_ARMS":      "scale5x_sft-d523725c,sft-7ccf5882",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

from chess_trainer import agree_cot_run as gen          # noqa: E402
from chess_trainer import ab_stats                      # noqa: E402
from chess_trainer import bench_lanes                   # noqa: E402
from chess_trainer import checkpoints                   # noqa: E402
from chess_trainer import consumption_ledger            # noqa: E402
from chess_trainer import cot_blend                     # noqa: E402
from concurrent.futures import as_completed             # noqa: E402

from chess_trainer import cot_guard                     # noqa: E402
from chess_trainer import dataset_registry              # noqa: E402
from chess_trainer import elo_lanes                     # noqa: E402
from chess_trainer import engine_policy                 # noqa: E402
from chess_trainer import verdict_fallback              # noqa: E402
from chess_trainer import verdict_tables                # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import stockfish_engine as sf        # noqa: E402
from chess_trainer.completion_benchmark import (        # noqa: E402
    print_report, run_both_policies)
from chess_trainer.config import Config                 # noqa: E402
from chess_trainer.cot_placement import is_cot_row      # noqa: E402
from chess_trainer.elo_ladder import (                  # noqa: E402
    DEFAULT_LEVELS, _shipped_policy_label)
from chess_trainer.pointer_file import write_json_atomic  # noqa: E402
from chess_trainer.run_status import RunStatus          # noqa: E402
from chess_trainer.sft_train import WEDGE_EXIT          # noqa: E402
from chess_trainer.tinker_io import await_future, make_service_client  # noqa: E402

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-{NAME}"
CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
REPORT_PATH   = f"{ART}/{NAME}_corpus_report.json"
CORPUS_PATH   = f"{ART}/{NAME}_dataset.jsonl"
SEED_LOCAL    = f"{ART}/cache/{NAME}_seed_slice.jsonl"
PREREG_PATH   = "chess-trainer/docs/research/FRESHCONT_PREREG.md"
RESULTS_PATH  = "chess-trainer/docs/research/freshcont_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/FRESHCONT_VERDICT.md"
CONTROL_PATH  = "chess-trainer/docs/research/freshcont_parent_control.json"

RUN_ID      = os.environ["RUN_ID"]
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
PREFIX      = os.environ["CKPT_PREFIX"]
TOTAL       = int(os.environ["FRESHCONT_TOTAL_ROWS"])
COT_ROWS    = int(os.environ["FRESHCONT_COT_ROWS"])
N_SHARDS    = int(os.environ["FRESHCONT_SHARDS"])
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
WB_GAMES    = int(os.environ["WIDE_BENCH_GAMES"])
ELO_GAMES   = int(os.environ["FRESHCONT_ELO_GAMES"])
ELO_BAND    = float(os.environ["FRESHCONT_ELO_BAND"])
SEED_KEY    = os.environ["FRESHCONT_SEED_SLICE_KEY"]
SEED_ROWS   = int(os.environ["FRESHCONT_SEED_SLICE_ROWS"])
STALE_ARMS  = [s.strip() for s in os.environ["FRESHCONT_STALE_ARMS"].split(",")
               if s.strip()]

SHARD_ROWS = TOTAL // N_SHARDS
if SHARD_ROWS * N_SHARDS != TOTAL:
    raise SystemExit(f"{TOTAL:,} rows do not split into {N_SHARDS} equal shards.")
STEPS_PER_SHARD = (SHARD_ROWS + BATCH - 1) // BATCH
TOTAL_STEPS     = STEPS_PER_SHARD * N_SHARDS

# The scaled slice's registry key. Distinct from the sealed seed slice
# (seed base 52000 vs 41000) and named for what it is: the 2M campaign's
# 160k agreement slice.
AGREE2M_KEY = f"agreecot2m_{gen._SRC_TAG}_cp{gen.MAX_CP_LOSS}_s{gen.SEED_BASE}"
SLICE_PATH  = gen.AGREE_SLICE          # artifacts/freshcont_gen_agree_slice.jsonl
SHARD_PATHS = [f"{ART}/{NAME}_shard{i + 1}.jsonl" for i in range(N_SHARDS)]

# Per-shard structured share must stay near the ~8% recipe or the blend's
# interleave (or the split) is broken. Bounds are generous: binomial noise on
# 500k draws at p=0.08 is ~0.0004, so [0.065, 0.095] only catches structure.
SHARD_SHARE_LO, SHARD_SHARE_HI = 0.065, 0.095

_FADVISE_BYTES = 256 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, obj)


def _stream_lines(path: str):
    """Stream a huge file without letting the page cache OOM the box."""
    with open(path, "rb") as f:
        fd = f.fileno()
        last = 0
        for line in f:
            yield line
            pos = f.tell()
            if pos - last >= _FADVISE_BYTES:
                try:
                    os.posix_fadvise(fd, last, pos - last,
                                     os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                last = pos


def _count_rows(path: str) -> int:
    n = 0
    for line in _stream_lines(path):
        if line.strip():
            n += 1
    return n


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(CAMPAIGN_PATH, doc)
    return doc


def _metrics(ckpt_id: str) -> dict:
    return (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}


def _need_metric(ckpt_id: str, key: str) -> dict:
    m = _metrics(ckpt_id).get(key)
    if not m:
        raise SystemExit(f"bench lane left no metrics.{key} on {ckpt_id}")
    return m


def _g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _fmt(v, spec="{:.2f}") -> str:
    return spec.format(v) if isinstance(v, (int, float)) else "n/a"


# --------------------------------------------------------------------------- #
# Phase 0: launch gate (arm file + lease + pre-registration doc)
# --------------------------------------------------------------------------- #
def _claim_lane() -> bool:
    from chess_trainer import run_status

    try:
        run_status.acquire_lease(RUN_ID)
    except run_status.LeaseHeldError as e:
        print(f"REFUSING TO START: {e}")
        return False
    return True


def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        if not _claim_lane():
            return False
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if campaign and campaign.get("state") == "done":
        print(f"Campaign already DONE ({CAMPAIGN_PATH}); nothing to do.\n"
              f"Decision: {campaign.get('decision')!r}. To re-run, move the "
              "campaign doc aside first (deliberately).")
        return False
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    if not _claim_lane():
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


def _prereg_gate() -> str:
    """The launch-blocking pre-registration check (standing 2026-08-07 rule).

    The decision bands live in a document written BEFORE training; this
    launcher refuses to run without it and stamps its sha256 into the campaign
    doc. A post-launch edit is recorded loudly (both hashes), never hidden.
    """
    if not os.path.exists(PREREG_PATH):
        raise SystemExit(
            f"LAUNCH-BLOCKED: pre-registration document missing ({PREREG_PATH}). "
            "Decision bands must be pinned before training starts.")
    with open(PREREG_PATH, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    doc = _read_json(CAMPAIGN_PATH) or {}
    prior = doc.get("prereg_sha256")
    if prior and prior != sha:
        print(f"WARNING: {PREREG_PATH} changed since launch "
              f"(launch sha {prior[:12]}.., current {sha[:12]}..). Recording both; "
              "the LAUNCH bands are the binding ones.")
        _update_campaign(prereg_sha256_current=sha)
    else:
        _update_campaign(prereg_sha256=sha, prereg_path=PREREG_PATH)
    print(f"[0/8] pre-registration verified: {PREREG_PATH} (sha256 {sha[:12]}..)")
    return sha


# --------------------------------------------------------------------------- #
# Phase 1: resume sanity -- prove the parent STATE loads before spending days
# --------------------------------------------------------------------------- #
def _resume_check(state_path: str, cfg: Config, rs: RunStatus) -> None:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("resume_check", {}).get("ok"):
        print("[1/8] resume check already passed; skipping.")
        return
    games = int(os.environ["FRESHCONT_RESUME_CHECK_GAMES"])
    print(f"[1/8] resume check: loading the champion state, saving a sampler, "
          f"benching {games}+{games // 2} games ...")
    rs.update(phase="resume_check", force=True)
    sc = make_service_client()
    training_client = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "resume-check state_path"))
    sampler_result = await_future(
        training_client.save_weights_for_sampler(
            f"{NAME}-resume-check-{uuid.uuid4().hex[:8]}"),
        "save_weights_for_sampler(resume check)",
    )
    sampling_client = sc.create_sampling_client(model_path=sampler_result.path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cfg, games, skill_level=0)
    print_report(greedy, 0, policy_label="resume-check greedy")
    print_report(sampled, 0, policy_label="resume-check sampled")
    g, s = greedy.as_metrics(), sampled.as_metrics()
    # The champion survives deep into games (unassisted greedy completion ~70%,
    # median forfeit ply ~100). A state that failed to load behaves like an
    # untrained model: near-immediate forfeits. Gate on that signature, not on
    # one noisy completion sample.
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
            "Resume check FAILED: the resumed champion state benches like an "
            f"untrained model (greedy completion 0%, median forfeit ply "
            f"{g.get('median_forfeit_ply')}). Refusing to burn days of training "
            f"on a state that did not load. Investigate the pointer "
            f"({state_path}) before re-arming.")
    print(f"  resume check OK: greedy completion "
          f"{g.get('completion_rate', 0) * 100:.0f}%, median forfeit ply "
          f"{g.get('median_forfeit_ply')} (champion baseline: ~70%, ply ~100)")


# --------------------------------------------------------------------------- #
# Phase 2: the 160k agreement slice (seeded by the sealed #541 slice)
# --------------------------------------------------------------------------- #
def _seed_pseudo_chunk() -> int:
    """Seat the sealed 12,800-row slice as the first 'chunk' of this merge.

    ``aaa_seed_slice.jsonl`` sorts before every ``agree_chunk_seed*.jsonl`` so
    the global FEN dedupe keeps seed rows and drops any regenerated duplicate.
    It has no ``.stats.json``, so chunk counting and seed arithmetic
    (``next_seed = SEED_BASE + chunks``) never see it.
    """
    os.makedirs(gen.CHUNK_DIR, exist_ok=True)
    dst = os.path.join(gen.CHUNK_DIR, "aaa_seed_slice.jsonl")
    if os.path.exists(dst):
        return _count_rows(dst)
    meta_local = SEED_LOCAL.replace(".jsonl", ".meta.json")
    os.makedirs(os.path.dirname(SEED_LOCAL), exist_ok=True)
    dataset_registry.pull(SEED_KEY, SEED_LOCAL, meta_local)
    if not os.path.exists(SEED_LOCAL):
        raise SystemExit(
            f"Sealed seed slice {SEED_KEY} is not pullable from the dataset "
            "registry; refusing to regenerate 12,800 rows that already exist.")
    n = _count_rows(SEED_LOCAL)
    if n != SEED_ROWS:
        raise SystemExit(
            f"Seed slice {SEED_KEY} has {n:,} rows, expected {SEED_ROWS:,}; "
            "refusing to build on a torn pull.")
    tmp = dst + ".tmp"
    shutil.copyfile(SEED_LOCAL, tmp)
    os.replace(tmp, dst)
    print(f"[2/8] seeded the merge with the sealed slice: {n:,} rows "
          f"({SEED_KEY}) -> {os.path.basename(dst)}")
    return n


def _window_guard(history: list[dict]) -> None:
    """Pre-registered degradation guard on marginal unique yield.

    MAX_CHUNKS is the hard wall; this trips earlier and cheaper: if the
    trailing ~200 chunks netted fewer than ~40 unique rows each, the generator
    is grinding dedupe tailings and the campaign should stop for investigation
    rather than burn days converging asymptotically.
    """
    window = int(os.environ["FRESHCONT_WINDOW_CHUNKS"])
    min_yield = float(os.environ["FRESHCONT_WINDOW_MIN_YIELD"])
    if not history:
        return
    now = history[-1]
    base = None
    for h in reversed(history[:-1]):
        if now["chunks"] - h["chunks"] >= window:
            base = h
            break
    if base is None:
        return
    dc = now["chunks"] - base["chunks"]
    dy = now["unique_rows"] - base["unique_rows"]
    if dy / max(1, dc) < min_yield:
        raise SystemExit(
            f"Pre-registered degradation guard tripped: the trailing {dc} "
            f"chunks netted {dy:,} unique rows ({dy / max(1, dc):.1f}/chunk < "
            f"{min_yield}/chunk). The generator is grinding dedupe tailings at "
            f"{now['unique_rows']:,}/{COT_ROWS:,} rows. Investigate (pool "
            "coverage, dedupe saturation) before re-arming.")


def _slice_params() -> dict:
    p = gen._slice_params()
    p["seed_slice"] = {
        "key": SEED_KEY, "rows": SEED_ROWS,
        "freshness": ("sealed #541 slice; fresh to this lineage -- only the "
                      "discarded A/B arm (never merged, never promoted) "
                      "trained on it"),
    }
    p["campaign"] = NAME
    return p


def _finalize_slice(stamp: dict) -> tuple[int, dict, dict]:
    """Meta + mirror for the merged slice (resume-safe choke point).

    A restart between sealing and pushing must not leave the slice local-only
    (a served-from-cache run never pushes -- the endgame-cache lesson).
    """
    n = _count_rows(SLICE_PATH)
    if n != COT_ROWS:
        raise SystemExit(
            f"slice finalize called with {n:,} rows != budget {COT_ROWS:,}.")
    agg = gen._aggregate_chunk_stats()
    meta_path = SLICE_PATH.replace(".jsonl", ".meta.json")
    meta = _read_json(meta_path)
    if not meta:
        meta = {"rows": n, "seed_base": gen.SEED_BASE,
                "ply_coverage": gen._ply_coverage(gen._slice_plies(SLICE_PATH)),
                "generation_stats": dict(agg),
                "policy_stamp": stamp,
                "seed_slice": {"key": SEED_KEY, "rows": SEED_ROWS}}
        _write_json(meta_path, meta)
    dataset_registry.ensure_pushed(AGREE2M_KEY, SLICE_PATH, meta_path,
                                   params=_slice_params())
    return n, meta.get("ply_coverage") or {}, agg


def _build_slice(stamp: dict, rs: RunStatus) -> tuple[int, dict, dict]:
    seed_n = _seed_pseudo_chunk()
    if os.path.exists(SLICE_PATH) and _count_rows(SLICE_PATH) >= COT_ROWS:
        print(f"[2/8] agreement slice already built; verifying meta + mirror.")
        return _finalize_slice(stamp)

    from chess_trainer.procpool import spawn_pool

    t0 = time.time()
    print(f"[2/8] building the 2M campaign's agreement slice: {COT_ROWS:,} "
          f"unique-FEN rows ({seed_n:,} seeded, ~{COT_ROWS - seed_n:,} to "
          f"generate at {gen.PROCS} workers) ...")
    have, plies = gen._merge_chunks(".jsonl", SLICE_PATH, COT_ROWS)
    agg = gen._aggregate_chunk_stats()
    history = list((_read_json(CAMPAIGN_PATH) or {}).get("gen_history") or [])
    next_seed = gen.SEED_BASE + agg["chunks"]
    with spawn_pool(gen.PROCS) as pool:
        while have < COT_ROWS:
            if agg["chunks"] >= gen.MAX_CHUNKS:
                raise SystemExit(
                    f"AGREE_MAX_CHUNKS exhausted: {agg['chunks']} chunks but "
                    f"only {have:,}/{COT_ROWS:,} unique rows. Investigate "
                    "before raising AGREE_MAX_CHUNKS and re-arming.")
            _window_guard(history)
            seeds = list(range(next_seed, next_seed + gen.PROCS))
            next_seed += gen.PROCS
            futures = [pool.submit(gen._gen_agree_chunk, s) for s in seeds]
            for fut in as_completed(futures):
                fut.result()
                # Heartbeat the run doc as each chunk lands: a full wave is
                # 10+ min of pool silence, and anything quiet >20 min reads
                # STALE? in the status CLI. Throttled internally (5s floor).
                rs.update(phase="generation")
            have, plies = gen._merge_chunks(".jsonl", SLICE_PATH, COT_ROWS)
            agg = gen._aggregate_chunk_stats()
            history.append({"chunks": agg["chunks"], "unique_rows": have,
                            "t": round(time.time() - t0, 1)})
            _update_campaign(gen_history=history[-400:])
            rate = (have - seed_n) / max(1e-9, (time.time() - t0) / 3600)
            eta_h = (COT_ROWS - have) / max(1.0, rate)
            rs.update(phase="generation", force=True, metrics={"generation": {
                "chunks": agg["chunks"], "unique_rows": have,
                "target_rows": COT_ROWS, "rows_per_h": round(rate),
                "eta_h": round(eta_h, 1)}})
            print(f"  merged {have:,}/{COT_ROWS:,} unique rows "
                  f"({rate:,.0f} generated/h; ~{eta_h:.1f}h left; "
                  f"{agg['chunks']} chunks)", flush=True)

    cov = gen._ply_coverage(plies)
    meta_path = SLICE_PATH.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {
        "rows": have, "seed_base": gen.SEED_BASE, "ply_coverage": cov,
        "generation_stats": dict(agg), "policy_stamp": stamp,
        "seed_slice": {"key": SEED_KEY, "rows": SEED_ROWS}})
    dataset_registry.ensure_pushed(AGREE2M_KEY, SLICE_PATH, meta_path,
                                   params=_slice_params())
    print(f"  agreement slice sealed: {have:,} rows in "
          f"{(time.time() - t0) / 3600:.1f}h -> {AGREE2M_KEY}")
    print(f"  coverage={cov}")
    return have, cov, agg


# --------------------------------------------------------------------------- #
# Phase 3: terse offset (computed, live-guarded, never a constant)
# --------------------------------------------------------------------------- #
def _declared_end_rows() -> list[dict]:
    """Campaigns' own declarations of the last cache row they *read*."""
    found: list[dict] = []

    def walk(obj, src: str) -> None:
        if isinstance(obj, dict):
            end = None
            if isinstance(obj.get("our_end_row"), int):
                end = obj["our_end_row"]
            elif (isinstance(obj.get("general_offset"), int)
                  and isinstance(obj.get("general_rows_consumed"), int)):
                end = obj["general_offset"] + obj["general_rows_consumed"]
            if end:
                found.append({"source": src, "end_row": end})
            for k, v in obj.items():
                walk(v, f"{src}:{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{src}[{i}]")

    paths = (
        [f"{ART}/checkpoints.json"]
        + sorted(glob.glob(f"{ART}/*corpus_report*.json"))
        + sorted(glob.glob(f"{ART}/*campaign*.json"))
        + sorted(glob.glob("chess-trainer/docs/research/*.json"))
    )
    for p in paths:
        doc = _read_json(p)
        if doc is not None:
            walk(doc, os.path.basename(p))
    found.sort(key=lambda f: -f["end_row"])
    return found


def _resolve_offset() -> tuple[int, dict]:
    """max(doc scanner, declared consumption, ledger) -- guarded, then declared.

    Order matters: both live guards run BEFORE ``campaign_offset`` declares
    this run's own interval, or the guards would (correctly) flag our own
    declaration as the overlap. On resume the recorded offset is reused --
    re-resolving after our consumption is on record would double-advance.
    """
    report = _read_json(REPORT_PATH)
    if report and report.get("disjointness") and report.get("general_offset"):
        offset = consumption_ledger.campaign_offset(
            int(report["general_offset"]), rows=TOTAL, label=NAME,
            corpora=[CORPUS_PATH], report=report)
        print(f"[3/8] reusing recorded terse offset {offset:,} "
              "(this run's own consumption is now on record).")
        return offset, report["disjointness"]

    from chess_trainer import scale5x_run

    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = 1 << 62, 0
    probe = scale5x_run._disjointness_evidence()
    scanner_mark = int(probe["high_water_mark"])
    declared = _declared_end_rows()
    declared_mark = declared[0]["end_row"] if declared else 0
    ledger_mark = consumption_ledger.next_offset()
    offset = max(scanner_mark, declared_mark, ledger_mark)
    if offset <= 0:
        raise SystemExit(
            "No prior consumption found by any scanner. Not credible for this "
            "lineage -- refusing to start a 'fresh-only' run at offset 0.")

    # Live guards at the chosen offset, BEFORE our own declaration lands.
    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = offset, TOTAL
    ev = scale5x_run._disjointness_evidence()
    ledger_ev = consumption_ledger.disjointness_evidence(
        offset, TOTAL, raise_on_overlap=True)
    declared_offset = consumption_ledger.campaign_offset(
        offset, rows=TOTAL, label=NAME, corpora=[CORPUS_PATH], report=None)
    if declared_offset != offset:
        raise SystemExit(
            f"consumption_ledger resolved {declared_offset:,} != the guarded "
            f"offset {offset:,}; the guards above did not cover the interval "
            "that was actually declared. Refusing.")
    ev.update({
        "scanner_high_water_mark": scanner_mark,
        "declared_consumption_mark": declared_mark,
        "declared_consumption_source": declared[0]["source"] if declared else None,
        "top_declared_consumers": declared[:5],
        "ledger_next_offset": ledger_mark,
        "ledger_evidence": ledger_ev,
        "offset_rule": ("max(scale5x scanner high-water, max declared "
                        "our_end_row/general_offset+consumed, "
                        "consumption_ledger.next_offset) -- computed at build "
                        "time, live-guarded, never a constant"),
    })
    print(f"[3/8] terse tail starts at {offset:,} (scanner {scanner_mark:,}, "
          f"declared {declared_mark:,}, ledger {ledger_mark:,}).")
    return offset, ev


def _general_cache_path(need_total: int, offset: int) -> str:
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    min_depth = int(os.environ.get("PUBLIC_MIN_DEPTH", "20"))
    cache_path, meta_path = general._cache_paths(source, min_depth)
    key = general._cache_key(source, min_depth)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind.")
    rows = _count_rows(cache_path)
    if rows < offset:
        raise SystemExit(
            f"General cache has {rows:,} rows < the offset ({offset:,}); this "
            "is not the cache the prior runs trained from. Refusing.")
    if rows < need_total:
        raise SystemExit(
            f"General cache has {rows:,} rows < the {need_total:,} this run "
            f"needs (offset {offset:,} + {TOTAL:,}). Refusing to top up: at "
            "this size a shortfall means the offset or the cache is wrong.")
    print(f"  general cache: {rows:,} rows (need {need_total:,}).")
    return cache_path


# --------------------------------------------------------------------------- #
# Phase 4: the corpus (fresh terse tail + the ~8% agreement blend)
# --------------------------------------------------------------------------- #
def _corpus_cot_rows() -> int:
    n = 0
    for line in _stream_lines(CORPUS_PATH):
        line = line.strip()
        if line and is_cot_row(line.decode("utf-8", "replace")):
            n += 1
    return n


def _build_corpus(gen_stats: dict, cov: dict,
                  rs: RunStatus | None = None) -> dict:
    report = _read_json(REPORT_PATH)
    if (report and report.get("blend") and os.path.exists(CORPUS_PATH)
            and _count_rows(CORPUS_PATH) == TOTAL):
        consumption_ledger.declare_reused(
            [CORPUS_PATH], report, rows=report.get("general_rows_consumed") or TOTAL,
            label=NAME)
        print(f"[4/8] corpus already built ({TOTAL:,} rows); skipping.")
        return report

    offset, disjointness = _resolve_offset()

    # Crash-window recovery: corpus at full size, blend unrecorded. Re-running
    # the tail swap on an already-blended corpus would duplicate CoT rows, so
    # detect the blend from the bytes (a pure terse tail has zero <move> rows).
    if os.path.exists(CORPUS_PATH) and _count_rows(CORPUS_PATH) == TOTAL:
        n_cot = _corpus_cot_rows()
        if n_cot > 0:
            if abs(n_cot - COT_ROWS) > int(0.005 * COT_ROWS):
                raise SystemExit(
                    f"corpus holds {n_cot:,} CoT rows; neither pure terse (0) "
                    f"nor the full blend ({COT_ROWS:,}). Torn build -- delete "
                    f"{CORPUS_PATH} and re-arm.")
            print(f"[4/8] corpus already blended ({n_cot:,} CoT rows) but the "
                  "report was lost mid-crash; recording a recovered report.")
            report = {
                "total_rows": TOTAL, "general_offset": offset,
                "general_rows": TOTAL - n_cot, "general_rows_consumed": TOTAL,
                "our_end_row": offset + TOTAL,
                "disjointness": disjointness,
                "blend": {"recovered_from_corpus_scan": True,
                          "cot_rows": n_cot, "total_rows": TOTAL,
                          "cot_key": AGREE2M_KEY},
                "generation_stats": gen_stats, "ply_coverage": cov,
            }
            _write_json(REPORT_PATH, report)
            _update_campaign(corpus_report_recovered=True)
            return report

    print(f"[4/8] building corpus: {TOTAL:,} fresh terse rows "
          f"[{offset:,}, {offset + TOTAL:,}), then swapping the shuffled tail "
          f"{COT_ROWS:,} for the agreement slice ...")
    cache_path = _general_cache_path(offset + TOTAL, offset)
    counters = general._realistic_counters_enabled(None)
    print(f"  realistic counters: {counters}")
    tmp = CORPUS_PATH + ".tmp"
    i = kept = 0
    with open(tmp, "w") as out:
        for raw in _stream_lines(cache_path):
            if not raw.strip():
                continue
            if i >= offset:
                line = raw.decode("utf-8").rstrip("\n")
                if counters:
                    obj = json.loads(line)
                    line = general.realistic_counter_example(
                        general.Example(**obj)).to_json()
                out.write(line + "\n")
                kept += 1
                if rs and kept % 200_000 == 0:
                    rs.update(phase="corpus", metrics={"corpus": {
                        "streamed_rows": i + 1, "kept_rows": kept,
                        "target_rows": TOTAL}})
                if kept >= TOTAL:
                    break
            i += 1
            # The skip to a 60M+ offset is minutes of doc silence; tick it.
            if rs and i % 5_000_000 == 0:
                rs.update(phase="corpus", metrics={"corpus": {
                    "streamed_rows": i, "kept_rows": kept,
                    "target_rows": TOTAL}})
    if kept < TOTAL:
        raise SystemExit(f"terse tail came up short: {kept:,} < {TOTAL:,}.")
    os.replace(tmp, CORPUS_PATH)

    blend = cot_blend.blend_cot_slice(
        CORPUS_PATH,
        cot_key=AGREE2M_KEY,
        budget_rows=COT_ROWS,
        shuffle_seed=gen.SEED_BASE,
        slice_out=SLICE_PATH,
        max_repeats=1,
    )
    # The all-fresh contract, asserted on the blend's own accounting: the full
    # budget, entirely unique, no repeats, no raw/pad fill, no shortfall.
    if blend.get("total_rows") != TOTAL:
        raise SystemExit(f"corpus is {blend.get('total_rows'):,} rows, "
                         f"expected {TOTAL:,}.")
    if blend.get("unique_cot_rows") != COT_ROWS:
        raise SystemExit(
            f"blend kept {blend.get('unique_cot_rows')} unique CoT rows, "
            f"expected {COT_ROWS:,}; an all-fresh run cannot pad or repeat.")
    for bad_key in ("shortfall_rows", "raw_overflow_rows", "pad_rows"):
        if blend.get(bad_key):
            raise SystemExit(f"blend reports {bad_key}={blend[bad_key]}; an "
                             "all-fresh run cannot fill from anywhere else.")
    if (blend.get("repeats") or 1) > 1:
        raise SystemExit(f"blend repeated the slice x{blend['repeats']}; "
                         "repeating a spent slice is the exact failure this "
                         "campaign exists to avoid.")

    report = {
        "total_rows": TOTAL,
        "general_offset": offset,
        "general_rows": TOTAL - COT_ROWS,
        # Rows STREAMED from the cache, not rows kept: the tail swap drops
        # COT_ROWS of them. Recorded so the next campaign's high-water mark
        # counts what this run read.
        "general_rows_consumed": TOTAL,
        "our_end_row": offset + TOTAL,
        "realistic_counters": counters,
        "slice_rows": COT_ROWS,
        "slice_source_key": AGREE2M_KEY,
        "seed_slice": {"key": SEED_KEY, "rows": SEED_ROWS},
        "shuffle_seed": gen.SEED_BASE,
        "blend": blend,
        "disjointness": disjointness,
        "generation_stats": gen_stats,
        "ply_coverage": cov,
        "steps": TOTAL_STEPS,
        "freshness": (
            "terse = general-cache rows [offset, offset+total) strictly beyond "
            "every recorded consumer (scanner + declared + ledger, "
            "live-guarded); CoT = agreement-filtered traces from the shipped "
            "checkpoint at seed base 52000, seeded by the sealed #541 slice "
            "(fresh to this lineage), FEN-deduped, zero repeats, zero fill"),
    }
    meta_path = CORPUS_PATH.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {"rows": TOTAL, "params": report})
    dataset_registry.push(f"{NAME}_dataset_s{TOTAL}", CORPUS_PATH, meta_path,
                          rows=TOTAL, exhausted=False, params=report)
    _write_json(REPORT_PATH, report)
    _update_campaign(corpus_report_path=REPORT_PATH,
                     general_offset=offset, our_end_row=offset + TOTAL)
    return report


def _split_shards() -> list[str]:
    if all(os.path.exists(p) and _count_rows(p) == SHARD_ROWS
           for p in SHARD_PATHS):
        print(f"[4/8] shards already split ({N_SHARDS} x {SHARD_ROWS:,}).")
        return SHARD_PATHS
    print(f"[4/8] splitting the corpus into {N_SHARDS} x {SHARD_ROWS:,}-row "
          "shards ...")
    shares = []
    it = _stream_lines(CORPUS_PATH)
    for si, path in enumerate(SHARD_PATHS):
        tmp = path + ".tmp"
        n = n_cot = 0
        with open(tmp, "wb") as out:
            for raw in it:
                if not raw.strip():
                    continue
                out.write(raw if raw.endswith(b"\n") else raw + b"\n")
                n += 1
                if is_cot_row(raw.decode("utf-8", "replace")):
                    n_cot += 1
                if n >= SHARD_ROWS:
                    break
        if n != SHARD_ROWS:
            raise SystemExit(f"shard {si + 1} came up short: {n:,} rows.")
        share = n_cot / SHARD_ROWS
        if not (SHARD_SHARE_LO <= share <= SHARD_SHARE_HI):
            raise SystemExit(
                f"shard {si + 1} CoT share {share:.4f} outside "
                f"[{SHARD_SHARE_LO}, {SHARD_SHARE_HI}]; the interleave or the "
                "split is broken and every shard would train off-recipe.")
        os.replace(tmp, path)
        shares.append(round(share, 4))
        print(f"  shard {si + 1}: {n:,} rows, CoT share {share:.4f}")
    _update_campaign(shard_cot_shares=shares)
    return SHARD_PATHS


# --------------------------------------------------------------------------- #
# Phase 5: train the continuation (4 chained shards, durable resume)
# --------------------------------------------------------------------------- #
def _seed_pointer(src_state: str) -> None:
    name = checkpoints.SFT          # == f"{PREFIX}sft" (prefix read at import)
    existing = checkpoints.load_pointer(name)
    if existing:
        print(f"[5/8] {name} already seeded -> {existing}")
        return
    checkpoints.require_state_checkpoint(src_state, RESUME_FROM)
    checkpoints.save_pointer(name, src_state)
    print(f"[5/8] seeded {name} from {RESUME_FROM}: {src_state}")


def _shard_status_path(i: int) -> str:
    return f"{ART}/{NAME}_sft_status_shard{i}.json"


def _train_shard(i: int, shard_path: str, rs: RunStatus) -> dict:
    """Train shard ``i`` (1-based) as a subprocess with durable resume.

    Each shard resumes the ``freshcont_sft`` pointer chain (shard 1 starts at
    the champion state seeded above; shard N+1 starts where shard N ended), so
    every shard final is a genuine mid-trajectory checkpoint at a known row
    count, with a sampler path registered by the trainer.
    """
    status_path = _shard_status_path(i)
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/8] shard {i}/{N_SHARDS} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    print(f"[5/8] training shard {i}/{N_SHARDS} ({STEPS_PER_SHARD:,} steps, "
          f"batch {BATCH}, prefix {PREFIX}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      PREFIX,
        "SFT_DATASET_PATH": shard_path,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(TOTAL_STEPS),
        "RUN_STEP_OFFSET":  str((i - 1) * STEPS_PER_SHARD),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",
        "SFT_MODES":        "terse,cot",
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_shard{i}", force=True)
    wedges = 0
    while True:
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env)
        if proc.returncode == 0:
            break
        if proc.returncode == WEDGE_EXIT and wedges < 40:
            wedges += 1
            print(f"  trainer wedged (exit {WEDGE_EXIT}); retry {wedges}/40 "
                  "after 30s (durable resume, no steps lost).", flush=True)
            time.sleep(30)
            continue
        raise SystemExit(f"shard {i} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"shard {i} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint + sampler; refusing to guess.")
    checkpoints.annotate_checkpoint(
        status["checkpoint_id"],
        label=(f"Freshcont shard {i}/{N_SHARDS} (rows {i * SHARD_ROWS:,} of "
               f"the 2M all-fresh continuation from {RESUME_FROM})"),
        metrics={NAME: {"shard": i, "rows_through": i * SHARD_ROWS}},
        merge=True)
    _update_campaign(**{f"shard{i}": {
        "checkpoint_id": status["checkpoint_id"],
        "sampler_path": status["sampler_path"],
        "rows_through": i * SHARD_ROWS}})
    return status


# --------------------------------------------------------------------------- #
# Phase 6: benches (argmax screens on every shard; deep benches on the two
# candidates), the CoT-interface guard
# --------------------------------------------------------------------------- #
def _argmax_screens(shards_out: dict[int, dict], rs: RunStatus) -> dict[int, float]:
    jobs = []
    for i in sorted(shards_out):
        out = shards_out[i]
        if _metrics(out["checkpoint_id"]).get("wide_bench_argmax"):
            continue
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench_argmax", games=WB_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"),),
            label=f"shard{i}-argmax", campaign=RUN_ID))
    if jobs:
        bench_lanes.run_benches(jobs, rs=rs)
    matches = {}
    for i, out in shards_out.items():
        m = _need_metric(out["checkpoint_id"], "wide_bench_argmax")
        match = _g(m, "greedy", "match_score")
        if not isinstance(match, (int, float)):
            raise SystemExit(f"wide_bench_argmax on {out['checkpoint_id']} "
                             "lacks greedy.match_score.")
        matches[i] = float(match)
    return matches


def _pick_best_mid(matches: dict[int, float]) -> int:
    """Highest argmax match among shards 1..N-1; ties go to the LATER shard."""
    mids = [i for i in matches if i < N_SHARDS]
    return max(mids, key=lambda i: (matches[i], i))


def _deep_benches(cands: dict[str, dict], rs: RunStatus) -> None:
    jobs = []
    for name, out in cands.items():
        if _metrics(out["checkpoint_id"]).get("wide_bench"):
            continue
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench", games=WB_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "0"),),
            label=f"{name}-sampled", campaign=RUN_ID))
    if jobs:
        bench_lanes.run_benches(jobs, rs=rs)
    for name, out in cands.items():
        out["wide_bench"] = _need_metric(out["checkpoint_id"], "wide_bench")
        out["wide_bench_argmax"] = _need_metric(out["checkpoint_id"],
                                                "wide_bench_argmax")


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """Frozen-pack CoT metrics -- reported, gates promotion, never the verdict."""
    existing = _metrics(ckpt_id).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing
    from chess_trainer import frozen_eval
    from chess_trainer.tinker_io import (ResilientSamplingClient,
                                         batch_sample_moves,
                                         make_sampling_params)

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()

    def sample_fn(prompts, n, temperature):
        params = make_sampling_params(temperature=temperature, cot=True)
        groups = batch_sample_moves(sampling_client, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    metrics = frozen_eval.evaluate_pack(sample_fn, pack, sampled_n=1)
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
               for k, v in metrics.items()}
    prior = _metrics(ckpt_id)
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "cot_interface": metrics})
    return metrics


# --------------------------------------------------------------------------- #
# Phase 7: the ladders (final, best-mid, parent control -- one instrument)
# --------------------------------------------------------------------------- #
def _ladders(cands: dict[str, dict], parent_id: str, parent_sampler: str,
             rs: RunStatus) -> tuple[dict, dict]:
    policy = _shipped_policy_label()
    parent_run_id = f"elo_{NAME}_parent_ctl"
    jobs = [
        elo_lanes.EloJob(
            sampler_path=parent_sampler, run_id=parent_run_id,
            levels=DEFAULT_LEVELS, games=ELO_GAMES,
            checkpoint_id=None,          # NEVER annotate the pinned default
            policy=policy, label="parent-control", campaign=RUN_ID),
    ]
    for name, out in cands.items():
        jobs.append(elo_lanes.EloJob(
            sampler_path=out["sampler_path"],
            run_id=f"elo_{NAME}_{name}_{out['checkpoint_id']}",
            levels=DEFAULT_LEVELS, games=ELO_GAMES,
            checkpoint_id=out["checkpoint_id"],
            policy=policy, label=name, campaign=RUN_ID))
    landed = elo_lanes.run_ladders(jobs, rs=rs)

    control = landed[parent_run_id]
    _write_json(CONTROL_PATH, {
        "parent_id": parent_id, "policy": policy, "levels": DEFAULT_LEVELS,
        "games_per_rung": ELO_GAMES, "run_id": parent_run_id,
        "note": ("parent re-rated under the identical instrument in the same "
                 "campaign; the registry default's own annotation is never "
                 "touched (control lives here + in the campaign doc)"),
        "ladder": control})
    ratings = {"parent_control": control.get("elo")}
    for name, out in cands.items():
        ratings[name] = verdict_fallback.registry_elo(out["checkpoint_id"])
        if ratings[name] is None:
            raise SystemExit(f"ladder finished but {out['checkpoint_id']} has "
                             "no elo_ladder annotation.")
    _update_campaign(ratings=ratings, parent_control_run=parent_run_id)
    return ratings, landed


# --------------------------------------------------------------------------- #
# Phase 8: the pre-registered decision + the verdict document
# --------------------------------------------------------------------------- #
def _stale_reference() -> dict:
    """Comparison B inputs: the stale-fill 5x arms and the champion's
    HISTORICAL rating (the instrument those arms were rated under)."""
    arms = {}
    for cid in STALE_ARMS:
        arms[cid] = verdict_fallback.rating_point(verdict_fallback.registry_elo(cid))
    best_id = max((c for c in arms if arms[c] is not None),
                  key=lambda c: arms[c], default=None)
    return {"arms": arms, "best_id": best_id,
            "best": arms.get(best_id) if best_id else None}


def _decide(ratings: dict, cands: dict[str, dict], parent_id: str,
            parent_argmax_match: float | None) -> dict:
    thr = ab_stats.cross_arm_threshold(WB_GAMES)
    r_parent = verdict_fallback.rating_point(ratings["parent_control"])
    if r_parent is None:
        raise SystemExit("parent control ladder produced no rating point.")
    points = {n: verdict_fallback.rating_point(ratings[n]) for n in cands}
    child = max(points, key=lambda n: points[n] if points[n] is not None else -1e9)
    r_child = points[child]
    delta = r_child - r_parent
    band_pass = delta >= ELO_BAND

    # Corroboration (pre-registered): the wide-bench-argmax is the INDEPENDENT
    # instrument backing the ladder's winner. A 2-arm axis_points list would
    # be a silent no-op (ordering_along_axis returns "insufficient" below 3
    # points), so the bench is wired through the shared independent_check via
    # `ratings` -- margin-free by the shared guard's own convention: uphold
    # iff the chosen child's argmax match_score is not strictly below the
    # parent's. The child is listed first so an exact tie corroborates.
    child_match = _g(cands[child], "wide_bench_argmax", "greedy", "match_score")
    winner, corr_info, corr_notes = verdict_fallback.corroborate(
        child if band_pass else None, thr,
        ratings={child: child_match, "parent": parent_argmax_match},
        control="parent",
        label="arm", instrument="the 50-game wide argmax bench")
    corroborated = winner is not None
    decision = "PASS" if (band_pass and corroborated) else "FAIL"

    # Comparison B (fill-at-scale), delta-based: two generations of instrument
    # drift rule out re-rating the #475 arms, so compare each child's delta to
    # ITS OWN same-instrument parent rating.
    stale = _stale_reference()
    r_champ_hist = verdict_fallback.rating_point(
        verdict_fallback.registry_elo(parent_id))
    if stale["best"] is not None and r_champ_hist is not None:
        delta_stale = stale["best"] - r_champ_hist
        stale_note = (f"registry: best stale arm {stale['best_id']} "
                      f"{stale['best']:.0f} vs champion (historical) "
                      f"{r_champ_hist:.0f}")
    else:
        delta_stale = -63.0
        stale_note = ("registry lookup failed for the 5x arms; using the "
                      "pre-registered constant (1460 - 1523 = -63)")
    fresh_beats_stale = delta >= delta_stale + ELO_BAND

    return {
        "decision": decision,
        "band_pass": band_pass,
        "corroborated": corroborated,
        "corroboration": corr_info,
        "corroboration_notes": corr_notes,
        "noise_threshold_match": thr,
        "child": child,
        "elo": {"parent_control": r_parent,
                **{n: points[n] for n in points},
                "delta_child_vs_parent": round(delta, 1),
                "band": ELO_BAND},
        "comparison_b": {
            "delta_fresh": round(delta, 1),
            "delta_stale": round(delta_stale, 1),
            "fresh_beats_stale_by_band": fresh_beats_stale,
            "note": stale_note,
        },
    }


def _write_verdict(decision: dict, cands: dict[str, dict], ratings: dict,
                   parent_id: str, parent_iface: dict, report: dict,
                   matches: dict[int, float], best_mid_shard: int,
                   prereg_sha: str) -> str:
    d = decision["decision"]
    guards_ok = all(cands[n].get("cot_guard_ok") for n in cands)
    if d == "PASS":
        outcome = ("PASS -- continuation training on an all-fresh recipe still "
                   "pays. The corrected full 5x/10M rerun becomes a PROPOSABLE "
                   "question (it does not auto-launch)."
                   + ("" if guards_ok else " CoT-interface guard FAILED: "
                      "strength-pass, recipe-incomplete -- PROMOTION BLOCKED "
                      "until an interface-preserving recipe passes."))
    else:
        outcome = ("FAIL -- the scale-lane closure caveat is resolved CLOSED: "
                   "even with every slice fresh, continuing this lineage does "
                   "not clear the pre-registered band. Refresh-style "
                   "continuation training (including engine-refresh rebuilds) "
                   "is recorded DEAD; future strength work needs a different "
                   "mechanism, not more of the same data.")

    def row(cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"

    lines = [
        "# FRESHCONT verdict -- does continued training still pay? (2M all-fresh)",
        "",
        f"**Decision: {d}** ({time.strftime('%Y-%m-%d')})",
        "",
        outcome,
        "",
        "Pre-registered in `FRESHCONT_PREREG.md` (sha256 "
        f"`{prereg_sha[:16]}..` stamped at launch; bands frozen before "
        "training).",
        "",
        "## Instrument",
        "",
        f"- serving policy: `{_shipped_policy_label()}`",
        f"- ladder: levels `{DEFAULT_LEVELS}`, {ELO_GAMES} games/rung; parent "
        "re-rated as an in-campaign control lane (registry default's "
        "annotation untouched)",
        f"- benches: {WB_GAMES}-game wide benches; argmax screens on every "
        f"shard final; noise threshold (match, cross-arm) "
        f"{decision['noise_threshold_match']:.3f}",
        "",
        "## Corpus (every slice fresh)",
        "",
        row(["slice", "rows", "source", "freshness"]),
        row(["---", "---", "---", "---"]),
        row(["terse", f"{report.get('general_rows', TOTAL - COT_ROWS):,}",
             f"general cache [{report.get('general_offset', 0):,}, "
             f"{report.get('our_end_row', 0):,})",
             "beyond every recorded consumer (scanner+declared+ledger, "
             "live-guarded)"]),
        row(["agreement CoT", f"{COT_ROWS:,}", f"`{AGREE2M_KEY}`",
             f"generated from the shipped checkpoint (seed base "
             f"{gen.SEED_BASE}); sealed #541 slice ({SEED_ROWS:,} rows) "
             "seeded the merge, FEN-deduped, zero repeats/fill"]),
        "",
        "## Trajectory (argmax screens)",
        "",
        row(["shard", "rows through", "argmax match", "note"]),
        row(["---", "---", "---", "---"]),
    ]
    for i in sorted(matches):
        note = []
        if i == best_mid_shard:
            note.append("best mid-trajectory")
        if i == N_SHARDS:
            note.append("final")
        lines.append(row([i, f"{i * SHARD_ROWS:,}", _fmt(matches[i]),
                          ", ".join(note) or "--"]))
    lines += [
        "",
        "## Ratings (one instrument, one campaign)",
        "",
        row(["arm", "Elo", "vs parent control"]),
        row(["---", "---", "---"]),
    ]
    r_parent = decision["elo"]["parent_control"]
    lines.append(row([f"parent control ({parent_id})",
                      _fmt(_g(ratings, "parent_control", "display"),
                           "{}") if _g(ratings, "parent_control", "display")
                      else _fmt(r_parent, "{:.0f}"), "--"]))
    for name in cands:
        block = ratings.get(name) or {}
        disp = block.get("display") if isinstance(block, dict) else None
        pt = verdict_fallback.rating_point(block)
        lines.append(row([
            f"{name} ({cands[name]['checkpoint_id']})",
            disp or _fmt(pt, "{:.0f}"),
            _fmt((pt - r_parent) if pt is not None else None, "{:+.0f}")]))
    cb = decision["comparison_b"]
    lines += [
        "",
        "## Decision detail",
        "",
        f"- Comparison A (continuation viability): best child "
        f"`{decision['child']}` at {decision['elo']['delta_child_vs_parent']:+.1f} "
        f"Elo vs parent control; pre-registered band >= +{ELO_BAND:.0f} -> "
        f"band {'PASS' if decision['band_pass'] else 'FAIL'}; corroboration "
        f"{'upheld' if decision['corroborated'] else 'NOT upheld'} "
        f"({'; '.join(decision['corroboration_notes']) or 'clean'})",
        f"- Comparison B (fill-at-scale, delta-based): fresh-fill delta "
        f"{cb['delta_fresh']:+.1f} vs stale-fill delta {cb['delta_stale']:+.1f} "
        f"(each vs its own same-instrument parent rating; {cb['note']}); "
        f"fresh beats stale by >= {ELO_BAND:.0f}: "
        f"{'YES' if cb['fresh_beats_stale_by_band'] else 'NO'}",
        "",
        "## CoT-interface guard (gates promotion, never the Elo verdict)",
        "",
        row(["arm", "guard", "grounded (parent "
             + _fmt(_g(parent_iface, "grounded_claim_rate")) + ")", "detail"]),
        row(["---", "---", "---", "---"]),
    ]
    for name in cands:
        gd = cands[name].get("cot_guard") or {}
        lines.append(row([
            name,
            "ok" if cands[name].get("cot_guard_ok") else "FAIL",
            _fmt(_g(cands[name], "cot_interface", "grounded_claim_rate")),
            gd.get("summary") or json.dumps(
                {k: v for k, v in gd.items() if isinstance(v, (int, float, str))}
            )[:120]]))
    lines += [
        "",
        "## Consequence",
        "",
        outcome,
        "",
        ("Gated follow-ups: " if d == "PASS" else "Closure updates owed: ")
        + ("the 5x/10M rerun proposal must cite this verdict and re-verify "
           "fresh-CoT supply economics at 800k rows."
           if d == "PASS" else
           "SCALE5X_VERDICT.md caveat resolved; scale-lane closure notes "
           "updated; refresh-style retraining recorded dead."),
        "",
    ]
    text = "\n".join(lines)
    verdict_tables.write(VERDICT_PATH, text)
    print(f"[8/8] verdict published -> {VERDICT_PATH}")
    return outcome


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)
    prereg_sha = _prereg_gate()

    cfg = Config()
    print("=" * 70)
    print(f"FRESH-RECIPE CONTINUATION PROBE ({NAME})  {TOTAL:,} rows "
          f"({COT_ROWS:,} agreement-CoT, all slices fresh)  "
          f"{N_SHARDS} x {SHARD_ROWS:,}-row shards  from {RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
        f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", total_rows=TOTAL, cot_rows=COT_ROWS,
                     shards=N_SHARDS, agree_key=AGREE2M_KEY,
                     seed_slice=SEED_KEY, elo_band=ELO_BAND)

    rs = RunStatus(RUN_ID, kind="sft", phase="lineage",
                   total_steps=TOTAL_STEPS,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        parent_id, parent_sampler, src_state = gen._resolve_lineage()
        os.environ["AGREE_SAMPLER_PATH_RESOLVED"] = parent_sampler
        os.environ.setdefault("AGREE_RECORDED_POOL", gen.POOL_PATH)
        stamp = engine_policy.bench_policy_stamp(
            replace(engine_policy.shipped_config(), opening_variance=False),
            label=f"{NAME} generation argmax",
            notes=("opening variance pinned OFF for deterministic gating "
                   "(generation, not serving)",))
        _update_campaign(parent_id=parent_id, policy_stamp=stamp)

        _resume_check(src_state, cfg, rs)

        rs.update(phase="recorded_pool", force=True)
        gen._build_recorded_pool()

        rs.update(phase="generation", force=True)
        n_slice, cov, gen_stats = _build_slice(stamp, rs)

        rs.update(phase="corpus", force=True)
        report = _build_corpus(gen_stats, cov, rs)
        shards = _split_shards()

        _seed_pointer(src_state)
        shards_out: dict[int, dict] = {}
        for i in range(1, N_SHARDS + 1):
            status = _train_shard(i, shards[i - 1], rs)
            shards_out[i] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"]}

        rs.update(phase="bench", force=True)
        matches = _argmax_screens(shards_out, rs)
        best_mid = _pick_best_mid(matches)
        print(f"[6/8] argmax screens: "
              + ", ".join(f"shard{i}={matches[i]:.2f}" for i in sorted(matches))
              + f" -> best mid-trajectory = shard {best_mid}")
        _update_campaign(argmax_matches={str(i): matches[i] for i in matches},
                         best_mid_shard=best_mid)

        cands = {
            "final": dict(shards_out[N_SHARDS]),
            "best_mid": dict(shards_out[best_mid]),
        }
        _deep_benches(cands, rs)

        parent_entry = checkpoints.get_checkpoint(parent_id) or {}
        parent_iface = _cot_interface_bench(
            parent_id, parent_entry.get("sampler_path") or parent_sampler)
        for name, out in cands.items():
            print(f"benching CoT interface for {name} ({out['checkpoint_id']}) ...")
            out["cot_interface"] = _cot_interface_bench(
                out["checkpoint_id"], out["sampler_path"])
            guard, ok = cot_guard.cot_guard(parent_iface, out["cot_interface"])
            out["cot_guard"], out["cot_guard_ok"] = guard, ok

        rs.update(phase="ladder", force=True)
        ratings, landed = _ladders(cands, parent_id, parent_sampler, rs)

        rs.update(phase="verdict", force=True)
        parent_argmax = _g(_metrics(parent_id), "wide_bench_argmax",
                           "greedy", "match_score")
        decision = _decide(ratings, cands, parent_id, parent_argmax)
        outcome = _write_verdict(decision, cands, ratings, parent_id,
                                 parent_iface, report, matches, best_mid,
                                 prereg_sha)

        for name, out in cands.items():
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"Freshcont {name} ({'shard %d' % best_mid if name == 'best_mid' else 'shard %d' % N_SHARDS}"
                       f"/{N_SHARDS} of the 2M all-fresh continuation) -- "
                       f"{decision['decision']}"),
                metrics={NAME: {
                    "role": name, "decision": decision["decision"],
                    "delta_vs_parent_control":
                        decision["elo"]["delta_child_vs_parent"],
                    "cot_guard_ok": out.get("cot_guard_ok"),
                }},
                merge=True)

        slim = {}
        for name, out in cands.items():
            slim[name] = {k: v for k, v in out.items() if k != "cot_interface"}
            iface = out.get("cot_interface") or {}
            slim[name]["cot_interface"] = {k: v for k, v in iface.items()
                                           if k != "per_position"}
        _write_json(RESULTS_PATH, {
            "campaign": NAME,
            "prereg_sha256": prereg_sha,
            "parent_id": parent_id,
            "corpus_report": {k: v for k, v in report.items()
                              if k not in ("blend",)} | {
                                  "blend": {k: v for k, v in
                                            (report.get("blend") or {}).items()
                                            if k != "segments"}},
            "argmax_matches": {str(i): matches[i] for i in matches},
            "best_mid_shard": best_mid,
            "candidates": slim,
            "ratings": ratings,
            "decision": decision,
        })
        _update_campaign(state="done", decision=decision["decision"],
                         recommendation=outcome)
        rs.finish(note=f"{NAME} complete: {decision['decision']}")
        print(f"\nCampaign complete: {decision['decision']}\n{outcome}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
