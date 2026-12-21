"""
mistake_scale_run.py -- scaled own-mistake harvest + fixed-budget A/B
=====================================================================

Task #286. The anti-blunder curriculum (docs/research/
BLUNDER_CURRICULUM_VERDICT.md, verdict NEUTRAL) trained on only 9,256
own-mistake positions -- 1000 self-play games yield far fewer >=100cp blunders
than expected, well under the 20-50k target. Before concluding own-mistake
correction doesn't work, this campaign scales the slice properly and runs the
controlled experiment the first campaign couldn't:

1. **Scaled harvest.** The mix champion (``mix_sft-35d76d5f``) plays
   ``MSCALE_NEW_GAMES`` (default 3000) MORE games vs Stockfish skill 0 in
   sealed 50-game chunks (alternating greedy/sampled policy). Every model move
   with cp-loss >= 100 is recorded with the Stockfish-best label. The new
   records are merged with the original 9,256-row registry slice, FEN-deduped,
   and the combined slice (target 20k+) is registered + mirrored to Object
   Storage.
2. **Fixed-budget A/B.** Two arms warm-start from the SAME ``mix_sft`` state
   with identical hyperparameters and the same shuffle seed:

   * **Arm ctl (``msc_``):** ``MSCALE_TOTAL_ROWS`` fresh terse cache-tail rows.
   * **Arm mist (``msm_``):** the FIRST ``TOTAL - slice*UPWEIGHT`` of the SAME
     terse rows + the full mistake slice x``MISTAKE_UPWEIGHT``. So the arms
     differ in exactly one way: the last terse rows are swapped for upweighted
     own-mistake corrections.

3. **Judged on the blunder axis.** Each arm gets the standard 50+50 wide bench
   (blunder grading on). Verdict = mist vs ctl: blunder rate primary
   (>= 2pp drop on one policy without rising on the other), completion guard
   (within 12pp on both policies).

Terse rows are cache tail ``[GENERAL_OFFSET_ROWS, +TOTAL)`` -- default offset
35,760,000 = past every row consumed by ALL prior lineages including the
blunder campaign's 11.6M tail (24.16M + 11.6M) and prodmix's window
(25.06-25.22M, inside the blunder range) -- disjoint by the cache's
append-only dedup-by-FEN construction.

Launch (arm-file guarded workflow "Mistake Scale Run")::

    touch chess-trainer/artifacts/.arm-mistake-scale
    # then restart the workflow

Env (all defaulted):
  MSCALE_TOTAL_ROWS      400000     fixed per-arm row budget
  MSCALE_NEW_GAMES       3000       additional harvest games (50/chunk)
  MSCALE_MIN_SLICE_ROWS  20000      hard floor for the merged slice
  MISTAKE_SEED_KEY       mistake_mix_sft_35d76d5f_cp100_g1000
  MISTAKE_MIN_CPLOSS     100        harvest threshold (= the blunder bar)
  MISTAKE_UPWEIGHT       4          duplication factor in the mist arm
  GENERAL_OFFSET_ROWS    35760000   cache rows consumed by all prior lineages
  RESUME_FROM_POINTER    mix_sft    parent state pointer for BOTH arms
  WARM_START_ID          mix_sft-35d76d5f   harvest source + registry baseline
  LORA_RANK              128        must match the lineage
  PUBLIC_MIN_DEPTH       20         must match the cache key
  WIDE_BENCH_GAMES       50         per-arm final gate
  SFT_BATCH_SIZE         128
  SFT_BENCH_EVERY        500
  RUN_ID                 mistake_scale
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "MSCALE_TOTAL_ROWS":    "400000",
    "MSCALE_NEW_GAMES":     "3000",
    "MSCALE_CHUNK_GAMES":   "50",
    "MSCALE_MIN_SLICE_ROWS": "20000",
    "MISTAKE_SEED_KEY":     "mistake_mix_sft_35d76d5f_cp100_g1000",
    "MISTAKE_SEED_GAMES":   "1000",
    "MISTAKE_MIN_CPLOSS":   "100",
    "MISTAKE_UPWEIGHT":     "4",
    "GENERAL_OFFSET_ROWS":  "35760000",
    "RESUME_FROM_POINTER":  "mix_sft",
    "WARM_START_ID":        "mix_sft-35d76d5f",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "mistake_scale",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: per-arm prefixes are
# passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-mistake-scale"
TOTAL         = int(os.environ["MSCALE_TOTAL_ROWS"])
NEW_GAMES     = int(os.environ["MSCALE_NEW_GAMES"])
CHUNK_GAMES   = int(os.environ["MSCALE_CHUNK_GAMES"])
MIN_SLICE     = int(os.environ["MSCALE_MIN_SLICE_ROWS"])
SEED_KEY      = os.environ["MISTAKE_SEED_KEY"]
SEED_GAMES    = int(os.environ["MISTAKE_SEED_GAMES"])
M_MIN_LOSS    = int(os.environ["MISTAKE_MIN_CPLOSS"])
M_UPWEIGHT    = int(os.environ["MISTAKE_UPWEIGHT"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
WARM_ID       = os.environ["WARM_START_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID        = os.environ["RUN_ID"]

CAMPAIGN_PATH = f"{ART}/mistake_scale_campaign.json"
SEED_SLICE    = f"{ART}/mscale_seed_slice.jsonl"
MERGED_SLICE  = f"{ART}/mscale_mistake_slice.jsonl"
CHUNK_DIR     = f"{ART}/cache/mscale_mistake_chunks"
RESULTS_PATH  = "chess-trainer/docs/research/mistake_scale_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/MISTAKE_SCALE_VERDICT.md"
PRIOR_VERDICT = "chess-trainer/docs/research/BLUNDER_CURRICULUM_VERDICT.md"

ARMS = [
    # (arm name, pointer prefix, corpus path)
    ("ctl",  "msc_", f"{ART}/mscale_ctl_dataset.jsonl"),
    ("mist", "msm_", f"{ART}/mscale_mist_dataset.jsonl"),
]

# late imports after env is pinned
import chess  # noqa: E402

from chess_trainer import consumption_ledger  # noqa: E402
from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import chess_core  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer import verdict_tables    # noqa: E402
from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer.data_pipeline import Example  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402
from chess_trainer.tinker_io import ResilientSamplingClient  # noqa: E402
from chess_trainer.completion_benchmark import (  # noqa: E402
    BLUNDER_CP,
    SEVERE_BLUNDER_CP,
    BlunderScorer,
    play_completion_games_lockstep,
)
from chess_trainer.evaluate import (  # noqa: E402
    greedy_batch_policy,
    sampled_batch_policy,
    stockfish_opponent,
)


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
# Phase 1: scaled mistake harvest (seed slice + NEW_GAMES more games)
# --------------------------------------------------------------------------- #
class _Harvester(BlunderScorer):
    """BlunderScorer that also RECORDS each harvested mistake.

    For every model move with cp-loss >= ``min_loss`` it stores the position
    (FEN before the push), the move played, the Stockfish-best move (one extra
    analysis, only paid on mistakes) and the loss."""

    def __init__(self, engine, min_loss: int, depth: int | None = None) -> None:
        super().__init__(engine, depth)
        self.min_loss = min_loss
        self.records: list[dict] = []

    def __call__(self, board: chess.Board, move: chess.Move) -> None:
        loss = sf.move_cp_loss(self.engine, board, move, depth=self.depth)
        self.scored_moves += 1
        if loss >= BLUNDER_CP:
            self.blunders += 1
        if loss >= SEVERE_BLUNDER_CP:
            self.severe_blunders += 1
        if loss >= self.min_loss:
            best = sf.best_move(
                self.engine, board, depth=self.depth or CONFIG.teacher_depth
            )
            self.records.append({
                "fen": board.fen(),
                "played": move.uci(),
                "best": best.uci(),
                "cp_loss": int(loss),
            })


def _merged_key() -> str:
    return (f"mistake_{WARM_ID.replace('-', '_')}_cp{M_MIN_LOSS}"
            f"_g{SEED_GAMES + NEW_GAMES}")


def _chunk_path(i: int) -> str:
    return os.path.join(CHUNK_DIR, f"mistake_chunk_{i:03d}.jsonl")


def _pull_seed_slice() -> list[str]:
    """Pull the original 9,256-row slice (Example rows) from the registry."""
    meta = SEED_SLICE.replace(".jsonl", ".meta.json")
    if not os.path.exists(SEED_SLICE):
        dataset_registry.pull(SEED_KEY, SEED_SLICE, meta)
    if not os.path.exists(SEED_SLICE):
        raise SystemExit(
            f"Seed mistake slice {SEED_KEY!r} could not be pulled from the "
            "dataset registry; refusing to lose the original harvest."
        )
    with open(SEED_SLICE) as f:
        return [ln.strip() for ln in f if ln.strip()]


def _warm_start_sampler() -> str:
    entry = checkpoints.get_checkpoint(WARM_ID)
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(
            f"Warm-start registry entry {WARM_ID!r} missing or has no "
            "sampler_path; cannot harvest mistakes."
        )
    return entry["sampler_path"]


def _harvest_and_merge(cfg: Config, rs: RunStatus) -> int:
    """Merged-slice builder. Registry-first resume: if the merged key is
    already registered (rows recorded), pull it instead of re-harvesting."""
    merged_meta = MERGED_SLICE.replace(".jsonl", ".meta.json")
    if os.path.exists(MERGED_SLICE):
        have = _count_rows(MERGED_SLICE)
        if have >= MIN_SLICE:
            print(f"[1/4] Merged slice already built ({have:,} rows); skipping.")
            return have
    if dataset_registry.pull(_merged_key(), MERGED_SLICE, merged_meta):
        have = _count_rows(MERGED_SLICE)
        if have >= MIN_SLICE:
            print(f"[1/4] Merged slice pulled from registry ({have:,} rows).")
            return have

    seed_rows = _pull_seed_slice()
    n_chunks = math.ceil(NEW_GAMES / CHUNK_GAMES)
    todo = [i for i in range(n_chunks) if not os.path.exists(_chunk_path(i))]
    print(f"[1/4] Harvest: seed {len(seed_rows):,} rows + {NEW_GAMES} new games "
          f"of {WARM_ID} vs SF skill 0 ({n_chunks} chunks of {CHUNK_GAMES}, "
          f"{len(todo)} to play, alternating greedy/sampled, "
          f"cp-loss >= {M_MIN_LOSS}) ...")
    rs.update(phase="mistake_harvest", force=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)

    if todo:
        sampler = _warm_start_sampler()
        sampling_client = ResilientSamplingClient(model_path=sampler)
        tokenizer = sampling_client.get_tokenizer()
        g_pol = greedy_batch_policy(sampling_client, tokenizer, cfg)
        s_pol = sampled_batch_policy(sampling_client, tokenizer, cfg)
        with sf.open_engine() as engine:
            opponent = stockfish_opponent(engine, 0)
            for i in todo:
                policy_name = "greedy" if i % 2 == 0 else "sampled"
                pol = g_pol if i % 2 == 0 else s_pol
                harv = _Harvester(engine, M_MIN_LOSS)
                t0 = time.time()
                play_completion_games_lockstep(
                    pol, opponent, CHUNK_GAMES,
                    max_plies=cfg.completion_max_plies,
                    concurrency=cfg.completion_concurrency,
                    scorer=harv,
                )
                path = _chunk_path(i)
                tmp = f"{path}.tmp{os.getpid()}"
                with open(tmp, "w") as f:
                    for rec in harv.records:
                        rec["policy"] = policy_name
                        f.write(json.dumps(rec) + "\n")
                os.replace(tmp, path)
                print(f"  chunk {i + 1}/{n_chunks} ({policy_name}): "
                      f"{len(harv.records)} mistakes from {CHUNK_GAMES} games "
                      f"({(time.time() - t0)/60:.1f} min)", flush=True)
                rs.update(phase=f"mistake_harvest_{i + 1}/{n_chunks}")

    # Merge: seed slice rows first (keep their FENs), then new records,
    # FEN-deduped, illegal labels dropped (paranoia).
    seen: set[str] = set()
    rows: list[str] = []
    for line in seed_rows:
        try:
            fen = json.loads(line)["fen"]
        except (json.JSONDecodeError, KeyError):
            continue
        if fen in seen:
            continue
        seen.add(fen)
        rows.append(line)
    losses: list[int] = []
    new_rows = 0
    for i in range(n_chunks):
        with open(_chunk_path(i)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fen = rec["fen"]
                if fen in seen:
                    continue
                seen.add(fen)
                board = chess.Board(fen)
                best = chess.Move.from_uci(rec["best"])
                if best not in board.legal_moves:
                    continue  # never emit an unplayable label
                rows.append(Example(
                    prompt=chess_core.render_prompt(board),
                    completion=chess_core.render_completion(best),
                    best_move=best.uci(),
                    fen=fen,
                ).to_json())
                losses.append(rec["cp_loss"])
                new_rows += 1

    tmp = MERGED_SLICE + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, MERGED_SLICE)
    meta = {
        "rows": len(rows),
        "games": SEED_GAMES + NEW_GAMES,
        "seed_key": SEED_KEY,
        "min_cp_loss": M_MIN_LOSS,
        "source_checkpoint": WARM_ID,
        "new_rows": new_rows,
        "median_new_cp_loss":
            sorted(losses)[len(losses) // 2] if losses else None,
    }
    with open(merged_meta, "w") as f:
        json.dump(meta, f)
    if len(rows) < MIN_SLICE:
        raise SystemExit(
            f"Merged mistake slice has only {len(rows):,} rows "
            f"(< the {MIN_SLICE:,} floor). Raise MSCALE_NEW_GAMES and re-arm; "
            "sealed chunks are kept, so only the shortfall is played."
        )
    dataset_registry.push(_merged_key(), MERGED_SLICE, merged_meta,
                          rows=len(rows), exhausted=True,
                          params={"games": SEED_GAMES + NEW_GAMES,
                                  "min_cp_loss": M_MIN_LOSS,
                                  "seed_key": SEED_KEY,
                                  "source_checkpoint": WARM_ID})
    print(f"  merged slice ready: {len(rows):,} unique positions "
          f"({new_rows:,} new) -> {MERGED_SLICE} [{_merged_key()}]")
    return len(rows)


# --------------------------------------------------------------------------- #
# Phase 2: seed both arms' state pointers from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> None:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _, prefix, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[2/4] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[2/4] Seeded {name} from {RESUME_FROM}: {src}")


# --------------------------------------------------------------------------- #
# Phase 3: build both corpora (same terse tail, same shuffle seed)
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int) -> str:
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    rows = _count_rows(cache_path)
    if rows < need_total:
        raise SystemExit(
            f"General cache has {rows:,} rows < needed {need_total:,} "
            f"(offset {GEN_OFFSET:,} + {TOTAL:,}); refusing to mine here -- "
            "check GENERAL_OFFSET_ROWS against the cache the prior runs built."
        )
    return cache_path


def _build_corpora(slice_rows: int) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='mistake_scale_run',
        report=report, corpora=[path for _, _, path in ARMS])

    if (
        report
        and report.get("slice_rows") == slice_rows
        and all(os.path.exists(p) and _count_rows(p) == TOTAL for _, _, p in ARMS)
    ):
        print(f"[3/4] Corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    up_rows = slice_rows * M_UPWEIGHT
    if up_rows >= TOTAL // 2:
        raise SystemExit(
            f"Upweighted slice ({up_rows:,}) >= half the budget ({TOTAL:,}); "
            "raise MSCALE_TOTAL_ROWS or lower MISTAKE_UPWEIGHT."
        )
    print(f"[3/4] Building corpora: ctl = {TOTAL:,} terse; mist = "
          f"{TOTAL - up_rows:,} terse + {slice_rows:,} x{M_UPWEIGHT} mistakes "
          f"({up_rows / TOTAL * 100:.1f}%) ...")

    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    resample = general._realistic_counters_enabled(None)
    terse: list[str] = []
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + TOTAL:
                break
            if i >= GEN_OFFSET:
                if resample:
                    obj = json.loads(line)
                    line = general.realistic_counter_example(
                        Example(**obj)).to_json()
                terse.append(line)
            i += 1
    if len(terse) < TOTAL:
        raise SystemExit(f"Terse tail came up short: {len(terse):,} < {TOTAL:,}.")

    with open(MERGED_SLICE) as f:
        slice_lines = [ln.strip() for ln in f if ln.strip()]
    assert len(slice_lines) == slice_rows, (len(slice_lines), slice_rows)

    corpora = {
        "ctl":  list(terse),
        "mist": terse[: TOTAL - up_rows] + slice_lines * M_UPWEIGHT,
    }
    for arm, _, path in ARMS:
        lines = corpora[arm]
        assert len(lines) == TOTAL, (arm, len(lines))
        random.Random(0).shuffle(lines)  # same seed: same schedule geometry
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
        print(f"  arm {arm}: {len(lines):,} rows -> {path}")

    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "slice_key": _merged_key(),
        "slice_rows": slice_rows,
        "upweight": M_UPWEIGHT,
        "mist_terse_rows": TOTAL - up_rows,
        "mistake_fraction": round(up_rows / TOTAL, 4),
        "realistic_counters": resample,
        "steps_per_arm": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": "terse = cache tail rows [offset, offset+total) of the "
                        "append-only dedup-by-FEN general cache, past every "
                        "prior lineage's rows; the mist arm's terse rows are "
                        "the first (total - slice*upweight) rows of ctl's",
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 4: train both arms serially + wide-bench + verdict
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, corpus: str, steps: int,
               step_offset: int, total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/mistake_scale_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[4/4] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Registry (git-tracked) is the durable record across workspace resets.
    for e in checkpoints.list_checkpoints():
        ms = (e.get("metrics") or {}).get("mistake_scale") or {}
        if ms.get("arm") == arm and e.get("sampler_path"):
            print(f"[4/4] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[4/4] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": corpus,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",  # continue the seeded per-arm state pointer
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint; refusing to guess."
        )
    checkpoints.annotate_checkpoint(
        status["checkpoint_id"], metrics={"mistake_scale": {"arm": arm}})
    return status


def _run_wide_bench(ckpt_id: str, sampler_path: str, arm: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (
        prior.get("checkpoint_id") == ckpt_id
        and (prior.get("wide_bench") or {}).get("games", 0) >= games
    ):
        print(f"  wide bench restored from prior results doc for {ckpt_id}.")
        checkpoints.annotate_checkpoint(
            ckpt_id, metrics={"wide_bench": prior["wide_bench"]})
        return prior["wide_bench"]
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(games),
        "RUN_ID": f"widebench_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


# Verdict thresholds -- identical to the first blunder campaign so results are
# directly comparable. Blunder rates are per-move over ~3000 scored moves per
# half; completion is per-game over 50 games (sd ~7pp).
BLUNDER_WIN_PP = 0.02
COMPLETION_GUARD_PP = 0.12


def _verdict(ctl: dict, mist: dict) -> tuple[str, dict]:
    def d(pol, key):
        f = (mist.get(pol) or {}).get(key)
        b = (ctl.get(pol) or {}).get(key)
        if f is None or b is None:
            return None
        return round(f - b, 4)

    deltas = {
        pol: {k: d(pol, k) for k in
              ("blunder_rate", "severe_blunder_rate", "completion_rate",
               "match_score")}
        for pol in ("greedy", "sampled")
    }
    s_bl = deltas["sampled"]["blunder_rate"]
    g_bl = deltas["greedy"]["blunder_rate"]
    blunders_down = (
        s_bl is not None and s_bl <= -BLUNDER_WIN_PP
        and (g_bl is None or g_bl <= BLUNDER_WIN_PP / 2)
    ) or (
        g_bl is not None and g_bl <= -BLUNDER_WIN_PP
        and (s_bl is None or s_bl <= BLUNDER_WIN_PP / 2)
    )
    completion_holds = (
        (deltas["sampled"]["completion_rate"] or 0) >= -COMPLETION_GUARD_PP
        and (deltas["greedy"]["completion_rate"] or 0) >= -COMPLETION_GUARD_PP
    )
    # Task #394 rule (see chess_trainer.verdict_fallback): only an arm that
    # wins the PRIMARY metric (blunder rate) beyond the bar AND holds the
    # completion guard may be recommended; every other outcome keeps the
    # current default. With a single treatment arm there is no fallback walk.
    if blunders_down and completion_holds:
        rec = ("STRONG -- the scaled own-mistake slice cuts the blunder rate "
               "at a fixed budget; completion holds. Own-mistake correction "
               "WORKS once the slice is big enough; fold it into future "
               "corpora and consider ONE outcome-reward finisher chunk.")
    elif completion_holds:
        rec = ("NEUTRAL -- completion holds but blunder rate did not clear "
               "the 2pp bar even at 20k+ rows; own-mistake correction is now "
               "properly falsified as a blunder lever at this scale.")
    else:
        rec = ("REGRESS -- completion eroded beyond the guard; the upweighted "
               "mistake slice hurts at this fraction. Keep the current "
               "default corpus recipe.")
    return rec, deltas


def _write_verdict(report: dict, arms_out: dict, rec: str, deltas: dict) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    wc, wm = arms_out["ctl"]["wide_bench"], arms_out["mist"]["wide_bench"]

    def _g(w, pol, key):
        return ((w or {}).get(pol) or {}).get(key)

    def row(name, pol, key, pct=True):
        b, f = _g(wc, pol, key), _g(wm, pol, key)
        dl = (deltas.get(pol) or {}).get(key)
        fmt = (lambda v: f"{v*100:.1f}%" if v is not None else "--") if pct \
            else (lambda v: f"{v:.3f}" if v is not None else "--")
        if dl is None:
            dcell = "--"
        elif pct:
            dcell = f"{'+' if dl > 0 else ''}{dl*100:.1f}pp"
        else:
            dcell = f"{'+' if dl > 0 else ''}{dl:.3f}"
        return f"| {name} | {fmt(b)} | {fmt(f)} | {dcell} |"

    lines = [
        "# Scaled own-mistake A/B verdict (task #286)",
        "",
        f"- Parent: `{RESUME_FROM}` (`{WARM_ID}`); per-arm budget "
        f"{report['total_rows']:,} rows, 1 epoch, rank "
        f"{os.environ['LORA_RANK']}, batch {BATCH}, same shuffle seed.",
        f"- Mistake slice: `{report['slice_key']}` -- "
        f"{report['slice_rows']:,} unique own-blunder positions "
        f"(cp-loss >= {M_MIN_LOSS}, Stockfish-best labels) from "
        f"{SEED_GAMES + NEW_GAMES:,} champion self-play games "
        f"(vs the first campaign's 9,256 from 1,000).",
        f"- Arm ctl (`{arms_out['ctl']['checkpoint_id']}`): all-terse tail "
        f"rows [{report['general_offset']:,}, +{report['total_rows']:,}).",
        f"- Arm mist (`{arms_out['mist']['checkpoint_id']}`): same first "
        f"{report['mist_terse_rows']:,} terse rows + the slice "
        f"x{report['upweight']} ({report['mistake_fraction']*100:.1f}%).",
        f"- Gate: {games}+{games}-game wide bench each, blunder grading on.",
        "",
        f"## Verdict: **{rec}**",
        "",
        "| metric | ctl | mist | delta |",
        "|---|---:|---:|---:|",
        row("greedy blunder rate", "greedy", "blunder_rate"),
        row("greedy severe rate", "greedy", "severe_blunder_rate"),
        row("greedy completion", "greedy", "completion_rate"),
        row("greedy match score", "greedy", "match_score", pct=False),
        row("sampled blunder rate", "sampled", "blunder_rate"),
        row("sampled severe rate", "sampled", "severe_blunder_rate"),
        row("sampled completion", "sampled", "completion_rate"),
        row("sampled match score", "sampled", "match_score", pct=False),
        "",
        "Decision rule (identical to the first blunder campaign): blunder "
        f"rate (primary) must drop >= {BLUNDER_WIN_PP*100:.0f}pp on one "
        "policy without rising on the other; completion (guard) must hold "
        f"within {COMPLETION_GUARD_PP*100:.0f}pp on both. No promotion of "
        "the serving default either way (separate decision).",
        "",
        "Prior context: docs/research/BLUNDER_CURRICULUM_VERDICT.md (NEUTRAL "
        "at 9,256 rows inside a 13.7M mixed diet -- confounded by the sharp "
        "slice and the huge terse tail; this A/B isolates the mistake slice).",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")

    # Cross-link from the first campaign's verdict doc.
    mark = "## Follow-up (task #286)"
    if os.path.exists(PRIOR_VERDICT):
        with open(PRIOR_VERDICT) as f:
            prior = f.read()
        if mark not in prior:
            with open(PRIOR_VERDICT, "a") as f:
                f.write(
                    f"\n{mark}\n\nThe mistake slice was re-harvested at scale "
                    f"({report['slice_rows']:,} rows) and isolated in a "
                    "fixed-budget A/B: see MISTAKE_SCALE_VERDICT.md.\n"
                )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"SCALED OWN-MISTAKE A/B  budget={TOTAL:,}/arm  new_games={NEW_GAMES} "
          f"upweight=x{M_UPWEIGHT}  (parent {RESUME_FROM})  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    steps_per_arm = (TOTAL + BATCH - 1) // BATCH
    total_steps = steps_per_arm * len(ARMS)
    rs = RunStatus(RUN_ID, kind="sft", phase="harvest",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        slice_rows = _harvest_and_merge(cfg, rs)
        _update_campaign(slice_rows=slice_rows, slice_key=_merged_key())
        _seed_pointers()
        rs.update(phase="corpora", force=True)
        report = _build_corpora(slice_rows)

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, corpus) in enumerate(ARMS):
            status = _train_arm(arm, prefix, corpus, steps_per_arm,
                                idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"]}

        rs.update(phase="wide_bench", force=True)
        for arm in arms_out:
            print(f"[4/4] Wide bench arm {arm} "
                  f"({arms_out[arm]['checkpoint_id']}) ...")
            wb = _run_wide_bench(arms_out[arm]["checkpoint_id"],
                                 arms_out[arm]["sampler_path"], arm)
            if not wb:
                raise SystemExit(f"arm {arm} wide bench missing after run.")
            arms_out[arm]["wide_bench"] = wb

        rec, deltas = _verdict(arms_out["ctl"]["wide_bench"],
                               arms_out["mist"]["wide_bench"])
        _write_verdict(report, arms_out, rec, deltas)

        for arm in arms_out:
            checkpoints.annotate_checkpoint(
                arms_out[arm]["checkpoint_id"],
                metrics={"mistake_scale": {
                    "arm": arm, "verdict": rec,
                    "slice_key": report["slice_key"],
                    "slice_rows": report["slice_rows"],
                    "total_rows": report["total_rows"],
                }})

        results = {
            "corpus_report": report,
            "arms": arms_out,
            "deltas": deltas,
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        }
        _write_json(RESULTS_PATH, results)
        _update_campaign(state="done", verdict=rec)
        rs.finish(note=rec)
        print(f"\nMISTAKE_SCALE_COMPLETE  verdict: {rec}\n"
              f"  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
