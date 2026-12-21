"""
scale5x_run.py -- 5x the winning recipe: a 10M-row continuation of the champion
================================================================================

The one lever with a documented, monotone payoff on this project is **more
data** (1M -> 2M -> 10M cumulative moved sampled play 50% -> 70% -> 80%). Every
lane that tried to beat the reigning default with a new *idea* -- RL (three
objectives), perception features, phase specialists, ensembling, two-ply
search, frontier CoT, blunder curricula -- closed as MATCH or worse.

So this run changes exactly one thing about the recipe that produced the
champion (``commscale5_sft-3e25da17``, 1523 Elo, a 2,000,000-row continuation
with the ~8% commentary-CoT blend): **the corpus is 5x bigger (10,000,000
fresh rows)**. Composition, adapter rank, batch size, learning rate, prompt
format and parent lineage are identical. The purpose is as much measurement as
gain -- the run answers "does the scale curve still pay, and how many rows
would 2000 Elo actually cost?". A null result that closes the scale lane is a
valid outcome.

Three hard-won constraints shape it (see docs/research/):

* **Lineage over row count.** The old 30M lineage reached 46% greedy
  completion but only 0.13 greedy match; the champion sits at 0.34 on 15x less
  data. We continue the *champion's training state*, never the 30M lineage.
* **The endpoint is usually not the best checkpoint.** The 30M run's final
  checkpoint benched 0.00 greedy match against 0.13 mid-trajectory. The Bench
  Watcher screens the trajectory (``SFT_BENCH_EVERY``); candidates are
  confirmed on the full 50+50 bench and only then rated.
* **The 50-game bench is a screen, not a verdict** (BENCH_VS_ELO.md): its
  noise floor is ~0.28 match points while the Elo ladder resolves ~106 Elo.
  This module stops at the confirmation bench; the ladder is run separately
  and the promotion decision needs both.

Corpus arithmetic, settled before launch (see the SCALE5X verdict):

* **Disjointness.** The general Lichess-evals cache is append-only and
  deduped by FEN, so rows ``[offset, offset+N)`` are new by construction. The
  highest offset any prior run consumed is 48,594,377 (the phase-specialist
  pool scan); this run starts at 48,600,000 and the cache holds 67,817,569
  rows, so the 10M slice needs no download.
* **Zero endgame rows.** EGMIX_VERDICT.md: endgame-heavy composition regressed
  on *this* lineage. Mixing it in would make the scale result unattributable.
* **The CoT blend at this scale -- blended per shard, not globally.** 8% of
  10M would be an 800,000-row budget against ~163k unique commentary rows: a
  4.9x shortfall the default token-accounted raw overflow cannot cover (the
  mined raw pool holds ~20.2M tokens against a ~205.7M-token target -- 9.8%,
  and ``select_raw_overflow`` rightly hard-fails below its 90% floor), and the
  raw sources are already mined dry. But this run trains as five chained 2M-row
  shards, and the standard swap runs on each shard: 8% of 2M is a 160,000-row
  budget, which the 162,687 unique rows *do* cover. Every shard therefore gets
  exactly the champion's blend -- 8%, unique rows, no repeat cap, no overflow
  fill -- and the campaign as a whole gets the full 800,000-row budget. The
  shard size is load-bearing for this: ``SHARD_ROWS`` above ~2,033,000 would
  push a shard's budget past unique supply, so it is asserted, not assumed.

Phases (each resumable):

  0. Arm-file gate / in-flight campaign resume.
  1. Seed the ``scale5x_sft`` state pointer from the champion's *state*
     pointer (hard-fails on a sampler path); the registry default is untouched.
  2. Step-0 resume check: save a sampler from the resumed training client and
     bench it before committing ~a day of training.
  3. Build the 10M-row corpus (streamed; disjointness recorded) + the standard
     fixed-budget CoT swap.
  4. Shard it (~2M rows/shard) so no single trainer process holds a 10M-row
     token cache in RAM.
  5. Train the shards sequentially, every shard chained with SFT_RESUME=1, all
     reporting into ONE campaign run doc.
  6. Final 50+50 wide bench of the last checkpoint + registry annotation
     (default untouched) + a results file for the verdict.

Launch (arm-file guarded workflow "Scale 5x SFT Run")::

    touch chess-trainer/artifacts/.arm-scale5x
    # then restart the workflow

Once in flight (campaign file says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted; override in the workflow command):
  SCALE5X_NAME           scale5x        campaign namespace
  SCALE5X_TOTAL_ROWS     10000000       fresh rows (the one variable)
  GENERAL_OFFSET_ROWS    48600000       past every prior lineage's consumption
  RESUME_FROM_POINTER    commscale5_sft the champion's flat STATE pointer
  SCALE5X_BASELINE_ID    commscale5_sft-3e25da17   the champion (bench control)
  COT_KEY                commentary_cot_cp15_v5    the champion's blend slice
  COT_FRACTION           0.08           the standard budget
  COT_FILL               repeat         scarce-supply policy (see above)
  COT_MAX_REPEATS        4              the documented repeat ceiling
  LORA_RANK              128            must match the lineage
  PUBLIC_MIN_DEPTH       20             must match the cache key
  SHARD_ROWS             2000000        rows per trainer process AND per blend
                                        (must keep 8% inside unique CoT supply)
  SFT_BATCH_SIZE         128
  SFT_EPOCHS             1              (per shard; shards chain into 1 epoch)
  SFT_BENCH_EVERY        2500           Bench Watcher cadence (campaign steps)
  SFT_CHECKPOINT_EVERY   250            durable-resume cadence (per shard)
  WIDE_BENCH_GAMES       50             confirmation bench
  RESUME_CHECK_GAMES     8              step-0 resume sanity bench games
  RUN_ID                 scale5x_sft
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import uuid

NAME = os.environ.get("SCALE5X_NAME", "scale5x")

_DEFAULTS = {
    "SCALE5X_TOTAL_ROWS":   "10000000",
    "GENERAL_OFFSET_ROWS":  "48600000",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "SCALE5X_BASELINE_ID":  "commscale5_sft-3e25da17",
    # The champion's blend, byte-for-byte: same slice, same fraction.
    "COT_KEY":              "commentary_cot_cp15_v5",
    "COT_FRACTION":         "0.08",
    "COT_FILL":             "repeat",
    "COT_MAX_REPEATS":      "4",
    # The biggest raw pool that exists, so the "raw overflow cannot cover this
    # budget" finding is recorded against the best available supply.
    "COT_RAW_KEY":          "rawtext_chunks_v2",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "SHARD_ROWS":           "2000000",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "2500",
    "SFT_CHECKPOINT_EVERY": "250",
    # Latency hiding only -- same batches, same order, same gradients (see
    # sft_train's module docstring), so it is safe to raise mid-run and it is
    # NOT a recipe variable. Raised from the default 3 when Tinker's per-call
    # latency (not its capacity) cut throughput ~450k -> ~260k ex/h mid-run.
    "SFT_PIPELINE_DEPTH":   "12",
    "WIDE_BENCH_GAMES":     "50",
    "RESUME_CHECK_GAMES":   "8",
    "RUN_ID":               f"{NAME}_sft",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator itself must NOT run under a namespace: the prefix is passed
# explicitly to the trainer subprocess (prodmix_run's convention).
os.environ.pop("CKPT_PREFIX", None)

ART         = "chess-trainer/artifacts"
ARM_FILE    = f"{ART}/.arm-{NAME}"
PREFIX      = f"{NAME}_"
TOTAL       = int(os.environ["SCALE5X_TOTAL_ROWS"])
GEN_OFFSET  = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH   = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
BASELINE_ID = os.environ["SCALE5X_BASELINE_ID"].strip()
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
SHARD_ROWS  = int(os.environ["SHARD_ROWS"])
RUN_ID      = os.environ["RUN_ID"]

CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
CORPUS_OUT    = f"{ART}/{NAME}_dataset.jsonl"
MANIFEST_PATH = f"{ART}/{NAME}_shards.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NAME}_results.json"

from chess_trainer import checkpoints
from chess_trainer import consumption_ledger
from chess_trainer import cot_blend
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import stockfish_engine as sf
from chess_trainer.completion_benchmark import print_report, run_both_policies
from chess_trainer.config import Config
from chess_trainer import run_status
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import await_future, make_service_client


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


_FADVISE_BYTES = 256 * 1024 * 1024


def _stream_lines(path: str):
    """Yield a huge file's lines as bytes without OOM-killing the container.

    Reading the ~27GB general cache end to end fills this box's cgroup page
    cache faster than the kernel reclaims it: three consecutive launches were
    SIGKILLed doing exactly that (``memory.events: oom_kill``), with the
    process itself holding almost no anonymous memory.
    ``POSIX_FADV_DONTNEED`` hands the pages we have already consumed back.
    """
    with open(path, "rb") as f:
        fd = f.fileno()
        pos = dropped = 0
        for line in f:
            pos += len(line)
            yield line
            if pos - dropped >= _FADVISE_BYTES:
                try:
                    os.posix_fadvise(fd, 0, pos, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                dropped = pos


def _count_rows(path: str) -> int:
    return sum(1 for line in _stream_lines(path) if line.strip())


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(CAMPAIGN_PATH, doc)
    return doc


def _claim_lane() -> bool:
    """Refuse to start when another live process already owns this campaign.

    The platform can start a second copy of a workflow without stopping the
    first.  Two trainers on one campaign each open their own Tinker run, fork
    the lineage, and interleave writes to the shared status doc -- the step
    counter oscillates and neither checkpoint chain is trustworthy.  The lane
    pid record (stamped with the boot id, so it cannot survive a reboot as a
    false positive) settles ownership immediately.
    """
    try:
        # Atomic check-and-claim (task #477): the old check-then-write pair
        # raced when two copies launched simultaneously.
        run_status.acquire_lease(RUN_ID, cmd_hint="scale5x_run")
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
    if os.path.exists(ARM_FILE) and not _claim_lane():
        return False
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
# Phase 1: seed the state pointer from the champion
# --------------------------------------------------------------------------- #
def _seed_pointer() -> str:
    name = PREFIX + "sft"
    existing = checkpoints.load_pointer(name)
    if existing:
        print(f"[1/6] {name} already seeded -> {existing}")
        return existing
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(
            f"Resume source pointer {RESUME_FROM!r} not found in checkpoints.json; "
            "refusing to initialize fresh weights -- this run is a continuation "
            "of the champion's training state, not a new lineage."
        )
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    checkpoints.save_pointer(name, src)
    print(f"[1/6] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: step-0 resume check (does the champion's state actually load?)
# --------------------------------------------------------------------------- #
def _resume_check(state_path: str, cfg: Config, rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    prior = campaign.get("resume_check") or {}
    if prior.get("ok"):
        print("[2/6] Resume check already passed; skipping.")
        return prior
    games = int(os.environ["RESUME_CHECK_GAMES"])
    print(f"[2/6] Resume check: loading the champion's state, saving a sampler, "
          f"benching {games}+{games // 2} games ...")
    rs.update(phase="resume_check", force=True)
    sc = make_service_client()
    training_client = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "resume-check state_path"))
    sampler_result = await_future(
        training_client.save_weights_for_sampler(
            f"{NAME}-resume-check-{uuid.uuid4().hex[:8]}"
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
    # The champion completes 70% of greedy games (median forfeit ply 100 over
    # 50 games). A state that failed to load behaves like an untrained model:
    # near-immediate forfeits. Gate on that signature, not on one noisy sample.
    broken = (
        g.get("completion_rate", 0) == 0
        and (g.get("median_forfeit_ply") or 0) < 15
    )
    row = {"greedy": g, "sampled": s, "sampler_path": sampler_result.path,
           "ok": not broken, "games": games, "parent": RESUME_FROM}
    _update_campaign(resume_check=row)
    rs.record_bench(0, greedy=g, sampled=s, source="resume_check",
                    sampler_path=sampler_result.path)
    if broken:
        raise SystemExit(
            "Resume check FAILED: the resumed state benches like an untrained "
            f"model (greedy completion 0%, median forfeit ply "
            f"{g.get('median_forfeit_ply')}). Refusing to burn a day of training "
            f"on a state that did not load. Investigate {state_path} before "
            "re-arming."
        )
    print(f"  resume check OK: greedy completion "
          f"{g.get('completion_rate', 0) * 100:.0f}%, median forfeit ply "
          f"{g.get('median_forfeit_ply')} (champion 50-game reference: 70%, ply 100)")
    return row


# --------------------------------------------------------------------------- #
# Phase 3: build the blended corpus (streamed terse tail + standard CoT swap)
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int) -> str:
    """The general cache, pulled from object storage if absent.

    Unlike prodmix_run this never tops the cache up by re-streaming the public
    DB: this run is sized to fit inside the rows already on hand, and a silent
    multi-hour download would hide a mis-set offset.
    """
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    if not os.path.exists(cache_path):
        print(f"  pulling general cache {key} from object storage ...")
        t0 = time.time()
        dataset_registry.pull(key, cache_path, meta_path)
        print(f"  pull finished in {(time.time() - t0) / 60:.1f} min")
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    # Deliberately NOT _count_rows: this file is ~27GB and counting it end to
    # end fills the cgroup's page cache faster than the kernel reclaims it --
    # dataset_registry.pull's own post-download count is what SIGKILLed the
    # first three launches. The row count is already recorded (meta sidecar,
    # written by the builder; registry pointer as the fallback), and the real
    # proof is the streamed build itself, which hard-fails if the cache runs
    # out before it has taken TOTAL rows past the offset.
    rows = None
    meta = _read_json(meta_path) or {}
    if isinstance(meta.get("rows"), int):
        rows, src = meta["rows"], os.path.basename(meta_path)
    else:
        entry = dataset_registry.get_entry(key) or {}
        if isinstance(entry.get("rows"), int):
            rows, src = entry["rows"], "datasets.json"
    if rows is None:
        raise SystemExit(
            f"General cache {cache_path} has no recorded row count (no meta "
            f"sidecar, no datasets.json pointer for {key}). Refusing to guess "
            "at this size."
        )
    if rows < need_total:
        raise SystemExit(
            f"General cache has {rows:,} rows < the {need_total:,} this run "
            f"needs (offset {GEN_OFFSET:,} + {TOTAL:,}). Refusing: either the "
            "offset is wrong or the cache is not the one prior runs used."
        )
    print(f"  general cache: {rows:,} rows per {src} (need {need_total:,}).")
    return cache_path


def _disjointness_evidence() -> dict:
    """Machine-checked proof that our offset is past every prior consumer.

    This used to be a campaign-local scanner, which meant exactly one campaign
    was protected and every other one could relaunch straight onto rows a prior
    run had trained on. The scan now lives in :mod:`consumption_ledger`, which
    unions the same report/registry evidence with what completed runs actually
    recorded; this stays as the campaign's entry point (and keeps raising on
    overlap) so ``fresh2m_run`` and the launch path are unchanged.
    """
    return consumption_ledger.disjointness_evidence(GEN_OFFSET, TOTAL)


def _cot_arithmetic() -> dict:
    """Resolve the blend at this scale BEFORE building anything.

    A *global* 8% blend of 10M rows would be an 800k-row budget against ~163k
    unique commentary rows -- a 4.9x shortfall, and the default token-accounted
    raw overflow cannot cover it. That verdict is measured here and recorded
    either way, because it is the reason the blend runs **per shard**: 8% of a
    2M-row shard is 160,000 rows, which unique supply *does* cover, so every
    shard gets exactly the champion's blend (8%, unique rows, no fill) and the
    campaign still spends the full 800k-row budget. No shrink, no repeat cap,
    no overflow -- the recipe is held constant and only the row count moves.
    """
    cot_key = os.environ["COT_KEY"]
    fraction = float(os.environ["COT_FRACTION"])
    raw_key = os.environ.get("COT_RAW_KEY", cot_blend.DEFAULT_RAW_KEY)
    global_budget = int(round(fraction * TOTAL))
    n_shards = math.ceil(TOTAL / SHARD_ROWS)
    shard_budget = int(round(fraction * SHARD_ROWS))

    slice_out = f"{ART}/{NAME}_cot_slice.jsonl"
    cot_blend.pull_cot_slice(cot_key, slice_out)
    unique = cot_blend._read_rows(slice_out)

    # Why the global blend is off the table -- measured, not asserted.
    raw_out = f"{ART}/{NAME}_raw_overflow_{raw_key}.jsonl"
    cot_blend.pull_cot_slice(raw_key, raw_out)
    raw_pool = cot_blend._read_rows(raw_out)
    raw_verdict: dict = {"raw_key": raw_key, "raw_pool_rows": len(raw_pool)}
    try:
        _rows, rep = cot_blend.select_raw_overflow(
            unique, global_budget - len(unique), raw_pool, raw_key=raw_key,
            seed=0,
        )
        raw_verdict.update(rep, usable=True)
    except SystemExit as e:
        raw_verdict.update(usable=False, reason=str(e))
        tok = cot_blend._tokenizer()
        have = sum(cot_blend._row_tokens(raw_pool, tok))
        sample = unique[: cot_blend.RAW_SAMPLE_ROWS]
        mean_cot = sum(cot_blend._row_tokens(sample, tok)) / max(1, len(sample))
        target = int(round(mean_cot * (global_budget - len(unique))))
        raw_verdict.update(raw_pool_tokens=have, raw_target_tokens=target,
                           coverage=round(have / max(1, target), 4))

    if shard_budget > len(unique):
        raise SystemExit(
            f"SHARD_ROWS={SHARD_ROWS:,} puts a shard's {fraction:.0%} CoT "
            f"budget at {shard_budget:,} rows, past the {len(unique):,} unique "
            f"rows in {cot_key}. Lower SHARD_ROWS (<= "
            f"{int(len(unique) / fraction):,}) so every shard keeps the "
            "champion's exact blend instead of falling back to a fill policy."
        )
    return {
        "cot_key": cot_key,
        "blend_scope": "per_shard",
        "budget_fraction": fraction,
        "shards": n_shards,
        "shard_rows": SHARD_ROWS,
        "shard_budget_rows": shard_budget,
        "campaign_budget_rows": global_budget,
        "unique_supply_rows": len(unique),
        "unique_headroom_rows": len(unique) - shard_budget,
        "repeats_across_campaign": round(global_budget / len(unique), 2),
        "resulting_cot_rows": shard_budget * n_shards,
        "resulting_cot_fraction": round(shard_budget * n_shards / TOTAL, 4),
        "parent_cot_rows": 160_000,
        "cot_exposure_vs_parent": round(shard_budget * n_shards / 160_000, 2),
        "global_blend_raw_fill_verdict": raw_verdict,
    }


def preflight() -> dict:
    """Composition + disjointness + blend arithmetic, with no side effects on
    training. Runs as ``python -m chess_trainer.scale5x_run preflight`` and
    again (recorded) as part of the real corpus build."""
    print("=" * 72)
    print(f"{NAME.upper()} PRE-FLIGHT  (no training, no corpus written)")
    print("=" * 72)
    ev = _disjointness_evidence()
    print(f"\n1. Disjointness of the general slice")
    print(f"   this run:          rows [{GEN_OFFSET:,}, {GEN_OFFSET + TOTAL:,})")
    print(f"   prior high-water:  {ev['high_water_mark']:,} "
          f"({ev['high_water_source']})")
    print(f"   margin:            {ev['margin_rows']:,} unused rows before us")
    for f in ev["top_prior_consumers"][:5]:
        print(f"     - {f['end_row']:>12,}  {f['source']}")

    cache_path, meta_path = general._cache_paths(
        os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL), MIN_DEPTH
    )
    key = general._cache_key(
        os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL), MIN_DEPTH
    )
    entry = dataset_registry.get_entry(key) or {}
    avail = entry.get("rows")
    print(f"\n2. Supply")
    print(f"   cache key:         {key}")
    print(f"   registry rows:     {avail:,}" if isinstance(avail, int)
          else f"   registry rows:     unknown")
    print(f"   need:              {GEN_OFFSET + TOTAL:,}")
    print(f"   on local disk:     {os.path.exists(cache_path)} ({cache_path})")
    if isinstance(avail, int) and avail < GEN_OFFSET + TOTAL:
        raise SystemExit(
            f"Registry says the cache holds {avail:,} rows < the "
            f"{GEN_OFFSET + TOTAL:,} needed."
        )

    cot = _cot_arithmetic()
    rv = cot["global_blend_raw_fill_verdict"]
    print(f"\n3. CoT blend at {TOTAL:,} rows -- blended PER SHARD")
    print(f"   campaign budget:   {cot['campaign_budget_rows']:,} rows "
          f"({cot['budget_fraction'] * 100:.0f}% of {TOTAL:,})")
    print(f"   unique supply:     {cot['unique_supply_rows']:,} rows "
          f"({cot['cot_key']})")
    if rv.get("usable"):
        print(f"   one global blend:  possible via raw overflow "
              f"({rv['raw_overflow_rows']:,} chunks) -- not used; per-shard "
              f"needs no fill at all")
    else:
        print(f"   one global blend:  IMPOSSIBLE -- the raw pool covers "
              f"{rv.get('coverage', 0) * 100:.1f}% of the "
              f"{rv.get('raw_target_tokens', 0):,}-token overflow target "
              f"(hard floor {cot_blend.RAW_MIN_FILL:.0%}) and raw sources are "
              f"already mined dry")
    print(f"   per-shard budget:  {cot['shard_budget_rows']:,} rows "
          f"({cot['budget_fraction'] * 100:.0f}% of {cot['shard_rows']:,}) "
          f"<= {cot['unique_supply_rows']:,} unique "
          f"(+{cot['unique_headroom_rows']:,} headroom) -> the champion's "
          f"exact blend, no fill policy")
    print(f"   -> {cot['resulting_cot_rows']:,} CoT rows = "
          f"{cot['resulting_cot_fraction'] * 100:.2f}% of the corpus across "
          f"{cot['shards']} shards ({cot['repeats_across_campaign']:.1f}x each "
          f"unique row over the campaign, {cot['cot_exposure_vs_parent']:.0f}x "
          f"the champion's absolute CoT exposure)")

    steps = (TOTAL + BATCH - 1) // BATCH
    print(f"\n4. Composition (the ONLY variable vs the champion is row count)")
    print(f"   general (terse):   {TOTAL - cot['resulting_cot_rows']:,}")
    print(f"   CoT blend:         {cot['resulting_cot_rows']:,}")
    print(f"   endgame:           0  (EGMIX_VERDICT.md: regressed on this lineage)")
    print(f"   total:             {TOTAL:,} rows = {steps:,} steps at batch {BATCH}")
    print(f"   parent:            {RESUME_FROM} -> {BASELINE_ID}")
    print(f"   rank {os.environ['LORA_RANK']}, {math.ceil(TOTAL / SHARD_ROWS)} "
          f"shards of <={SHARD_ROWS:,}")

    doc = {"disjointness": ev, "cot": cot, "total_rows": TOTAL,
           "general_offset": GEN_OFFSET, "steps": steps,
           "cache_key": key, "cache_rows": avail,
           "parent_pointer": RESUME_FROM, "baseline_id": BASELINE_ID}
    _write_json(f"{ART}/{NAME}_preflight.json", doc)
    print(f"\npre-flight recorded -> {ART}/{NAME}_preflight.json")
    return doc


def _build_corpus(rs: RunStatus) -> tuple[dict, dict]:
    """Phases 3+4: stream the fresh terse tail straight into shards, then give
    each shard the standard CoT swap.

    The two are one phase because neither a 10M-row Python list nor a 4GB
    joined string fits in this box's memory: ``blend_cot_slice`` holds the
    whole corpus it rewrites, so it is run on 2M-row shards -- exactly the
    champion's scale -- rather than on the campaign corpus. That is also what
    keeps the blend inside unique CoT supply (see :func:`_cot_arithmetic`).
    """
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    manifest = _read_json(MANIFEST_PATH)
    if (report and manifest
            and manifest.get("total_rows") == report.get("total_rows")
            and all(os.path.exists(s["path"]) and _count_rows(s["path"]) == s["rows"]
                    for s in manifest.get("shards", []))):
        # Resuming into training on shards built earlier: recover each shard's
        # sub-interval from the recorded offset and the manifest's own row
        # counts. Without this the completed trainer records only a lower
        # bound, the mark never advances, and the next campaign re-reads them.
        start = report.get("general_offset")
        if isinstance(start, int):
            for s in manifest.get("shards", []):
                consumption_ledger.declare_reused(
                    s["path"], {"general_offset": start}, rows=s["rows"],
                    label=NAME)
                start += s["rows"]
        print(f"[3/6] Corpus already built ({report['total_rows']:,} rows in "
              f"{len(manifest['shards'])} blended shards); skipping.")
        return report, manifest

    t0 = time.time()
    n_shards = max(1, math.ceil(TOTAL / SHARD_ROWS))
    print(f"[3/6] Building corpus: {TOTAL:,} fresh terse rows "
          f"[{GEN_OFFSET:,}, +{TOTAL:,}) streamed straight into {n_shards} "
          f"shards, each then given the standard CoT swap ...")
    pf = preflight()
    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)

    paths = [f"{CORPUS_OUT}.shard{i}" for i in range(n_shards)]
    counts = [0] * n_shards
    idx = written = 0
    out = open(paths[0] + ".tmp", "wb")
    try:
        for i, raw in enumerate(_stream_lines(cache_path)):
            if i < GEN_OFFSET:
                continue
            if written >= TOTAL:
                break
            if not raw.strip():
                continue
            out.write(raw if raw.endswith(b"\n") else raw + b"\n")
            counts[idx] += 1
            written += 1
            if counts[idx] >= SHARD_ROWS and idx + 1 < n_shards:
                out.close()
                os.replace(paths[idx] + ".tmp", paths[idx])
                print(f"  shard {idx}: {counts[idx]:,} terse rows "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                idx += 1
                out = open(paths[idx] + ".tmp", "wb")
    finally:
        if not out.closed:
            out.close()
    if written != TOTAL:
        raise SystemExit(
            f"Terse tail came up short: {written:,} < {TOTAL:,} -- the cache "
            f"ran out at row {GEN_OFFSET + written:,}."
        )
    os.replace(paths[idx] + ".tmp", paths[idx])
    print(f"  shard {idx}: {counts[idx]:,} terse rows "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # Declare each shard's slice of the terse interval, so that whichever
    # shards actually finish training are the ones recorded as consumed -- an
    # abandoned campaign must not burn supply it never showed the model.
    start = GEN_OFFSET
    for path, n in zip(paths, counts):
        consumption_ledger.declare(
            path,
            intervals=[{"lane": consumption_ledger.general_lane(),
                        "start": start, "rows": n}],
            note=f"{NAME} terse shard")
        start += n

    # The standard fixed-budget swap + reshuffle, per shard. It hard-fails
    # rather than silently producing a pure-terse corpus, and this run
    # additionally refuses any shortfall: falling back to a fill policy would
    # change the recipe, which is the one thing this experiment may not do.
    shards: list[dict] = []
    blends: list[dict] = []
    for i, path in enumerate(paths):
        rep = cot_blend.blend_cot_slice(
            path, slice_out=f"{ART}/{NAME}_cot_slice.jsonl", shuffle_seed=i)
        if rep.get("opted_out"):
            raise SystemExit(f"{NAME} is a CoT-blend production run; "
                             "COT_FRACTION=0 makes no sense here.")
        if rep.get("shortfall_rows"):
            raise SystemExit(
                f"shard {i}: the {rep['budget_rows']:,}-row CoT budget "
                f"outran unique supply by {rep['shortfall_rows']:,} rows and "
                f"fell back to '{rep['fill_strategy']}'. This run holds the "
                "champion's recipe constant -- lower SHARD_ROWS instead."
            )
        rows = rep["total_rows"]
        blends.append(rep)
        shards.append({
            "index": i,
            "path": path,
            "rows": rows,
            "steps": (rows + BATCH - 1) // BATCH,
            "status_path": f"{ART}/{NAME}_shard{i}_status.json",
            "cot_rows": rep["cot_rows"],
        })
        print(f"  shard {i}: {rows:,} rows, {rep['cot_rows']:,} CoT "
              f"({rep['cot_fraction'] * 100:.1f}%)", flush=True)

    total_rows = sum(s["rows"] for s in shards)
    cot_rows = sum(s["cot_rows"] for s in shards)
    manifest = {
        "total_rows": total_rows,
        "shard_rows_max": SHARD_ROWS,
        "batch": BATCH,
        "total_steps": sum(s["steps"] for s in shards),
        "shards": shards,
    }
    _write_json(MANIFEST_PATH, manifest)

    report = {
        "total_rows": total_rows,
        "general_rows": total_rows - cot_rows,
        "cot_rows": cot_rows,
        "cot_fraction": round(cot_rows / total_rows, 4),
        "endgame_rows": 0,
        "endgame_fraction": 0.0,
        "general_offset": GEN_OFFSET,
        "general_rows_consumed": TOTAL,
        "blend_scope": "per_shard",
        "shard_blends": blends,
        "steps": manifest["total_steps"],
        "scale_multiple_vs_parent": round(TOTAL / 2_000_000, 2),
        "disjointness": pf["disjointness"],
        "preflight_cot": pf["cot"],
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    _update_campaign(corpus_report=report)
    print(f"  corpus ready in {report['build_minutes']:.1f} min: "
          f"{total_rows:,} rows across {n_shards} shards, {cot_rows:,} CoT "
          f"({report['cot_fraction'] * 100:.1f}%), 0 endgame rows.")
    return report, manifest


# --------------------------------------------------------------------------- #
# Phase 5: chained shard training (every shard resumes full state)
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

        print(f"[5/6] Training shard {i} ({shard['rows']:,} rows, "
              f"{shard['steps']:,} steps, campaign offset "
              f"{offset:,}/{total_steps:,}) ...", flush=True)
        env = dict(os.environ)
        env.update({
            "CKPT_PREFIX":      PREFIX,
            "SFT_DATASET_PATH": shard["path"],
            "SFT_STATUS_PATH":  shard["status_path"],
            "RUN_ID":           RUN_ID,
            "RUN_TOTAL_STEPS":  str(total_steps),
            "RUN_STEP_OFFSET":  str(offset),
            "RUN_FINISH":       "0",
            # Shard 0 resumes too: the pointer was seeded from the champion's
            # final state, so the whole run is a continuation, never a fresh
            # initialization.
            "SFT_RESUME":       "1",
            # Blend corpora register dual-format checkpoints (terse + cot).
            "SFT_MODES":        "terse,cot",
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
# Phase 6: confirmation bench of the final checkpoint
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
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


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 72)
    print(f"{NAME.upper()}  budget={TOTAL:,} rows (5x the champion's 2M)  "
          f"parent={RESUME_FROM}  rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 72)
    _update_campaign(state="in_progress")

    steps = (TOTAL + BATCH - 1) // BATCH
    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   total_steps=steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="corpus", force=True)
        report, manifest = _build_corpus(rs)
        rs.update(total_steps=manifest["total_steps"], force=True)

        status = _train_shards(manifest, rs)
        ckpt_id = status["checkpoint_id"]
        sampler_path = status["sampler_path"]

        print(f"\n[6/6] Confirmation wide bench ({ckpt_id}) ...")
        rs.update(phase="wide_bench", force=True)
        wb = _run_wide_bench(ckpt_id, sampler_path)
        if not wb:
            raise SystemExit("wide bench left no annotation.")

        checkpoints.annotate_checkpoint(
            ckpt_id,
            label=(f"Scale5x ({report['total_rows'] // 1_000_000}M rows, "
                   f"{report.get('cot_fraction', 0) * 100:.1f}% CoT blend, 0% "
                   f"endgame, from {RESUME_FROM}, rank-{cfg.lora_rank}) "
                   f"final-epoch checkpoint; wide sampled match "
                   f"{(wb.get('sampled') or {}).get('match_score')}"),
            metrics={"scale5x": {"corpus_report": report,
                                 "role": "final_epoch_checkpoint",
                                 "baseline_id": BASELINE_ID}},
        )

        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "shards": manifest,
            "final_checkpoint_id": ckpt_id,
            "final_wide_bench": wb,
            "baseline_id": BASELINE_ID,
            "note": ("Trajectory candidates are screened from the Bench "
                     "Watcher curve and confirmed separately; the Elo ladder "
                     "is the verdict instrument (BENCH_VS_ELO.md)."),
        })
        _update_campaign(state="trained", checkpoint_id=ckpt_id)
        rs.finish(note=f"final checkpoint {ckpt_id}")
        print(f"\n{NAME.upper()}_TRAINED  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preflight":
        preflight()
    else:
        main()
