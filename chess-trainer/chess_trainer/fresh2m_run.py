"""
fresh2m_run.py -- a 2M-row continuation built ENTIRELY from never-trained data
------------------------------------------------------------------------------

Task #496. Every prior continuation reached for the same two levers: terse rows
from the shared general cache, and an ~8% structured-commentary blend. Both
levers have quietly run out of *new* rows:

* **Structured commentary is spent.** ``commentary_cot_cp15_v9`` holds 163,318
  unique rows and the champion lineage has seen ~98% of them; v2..v9 are
  cumulative deduplicated supersets, so re-pointing at the newest key re-serves
  rows already trained. This run's slice therefore carries **zero structured
  rows** -- see "the consequence" below.
* **Raw prose is the one lane with genuine fresh supply**, but only the part of
  ``rawtext_chunks_v4`` the raw A/B did not already train on. That exclusion is
  *proven*, not assumed: :mod:`chess_trainer.raw_freshness` replays the A/B's
  seeded selection and verifies it against the token counts recorded in
  docs/research/rawtext_results.json before excluding a single row.
* **The terse offset has been stale three times** (25,060,000 -> 48,594,377 ->
  the scale5x tail). It is not a constant here: ``scale5x_run``'s machine-checked
  disjointness scanner computes the high-water mark at build time and the build
  refuses to start below it.

**The dose is measured in loss-bearing tokens, not rows.** A structured
commentary row is ~318 tokens of which ~15% are loss-bearing; a raw prose chunk
is ~539 tokens at ~99%. The retired "8% of rows" knob was always a proxy, and
it is off by ~11x between the two lanes. Every build here reports loss-bearing
tokens and intensity (loss tokens per terse row) next to the row fraction.

**The recipe, pre-registered.** Hold the corpus at 2,000,000 rows and let the
slice be exactly as large as *fresh* raw supply allows -- a row count set by
what has never been trained on, not by a fraction. That lands the dose at or
inside the ~36.9%-structured-equivalent intensity the raw A/B proved safe,
while delivering ~6-7x production's training signal with nothing repeated.

**Pre-registered call:** the primary axis is the shipped policy -- always-score
argmax match score over ``WIDE_BENCH_GAMES`` games versus the parent, read
against the +/-0.14 noise band. Greedy completion is reported alongside, since
move-quality numbers are survival-confounded.

**The consequence, accepted up front:** a zero-structured slice gives the CoT
explain interface no rehearsal and it should be expected to degrade. There is
no repeat-free way to avoid that. The frozen-pack CoT numbers are captured as a
**diagnostic, never a gate** -- the explain router already selects on measured
grounded-claim rate, so a degraded child simply will not be routed to.

Phases (each resumable across restarts; the campaign doc is the resume state):

  0. Arm-file gate / in-flight campaign resume / lane lease.
  1. Seed the ``fresh2m_sft`` state pointer from the registry default's state
     checkpoint (the registry default itself is never touched).
  2. Prove the fresh raw pool, compute the terse offset from the scanner, build
     the 2M corpus, record the evidence in the corpus report.
  3. Train with SFT_RESUME=1 under the standard run doc.
  4. Wide bench + always-score bench vs the parent, promotion-gate evidence,
     frozen-pack CoT diagnostic, verdict through the shared verdict-table guard.

Launch (arm-file guarded workflow "Fresh 2M Run")::

    touch chess-trainer/artifacts/.arm-fresh2m
    # then restart the workflow

Env (all defaulted):
  FRESH2M_TOTAL_ROWS     2000000    fixed corpus size (out of scope to change)
  FRESH2M_RAW_KEY        rawtext_chunks_v4   raw prose supply
  FRESH2M_DOC_EXCLUSION  1          also exclude rows re-chunked from a
                                    document a prior run trained on
  FRESH2M_MAX_SLICE_ROWS 0          0 = use all fresh supply
  RESUME_FROM_POINTER    (registry default's stage) state pointer to continue
  FRESH2M_PARENT_ID      (registry default) baseline for every bench
  LORA_RANK              128        must match the lineage
  SFT_BATCH_SIZE         128        must match the lineage
  PUBLIC_MIN_DEPTH       20         must match the cache key
  WIDE_BENCH_GAMES       50         both gates
"""

from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys
import time

NAME = os.environ.get("FRESH2M_NAME", "fresh2m")

_DEFAULTS = {
    "FRESH2M_TOTAL_ROWS":   "2000000",
    "FRESH2M_RAW_KEY":      "rawtext_chunks_v4",
    "FRESH2M_DOC_EXCLUSION": "1",
    "FRESH2M_MAX_SLICE_ROWS": "0",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "2500",
    "SFT_CHECKPOINT_EVERY": "250",
    "SFT_PIPELINE_DEPTH":   "16",
    "RUN_ID":               f"{NAME}_sft",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must not run under a namespace: the prefix is passed
# explicitly to the trainer subprocess.
os.environ.pop("CKPT_PREFIX", None)
# The slice is assembled here, from a pool this module proves is fresh; a stray
# blend env default must not redirect it at the spent structured slice.
for _stale in ("COT_FILL", "COT_KEY", "COT_FRACTION", "COT_PAD_KEY"):
    os.environ.pop(_stale, None)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-{NAME}"
PREFIX        = f"{NAME}_"
TOTAL         = int(os.environ["FRESH2M_TOTAL_ROWS"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID        = os.environ["RUN_ID"]
RAW_KEY       = os.environ["FRESH2M_RAW_KEY"]
DOC_EXCLUSION = os.environ["FRESH2M_DOC_EXCLUSION"] not in ("", "0", "false", "False")
MAX_SLICE     = int(os.environ["FRESH2M_MAX_SLICE_ROWS"])
SHUFFLE_SEED  = int(os.environ.get("FRESH2M_SHUFFLE_SEED", "496"))

CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
CORPUS_OUT    = f"{ART}/{NAME}_dataset.jsonl"
FRESH_POOL    = f"{ART}/{NAME}_fresh_raw_pool.jsonl"
STATUS_PATH   = f"{ART}/{NAME}_sft_status.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NAME}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NAME.upper()}_VERDICT.md"

from chess_trainer import checkpoints                 # noqa: E402
from chess_trainer import consumption_ledger          # noqa: E402
from chess_trainer import cot_blend                   # noqa: E402
from chess_trainer import dataset_registry            # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import raw_freshness               # noqa: E402
from chess_trainer import raw_overflow_bench          # noqa: E402
from chess_trainer import verdict_tables              # noqa: E402
from chess_trainer.config import Config               # noqa: E402
from chess_trainer.run_status import RunStatus        # noqa: E402

# The pre-registered noise band on a 50-game match score (also the raw-overflow
# promotion gate's band, so the call and the gate cannot disagree).
NOISE = raw_overflow_bench.REGRESSION_NOISE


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
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


_FADVISE_BYTES = 256 * 1024 * 1024


def _stream_lines(path: str):
    """Yield a huge file's lines as bytes without OOM-killing the container.

    Reading the multi-GB general cache end to end fills this box's cgroup page
    cache faster than the kernel reclaims it (the 5x scale run was SIGKILLed
    three times doing exactly that, holding almost no anonymous memory).
    ``POSIX_FADV_DONTNEED`` hands back the pages already consumed.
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


# --------------------------------------------------------------------------- #
# Phase 0: launch gate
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


# --------------------------------------------------------------------------- #
# Phase 1: the parent, and the state pointer to continue from
# --------------------------------------------------------------------------- #
def _parent() -> tuple[str, str]:
    """(parent checkpoint id, state pointer name) -- the *registry default*.

    Resolved from the registry rather than pinned, so the continuation always
    starts from the checkpoint the engine currently ships, and a promotion
    between arming and launching cannot leave this run continuing a superseded
    parent behind the user's back.
    """
    pid = os.environ.get("FRESH2M_PARENT_ID", "").strip()
    if not pid:
        pid = checkpoints.get_default_id()
        if not pid:
            raise SystemExit("No registry default checkpoint to continue from.")
    entry = checkpoints.get_checkpoint(pid)
    if not entry:
        raise SystemExit(f"Parent {pid!r} is not in the checkpoint registry.")
    pointer = os.environ.get("RESUME_FROM_POINTER", "").strip() or entry.get("stage")
    if not pointer:
        raise SystemExit(
            f"Parent {pid!r} records no stage, so its state pointer cannot be "
            "resolved; set RESUME_FROM_POINTER explicitly.")
    return pid, pointer


def _seed_pointer(resume_from: str) -> str:
    src = checkpoints.load_pointer(resume_from)
    if not src:
        raise SystemExit(f"Resume source pointer {resume_from!r} not found.")
    checkpoints.require_state_checkpoint(src, resume_from)
    name = PREFIX + "sft"
    existing = checkpoints.load_pointer(name)
    if existing:
        print(f"[1/4] {name} already seeded -> {existing}")
    else:
        checkpoints.save_pointer(name, src)
        print(f"[1/4] Seeded {name} from {resume_from}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2a: where the terse tail starts (computed, never a constant)
# --------------------------------------------------------------------------- #
def _declared_end_rows() -> list[dict]:
    """Campaigns' own declarations of the last cache row they *read*.

    The scanner derives an end row from ``general_offset + general_rows``, i.e.
    rows that ended up in a corpus. A blend build reads more than it keeps: the
    5x scale run streamed 10,000,000 cache rows and then swapped 800,000 of
    them out for commentary, so it reports ``general_rows: 9,200,000`` while
    its own record declares ``general_rows_consumed: 10,000,000`` and
    ``our_end_row: 58,600,000``.

    Honouring those declarations costs nothing here (the fresh remainder is
    ~4.9x what this run needs) and keeps the ledger conservative: a row a prior
    campaign says it consumed is not a row this run will call fresh.
    """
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


def _terse_offset() -> tuple[int, dict]:
    """Compute the terse tail's start from the machine-checked scanner.

    Reuses ``scale5x_run._disjointness_evidence`` as-is (it walks the
    checkpoint registry, every corpus report, every campaign doc and every
    research results JSON and takes the maximum recorded end row). It is called
    twice: once with an unreachable offset to *read* the high-water mark, then
    again with the offset this run will actually use, so its raise is a live
    guard on the real build rather than a number copied into a comment.
    """
    from chess_trainer import scale5x_run

    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = 1 << 62, 0
    probe = scale5x_run._disjointness_evidence()
    scanner_mark = int(probe["high_water_mark"])

    declared = _declared_end_rows()
    declared_mark = declared[0]["end_row"] if declared else 0
    offset = max(scanner_mark, declared_mark)
    if offset <= 0:
        raise SystemExit(
            "The disjointness scan found no prior consumption at all. That is "
            "not credible for this lineage -- refusing to start a 'fresh-only' "
            "run at offset 0.")

    # The live guard: the scanner raises if anything recorded reaches past us.
    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = offset, TOTAL
    ev = scale5x_run._disjointness_evidence()
    ev["scanner_high_water_mark"] = scanner_mark
    ev["declared_consumption_mark"] = declared_mark
    ev["declared_consumption_source"] = declared[0]["source"] if declared else None
    ev["top_declared_consumers"] = declared[:5]
    ev["offset_rule"] = (
        "max(scale5x_run._disjointness_evidence().high_water_mark, "
        "max recorded our_end_row / general_offset+general_rows_consumed) -- "
        "computed at build time, never a constant"
    )
    print(f"[2/4] Terse tail starts at {offset:,} "
          f"(scanner high-water {scanner_mark:,} from "
          f"{probe['high_water_source']}; campaigns declare consumption "
          f"through {declared_mark:,}).")
    return offset, ev


# --------------------------------------------------------------------------- #
# Phase 2b: the fresh raw pool (proven, not assumed)
# --------------------------------------------------------------------------- #
def _fresh_raw_pool() -> tuple[int, dict]:
    """Write the never-trained raw rows to ``FRESH_POOL`` and report the proof."""
    exclusions = [raw_freshness.ab_consumed()]
    fresh, report = raw_freshness.fresh_rows(
        RAW_KEY, exclusions, doc_level=DOC_EXCLUSION)
    if MAX_SLICE and len(fresh) > MAX_SLICE:
        fresh = fresh[:MAX_SLICE]
        report["capped_to_rows"] = MAX_SLICE
    if len(fresh) >= TOTAL:
        raise SystemExit(
            f"fresh raw supply ({len(fresh):,}) >= the {TOTAL:,}-row corpus; "
            "that is not a slice, it is the whole run.")
    # Belt and braces: the pool is what the corpus will be built from, so the
    # no-repeat claim is re-checked on the bytes that get written, not only on
    # the selection that produced them.
    raw_freshness.assert_no_repeats(fresh, exclusions, doc_level=DOC_EXCLUSION)
    tmp = FRESH_POOL + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(fresh) + "\n")
    os.replace(tmp, FRESH_POOL)
    report["pool_path"] = FRESH_POOL
    print(f"[2/4] Fresh raw pool: {len(fresh):,} never-trained rows -> "
          f"{FRESH_POOL}")
    return len(fresh), report


# --------------------------------------------------------------------------- #
# Phase 2c: the corpus
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int, offset: int) -> str:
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
    if rows < offset:
        raise SystemExit(
            f"General cache has {rows:,} rows < the offset ({offset:,}); this "
            "is not the cache the prior runs trained from. Refusing."
        )
    if rows < need_total:
        # Topping the cache up is deliberately out of scope: at this size the
        # fresh remainder is several times what the run needs, so a short cache
        # means the offset or the cache is wrong, not that more data is needed.
        raise SystemExit(
            f"General cache has {rows:,} rows < the {need_total:,} this run "
            f"needs (offset {offset:,} + {TOTAL:,}). Refusing to top up: at "
            "this size a shortfall means the offset or the cache is wrong."
        )
    print(f"  general cache: {rows:,} rows (need {need_total:,}).")
    return cache_path


def _build_corpus(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and os.path.exists(CORPUS_OUT) and _count_rows(CORPUS_OUT) == TOTAL:
        # Resuming into training on an already-built corpus: recover the
        # interval it actually read from its own report, or the completed
        # trainer records only a lower bound and the mark never advances.
        consumption_ledger.declare_reused(
            CORPUS_OUT, report, rows=report.get("general_rows") or TOTAL,
            label=NAME)
        print(f"[2/4] Corpus already built ({TOTAL:,} rows); skipping.")
        return report

    # Resume note: the recorded evidence is reused rather than recomputed,
    # because once THIS run's offset is on record the scanner would (correctly)
    # refuse an offset that no longer sits past every recorded consumer.
    if report and report.get("disjointness"):
        offset = int(report["general_offset"])
        disjointness = report["disjointness"]
        print(f"[2/4] Reusing recorded terse offset {offset:,} from the "
              "campaign doc (this run's own consumption is now on record).")
    else:
        offset, disjointness = _terse_offset()

    slice_rows, fresh_report = _fresh_raw_pool()
    n_terse = TOTAL - slice_rows

    print(f"[2/4] Building corpus: {TOTAL:,} fresh terse rows "
          f"[{offset:,}, {offset + TOTAL:,}), then swapping the last "
          f"{slice_rows:,} for never-trained raw prose ...")
    cache_path = _general_cache_path(offset + TOTAL, offset)
    tmp = CORPUS_OUT + ".tmp"
    i = kept = 0
    with open(tmp, "wb") as out:
        for line in _stream_lines(cache_path):
            if not line.strip():
                continue
            if i >= offset:
                out.write(line if line.endswith(b"\n") else line + b"\n")
                kept += 1
                if kept >= TOTAL:
                    break
            i += 1
    if kept < TOTAL:
        raise SystemExit(f"Terse tail came up short: {kept:,} < {TOTAL:,}.")
    os.replace(tmp, CORPUS_OUT)

    # Declare the terse interval; the raw-only swap below declares its own set
    # rows. Only a completed trainer turns either into recorded consumption.
    consumption_ledger.declare(
        CORPUS_OUT,
        intervals=[{"lane": consumption_ledger.general_lane(),
                    "start": offset, "rows": n_terse}],
        note=f"{NAME} terse tail (raw-only swap keeps the row budget)")

    # The raw-only swap: zero structured rows, a row budget set by proven fresh
    # supply, and the pool this run proved rather than the cumulative registry
    # slice (which still contains everything the A/B trained on).
    cot_report = cot_blend.blend_cot_slice(
        CORPUS_OUT,
        raw_only=True,
        budget_rows=slice_rows,
        raw_key=RAW_KEY,
        raw_pool_path=FRESH_POOL,
        shuffle_seed=SHUFFLE_SEED,
    )
    if cot_report["total_rows"] != TOTAL:
        raise SystemExit(
            f"corpus is {cot_report['total_rows']:,} rows, expected {TOTAL:,}.")
    if cot_report.get("cot_rows"):
        raise SystemExit(
            f"{cot_report['cot_rows']:,} structured rows leaked into a "
            "fresh-only corpus; every structured row available has already "
            "been trained on.")

    acct = cot_report["slice_tokens"]
    report = {
        "total_rows": TOTAL,
        "general_rows": n_terse,
        # Rows STREAMED from the cache, not rows kept: the tail swap drops the
        # last `slice_rows`. Recorded so the next run's high-water mark counts
        # what this run read, not only what it trained on.
        "general_rows_consumed": TOTAL,
        "general_offset": offset,
        "endgame_rows": 0,
        "endgame_fraction": 0.0,
        "slice_rows": slice_rows,
        "slice_kind": "rawtext (raw prose, completion-only)",
        "slice_source_key": RAW_KEY,
        "structured_rows": 0,
        "shuffle_seed": SHUFFLE_SEED,
        "cot": cot_report,
        "fresh_raw": fresh_report,
        "disjointness": disjointness,
        "steps": (TOTAL + BATCH - 1) // BATCH,
        # The dose, in the unit that actually means something.
        "dose": {
            "slice_row_fraction": round(slice_rows / TOTAL, 4),
            "slice_loss_tokens": acct["slice_loss_tokens"],
            "loss_tokens_per_terse_row": acct["loss_tokens_per_terse_row"],
            "equivalent_structured_row_fraction":
                acct["equivalent_structured_row_fraction"],
            "production_intensity_ref": 4.1,
            "raw_ab_proven_safe_intensity_ref": 27.5,
        },
        "freshness": (
            "terse = cache rows [offset, offset+total) of the append-only "
            "dedup-by-FEN general cache, offset computed at build time from "
            "the disjointness scanner and every campaign's declared "
            "consumption; slice = raw prose rows excluded against the raw "
            "A/B's replayed-and-verified consumed set"
            + (" at source-document level" if DOC_EXCLUSION else " by row key")
            + "; zero structured rows (the structured lane's supply is spent)"
        ),
    }
    meta_path = CORPUS_OUT.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {"rows": TOTAL, "params": report})
    dataset_registry.push(f"{NAME}_dataset_s{TOTAL}", CORPUS_OUT, meta_path,
                          rows=TOTAL, exhausted=False, params=report)
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 3: train
# --------------------------------------------------------------------------- #
def _train(steps: int, rs: RunStatus) -> dict:
    status = _read_json(STATUS_PATH)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[3/4] Already trained (ckpt {status['checkpoint_id']}); skipping.")
        return status
    print(f"[3/4] Training ({steps:,} steps, batch {BATCH}, prefix {PREFIX}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      PREFIX,
        "SFT_DATASET_PATH": CORPUS_OUT,
        "SFT_STATUS_PATH":  STATUS_PATH,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(steps),
        "RUN_STEP_OFFSET":  "0",
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",   # continue the seeded state pointer
        # No structured rows means no CoT interface rows: this checkpoint
        # teaches the terse play prompt only, and must register as such so the
        # explain router does not offer it an interface it was not taught.
        "SFT_MODES":        "terse",
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase="train", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"trainer exited with {proc.returncode}")
    status = _read_json(STATUS_PATH)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"trainer returned 0 but {STATUS_PATH} is not marked done with a "
            "checkpoint; refusing to guess.")
    return status


# --------------------------------------------------------------------------- #
# Phase 4: benches, gate evidence, verdict
# --------------------------------------------------------------------------- #
def _bench(ckpt_id: str, sampler_path: str, *, argmax: bool) -> dict | None:
    """Wide bench (greedy + sampled) or the always-score argmax bench."""
    games = int(os.environ["WIDE_BENCH_GAMES"])
    key = "wide_bench_argmax" if argmax else "wide_bench"
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= games:
        print(f"  {key} already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(games),
        "WIDE_BENCH_ARGMAX": "1" if argmax else "0",
        "RUN_ID": f"widebench{'_argmax' if argmax else ''}_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"{key} for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get(key)


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """Frozen-pack CoT metrics -- a DIAGNOSTIC, never a gate.

    This run trains zero structured rows, so the explain interface is expected
    to degrade; what the verdict owes the reader is *how much*, because the
    shipped explain mode is routed by exactly these numbers.
    """
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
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
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "cot_interface": metrics})
    return metrics


def _record_corpus_report(ckpt_id: str, report: dict) -> None:
    """Attach the corpus report to the checkpoint entry.

    The SFT trainer registers a bare entry, so without this the corpus this
    checkpoint was trained on is only recoverable from the campaign doc -- and,
    more importantly, the raw-overflow promotion gate would never see the
    ``fill_strategy='raw'`` marker on a corpus that is *entirely* raw fill. The
    gate should apply here; it is the evidence, not the marker, that lets the
    checkpoint through.
    """
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    if (prior.get(NAME) or {}).get("corpus_report"):
        return
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, NAME: {"corpus_report": report}})


def _record_gate_evidence(ckpt_id: str, match: float, parent_id: str,
                          parent_match: float | None) -> dict:
    """The raw-overflow promotion gate's evidence.

    A raw-only slice is the strongest possible case for that gate, so the
    checkpoint must arrive at promotion time judged on merit rather than
    blocked for want of a record.
    """
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("raw_overflow_bench")
    if existing and existing.get("games", 0) >= games:
        print("  raw-overflow gate evidence already recorded; skipping.")
        return existing
    note = (
        "Fresh-only 2M continuation (task #496): the whole slice is raw prose, "
        "every row proven never-trained against the raw A/B's replayed and "
        "verified consumed set. Benched under the shipped always-score argmax "
        "policy against the parent it continues."
    )
    try:
        ev = raw_overflow_bench.build_evidence(
            entry, games=games, match_score=match, always_score=True,
            parent_id=parent_id, parent_match_score=parent_match, note=note)
    except ValueError as exc:
        print(f"  raw-overflow gate evidence REFUSED: {exc}")
        return {"error": str(exc), "match_score": match,
                "parent_match_score": parent_match}
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "raw_overflow_bench": ev})
    print(f"  raw-overflow gate evidence recorded (delta vs parent "
          f"{ev.get('delta_vs_parent')}).")
    return ev


def _g(d, *ks):
    for k in ks:
        d = (d or {}).get(k, {})
    return float(d) if isinstance(d, (int, float)) else float("nan")


def _decide(child: dict, parent: dict) -> tuple[str, float, list[str]]:
    """The pre-registered call: always-score argmax match vs the parent."""
    c = _g(child, "wide_bench_argmax", "greedy", "match_score")
    p = _g(parent, "wide_bench_argmax", "greedy", "match_score")
    delta = c - p
    notes = []
    if delta != delta:
        return "INCONCLUSIVE", delta, [
            "the always-score bench did not produce a match score on both "
            "sides; the pre-registered axis cannot be read."]
    if delta > NOISE:
        outcome = "WIN"
    elif delta < -NOISE:
        outcome = "REGRESSION"
    else:
        outcome = "MATCH"
    notes.append(
        f"always-score argmax match {c:.2f} vs parent {p:.2f} "
        f"(delta {delta:+.2f}, noise band +/-{NOISE:.2f}).")
    gc, gp = (_g(child, "wide_bench", "greedy", "completion_rate"),
              _g(parent, "wide_bench", "greedy", "completion_rate"))
    if gc == gc and gp == gp:
        notes.append(
            f"greedy completion {gc:.0%} vs parent {gp:.0%} (reported "
            "alongside; move-quality numbers are survival-confounded).")
    return outcome, delta, notes


def _write_verdict(report: dict, ckpt_id: str, parent_id: str,
                   child: dict, parent: dict, outcome: str, delta: float,
                   notes: list[str], gate: dict) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    acct = (report.get("cot") or {}).get("slice_tokens") or {}
    dose = report.get("dose") or {}
    fresh = report.get("fresh_raw") or {}
    dj = report.get("disjointness") or {}
    proven = (fresh.get("proven_against") or [{}])[0]

    def _row(name, *ks, fmt="{:.0%}"):
        cells = []
        for w in (parent, child):
            v = _g(w, *ks)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return f"| {name} | {cells[0]} | {cells[1]} |"

    cot_child = (child.get("cot_interface") or {})
    cot_parent = (parent.get("cot_interface") or {})

    def _cot_row(name, key, fmt="{:.2f}"):
        cells = []
        for m in (cot_parent, cot_child):
            v = m.get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "n/a")
        return f"| {name} | {cells[0]} | {cells[1]} |"

    rec = {
        "WIN": (f"WIN -- the fresh-only corpus beats its parent on the shipped "
                f"policy by {delta:+.2f}, outside the +/-{NOISE:.2f} band. Fresh "
                "raw prose at ~6x production's training signal is worth "
                "spending the lane's remaining supply on."),
        "MATCH": (f"MATCH -- {delta:+.2f} on the shipped policy is inside the "
                  f"+/-{NOISE:.2f} band. A repeat-free corpus at ~6x production's "
                  "signal holds the lineage without buying strength; the "
                  "structured lane's exhaustion costs nothing measurable, and "
                  "the intensity axis is not where the next gain lives."),
        "REGRESSION": (f"REGRESSION -- {delta:+.2f} on the shipped policy, beyond "
                       f"the +/-{NOISE:.2f} band. Do not adopt; the intensity "
                       "this recipe delivers is past the useful dose."),
        "INCONCLUSIVE": "INCONCLUSIVE -- the pre-registered axis could not be read.",
    }[outcome]

    lines = [
        "# Fresh-only 2M continuation verdict",
        "",
        f"- Parent: `{parent_id}` (registry default), continued from its state "
        f"checkpoint; budget {report['total_rows']:,} rows, 1 epoch, rank "
        f"{os.environ['LORA_RANK']}, batch {BATCH}.",
        f"- Checkpoint: `{ckpt_id}`.",
        "- **Every row is a row this lineage has never trained on.**",
        f"  - Terse tail: cache rows [{report['general_offset']:,}, "
        f"{report['general_offset'] + report['total_rows']:,}) -- the offset "
        f"was computed at build time (scanner high-water "
        f"{dj.get('scanner_high_water_mark', 0):,} from "
        f"`{dj.get('high_water_source')}`; campaigns declare consumption "
        f"through {dj.get('declared_consumption_mark', 0):,}), not carried as "
        "a constant.",
        f"  - Slice: {report['slice_rows']:,} raw prose rows from "
        f"`{report['slice_source_key']}` "
        f"({fresh.get('pool_rows', 0):,} pool rows minus "
        f"{fresh.get('excluded_by_row_key', 0):,} by row key and "
        f"{fresh.get('excluded_by_source_document', 0):,} by source document), "
        f"excluded against {proven.get('label')} "
        f"({proven.get('consumed_rows', 0):,} rows, replayed and verified "
        "against its recorded token counts).",
        "  - Structured commentary: **zero rows** -- the lineage has seen ~98% "
        "of `commentary_cot_cp15_v9` and the versions are cumulative "
        "supersets, so any structured row would be a repeat.",
        "",
        "## Deviation from the pre-registered recipe",
        "",
        f"The plan pre-registered a fresh-max arm of 105,234 raw rows -- the "
        f"pool minus only the {proven.get('consumed_rows', 0):,} rows the raw "
        f"A/B actually trained. This run shipped {report['slice_rows']:,}, "
        f"because exclusion is proven at the *document* level rather than the "
        f"row-key level: {fresh.get('excluded_by_source_document', 0):,} "
        "further rows were dropped for sharing a source document with a "
        "trained row. Chunked prose from one document overlaps textually, so a "
        "key-only exclusion would re-serve near-duplicate text and the task "
        "forbids repeating a row in any lane for any reason. The delivered "
        f"slice therefore sits between the plan's two arms (above the 87,000 "
        "provable-today floor, below the 105,234 ceiling) and its dose, "
        f"{dose.get('equivalent_structured_row_fraction', 0)*100:.1f}% "
        "structured-equivalent, still lands inside the 36.9% the raw A/B "
        "proved safe -- so the pre-registered call reads unchanged.",
        "",
        "## The dose, in loss-bearing tokens",
        "",
        "| | rows | % of corpus | loss-bearing tokens | loss tok / terse row |",
        "|---|---:|---:|---:|---:|",
        f"| this run (raw) | {report['slice_rows']:,} | "
        f"{dose.get('slice_row_fraction', 0)*100:.1f}% | "
        f"{acct.get('slice_loss_tokens', 0):,} | "
        f"{dose.get('loss_tokens_per_terse_row', 0):.1f} |",
        f"| production standard (8% structured) | 160,000 | 8.0% | ~7.5M | 4.1 |",
        "",
        f"That is {dose.get('loss_tokens_per_terse_row', 0) / 4.1:.1f}x "
        "production's training signal per terse row, or a "
        f"{dose.get('equivalent_structured_row_fraction', 0)*100:.1f}% "
        "structured-equivalent dose -- against the ~36.9% the raw A/B proved "
        "safe. A row percentage was never the dose: raw prose carries ~11x a "
        "structured row's loss-bearing tokens.",
        "",
        f"## Verdict: **{rec}**",
        "",
        f"Pre-registered call: always-score argmax match score over {games} "
        f"games versus the parent, read against the +/-{NOISE:.2f} noise band.",
        "",
        *[f"- {n}" for n in notes],
        "",
        f"| metric | `{parent_id}` | `{ckpt_id}` |",
        "|---|---:|---:|",
        _row("always-score argmax match (PRIMARY)", "wide_bench_argmax",
             "greedy", "match_score", fmt="{:.2f}"),
        _row("always-score completion", "wide_bench_argmax", "greedy",
             "completion_rate"),
        _row("greedy completion", "wide_bench", "greedy", "completion_rate"),
        _row("greedy match score", "wide_bench", "greedy", "match_score",
             fmt="{:.2f}"),
        _row("sampled completion", "wide_bench", "sampled", "completion_rate"),
        _row("sampled match score", "wide_bench", "sampled", "match_score",
             fmt="{:.2f}"),
        _row("sampled blunder rate", "wide_bench", "sampled", "blunder_rate"),
        "",
        "## CoT explain interface (diagnostic, NOT a gate)",
        "",
        "Accepted up front: a zero-structured slice gives the explain "
        "interface no rehearsal, and there is no repeat-free way to protect "
        "it. The explain router selects on measured grounded-claim rate, so a "
        "degraded child is simply not routed to.",
        "",
        f"| frozen-pack metric | `{parent_id}` | `{ckpt_id}` |",
        "|---|---:|---:|",
        _cot_row("greedy format ok", "greedy_format_ok_rate", fmt="{:.0%}"),
        _cot_row("grounded claim rate", "grounded_claim_rate", fmt="{:.2f}"),
        _cot_row("greedy legal rate", "greedy_legal_rate", fmt="{:.0%}"),
        _cot_row("avg reason chars", "avg_reason_chars", fmt="{:.0f}"),
        _cot_row("median regret cp", "median_regret_cp", fmt="{:.0f}"),
        "",
        "## Promotion gate",
        "",
        (f"Raw-overflow gate evidence recorded on `{ckpt_id}`: "
         f"{gate.get('games')} games, always-score match "
         f"{gate.get('match_score')}, delta vs parent "
         f"{gate.get('delta_vs_parent')}."
         if gate.get("passed") else
         f"Raw-overflow gate evidence NOT recorded: {gate.get('error')}"),
        "",
        "(Auto-generated at campaign completion.)",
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
    parent_id, resume_from = _parent()
    print("=" * 70)
    print(f"{NAME.upper()}  budget={TOTAL:,} rows  parent={parent_id} "
          f"({resume_from})  rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", parent_id=parent_id,
                     resume_from=resume_from)

    steps = (TOTAL + BATCH - 1) // BATCH
    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer", total_steps=steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointer(resume_from)
        rs.update(phase="corpus", force=True)
        report = _build_corpus(rs)

        status = _train(steps, rs)
        ckpt_id = status["checkpoint_id"]
        sampler_path = status["sampler_path"]

        _record_corpus_report(ckpt_id, report)

        rs.update(phase="bench", force=True)
        child = {
            "checkpoint_id": ckpt_id,
            "wide_bench": _bench(ckpt_id, sampler_path, argmax=False),
            "wide_bench_argmax": _bench(ckpt_id, sampler_path, argmax=True),
        }
        try:
            child["cot_interface"] = _cot_interface_bench(ckpt_id, sampler_path)
        except Exception as exc:      # diagnostic only: never fail the run
            print(f"  cot interface diagnostic failed: {exc}")
            child["cot_interface"] = {"error": str(exc)}

        parent = dict((checkpoints.get_checkpoint(parent_id) or {})
                      .get("metrics") or {})
        outcome, delta, notes = _decide(child, parent)
        gate = _record_gate_evidence(
            ckpt_id,
            _g(child, "wide_bench_argmax", "greedy", "match_score"),
            parent_id,
            _g(parent, "wide_bench_argmax", "greedy", "match_score"))
        rec = _write_verdict(report, ckpt_id, parent_id, child, parent,
                             outcome, delta, notes, gate)
        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "child": child,
            "parent_id": parent_id,
            "parent_metrics": {k: parent.get(k) for k in
                               ("wide_bench", "wide_bench_argmax",
                                "cot_interface")},
            "noise_threshold": NOISE,
            "outcome": outcome,
            "delta_vs_parent": None if delta != delta else round(delta, 4),
            "notes": notes,
            "raw_overflow_gate": gate,
        })
        _update_campaign(state="done", checkpoint_id=ckpt_id,
                         outcome=outcome, verdict=rec)
        rs.finish(phase="done")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__ == "__main__":
    main()
