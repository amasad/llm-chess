"""
rank_ab_run.py -- is the capacity wall the adapter rank, or the base model?
===========================================================================

Task #438. The SFT scaling curve has flattened to roughly a point and a half of
match score per 100M rows, and the queue's most expensive proposal (the
capacity pilot: buy a much larger base model) reads that flattening as *base*
capacity running out. There is a far cheaper explanation with the same
signature from outside: a LoRA adapter has a fixed parameter budget no matter
how large the base is, so a saturating adapter also flattens the curve. This
campaign is the control that separates the two, at the price of an ordinary
run.

What the probe found first (``rank_probe.py``, ``docs/research/rank_probe.json``)
-------------------------------------------------------------------------------
Two facts reshaped the design, and both are worth stating before the method:

* **The lineage is already at the provider's ceiling.** Tinker caps LoRA rank
  at **128** for ``Qwen/Qwen3-8B``, and every production campaign in this repo
  has trained at exactly 128 (the ``LORA_RANK`` default in ``config.py`` is 32,
  but no production run has ever used it -- rank 32 only ever appears in
  River-provider lanes, where the *provider* caps rank at 32). So there is no
  "substantially higher rank" left to buy on this base: the experiment can only
  be run *downward* from the ceiling.
* **Rank costs wall clock, not dollars.** Training is billed per token, and
  token count does not depend on rank, so all arms cost the same to run.

Running downward answers the same question. What we need to know is whether
strength is still *climbing* in rank at the data volume we train on. If it is,
the adapter is the binding constraint and 128 is a real wall. If 32, 64 and 128
land on top of each other, adapter capacity is not what is absorbing the data,
and the pilot's premise (base capacity) is the surviving explanation.

The finding that most changes the pilot's price
-----------------------------------------------
Every large base in the catalog caps *lower* than the 8B does: Inkling-Small,
Inkling, Nemotron-Super-120B and Qwen3.5-35B-A3B-Base all cap at rank 64, and
Kimi-K2.6, gpt-oss and Nemotron-Ultra-550B cap at 32. A bigger-base arm is
therefore forced to train a **smaller adapter** than the 8B lineage already
uses -- so "bigger base" and "half the rank" move together, and a flat or
negative pilot result would be uninterpretable without this campaign's rank-64
point to subtract the rank penalty out. That is why 64 is not a nice-to-have
intermediate here; it is the rank the pilot is forced into.

Design
------
* **Arms:** ``RANK_AB_RANKS`` (default 32, 64, 128). Rank 32 is the control the
  task specifies -- the config default, and the low anchor; 128 is 4x higher
  and the provider ceiling; 64 is the rank every large base allows.
* **Fresh from base, always.** A rank change cannot be a continuation: the
  adapter shape differs, so there is no parent to warm-start from. Every arm
  starts from ``MODEL_NAME`` with nothing but the corpus, which is also what
  makes the arms comparable to each other and to the pilot's matched-scratch
  control.
* **Row budget set by measured throughput, not by wishful thinking.** The
  probe timed the real corpus on the real service at ~3.2-4.3 s/step (batch
  128) across the three ranks; the first live arm then settled around 44k
  examples/h, i.e. roughly *three times slower* than the probe's best-of-N
  figure, which is exactly the account-contention swing this provider is known
  for. Budget with the live number: ~5.7 h per arm at **250k rows**, so ~17 h
  of training for three arms before benching. Arms train on the first 250k
  rows of the slice -- a deterministic prefix, byte-identical across arms.
  This is a real matched-data rank sweep, but it is **not** a claim about
  absolute strength: no arm should be compared to the lineage leader, which
  saw two orders of magnitude more data. See the verdict doc's power caveat.
* **One corpus, byte-identical across arms.** ``RANK_AB_DATASET_KEY`` names an
  already-built, already-registered slice (default ``egmix_dataset_s2000000``:
  the settled production recipe -- 2M rows, 30% pre-blend Syzygy endgame, the
  standard ~8% ``commentary_cot_cp15_v5`` blend, general rows from offset
  39.32M, which no lineage default has ever trained on). Reusing it rather than
  building a fresh slice keeps the arms on the same axis as the existing
  production run at zero build cost, and the pilot can reuse the same key to
  land its own arms on that axis.
* **Everything else pinned.** Same batch, LR, epochs, shuffle seed, modes. Rank
  is the only variable.
* **Measurement:** every arm gets the standard 50+50 wide bench *and* the
  shipped-policy always-score argmax bench (``WIDE_BENCH_ARGMAX=1`` -- the
  policy the app actually plays). The argmax match score is the primary axis;
  the ladder rates the control and the best arm.

Launch (arm-file guarded workflow "Rank Sweep")::

    touch chess-trainer/artifacts/.arm-rank-ab
    # then restart the workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file.

Env (all defaulted):
  RANK_AB_RANKS         32,64,128    arms; the first is the control
  RANK_AB_DATASET_KEY   egmix_dataset_s2000000   registered corpus slice
  RANK_AB_SOURCE_ROWS   2000000      rows the slice must have (hard-checked)
  RANK_AB_ROWS          250000       rows trained per arm (deterministic prefix)
  RANK_AB_BASELINE_ID   commscale5_sft-3e25da17  lineage leader, for context only
  MODEL_NAME            Qwen/Qwen3-8B
  SFT_BATCH_SIZE        128
  SFT_EPOCHS            1
  SFT_BENCH_EVERY       400          ~4 in-run points/arm (power check needs 3+)
  SFT_CHECKPOINT_EVERY  250
  WIDE_BENCH_GAMES      50
  RUN_ID                rank_ab
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

_DEFAULTS = {
    "RANK_AB_RANKS":        "32,64,128",
    "RANK_AB_DATASET_KEY":  "egmix_dataset_s2000000",
    "RANK_AB_SOURCE_ROWS":  "2000000",   # rows in the registered slice
    "RANK_AB_ROWS":         "250000",    # rows trained per arm (see docstring)
    "RANK_AB_BASELINE_ID":  "commscale5_sft-3e25da17",
    "MODEL_NAME":           "Qwen/Qwen3-8B",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    # 400 not the usual 1000: each arm is only ~1,950 steps, and the verdict's
    # power check needs at least 3 in-run points per arm to tell "still
    # climbing" from "plateaued". These points are async (bench_watcher) and
    # do not block training.
    "SFT_BENCH_EVERY":      "400",
    "SFT_CHECKPOINT_EVERY": "250",
    "WIDE_BENCH_GAMES":     "50",
    "RUN_ID":               "rank_ab",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator itself must never run under a namespace: per-arm prefixes
# are passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import verdict_fallback
from chess_trainer import verdict_tables
from chess_trainer.config import CONFIG
from chess_trainer.run_status import RunStatus

RANKS = [int(x) for x in os.environ["RANK_AB_RANKS"].split(",") if x.strip()]
if len(RANKS) < 2 or len(set(RANKS)) != len(RANKS):
    raise SystemExit(f"RANK_AB_RANKS needs >=2 distinct ranks: {RANKS}")
CONTROL = RANKS[0]

DATASET_KEY  = os.environ["RANK_AB_DATASET_KEY"]
SOURCE_ROWS  = int(os.environ["RANK_AB_SOURCE_ROWS"])
ROWS         = int(os.environ["RANK_AB_ROWS"])
if ROWS > SOURCE_ROWS:
    raise SystemExit(
        f"RANK_AB_ROWS ({ROWS:,}) exceeds the registered slice "
        f"({SOURCE_ROWS:,} rows)")
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
BASELINE_ID = os.environ["RANK_AB_BASELINE_ID"]
MODEL       = os.environ["MODEL_NAME"]
RUN_ID      = os.environ["RUN_ID"]

# Every path is derived from the artifact dir, the dataset key and the run id,
# so a smoke run (DATA_DIR=/tmp/..., RUN_ID=..., a different key) can exercise
# the whole campaign without touching the real corpus, the git-tracked registry
# or the real campaign sidecar.
ART           = CONFIG.data_dir
ARM_FILE      = f"{ART}/.arm-rank-ab"
SOURCE_PATH   = f"{ART}/rank_ab_{DATASET_KEY}.jsonl"
CORPUS_META   = f"{ART}/rank_ab_{DATASET_KEY}.meta.json"
# Arms train on a deterministic prefix of the registered slice, so the row
# budget is a knob without rebuilding or re-registering anything. At the full
# size the prefix *is* the slice.
CORPUS_PATH   = (SOURCE_PATH if ROWS == SOURCE_ROWS
                 else f"{ART}/rank_ab_{DATASET_KEY}_n{ROWS}.jsonl")
CAMPAIGN_PATH = f"{ART}/{RUN_ID}_campaign.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{RUN_ID}_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/RANK_AB_VERDICT.md"
PROBE_PATH    = "chess-trainer/docs/research/rank_probe.json"


def _arm_prefix(rank: int) -> str:
    return f"rk{rank}_"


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
# Phase 1: the shared corpus (pulled, never rebuilt)
# --------------------------------------------------------------------------- #
def _ensure_corpus() -> dict:
    """Materialise the registered slice locally and hard-check its size.

    Every arm trains on this exact file, so a short or partial pull would
    silently change the row budget mid-campaign. We refuse rather than train on
    whatever happens to be on disk.
    """
    if not (os.path.exists(SOURCE_PATH) and _count_rows(SOURCE_PATH) == SOURCE_ROWS):
        entry = dataset_registry.get_entry(DATASET_KEY)
        if not entry:
            raise SystemExit(
                f"Dataset {DATASET_KEY!r} is not in the registry; this campaign "
                "never builds a corpus blind."
            )
        print(f"[1/5] Pulling {DATASET_KEY} ({entry.get('rows'):,} rows) ...")
        if not dataset_registry.pull(DATASET_KEY, SOURCE_PATH, CORPUS_META):
            raise SystemExit(
                f"Could not pull {DATASET_KEY!r} from object storage.")
    have = _count_rows(SOURCE_PATH)
    if have != SOURCE_ROWS:
        raise SystemExit(
            f"{SOURCE_PATH} has {have:,} rows, expected {SOURCE_ROWS:,} "
            f"(RANK_AB_SOURCE_ROWS). Refusing to train arms on a partial pull.")

    if CORPUS_PATH != SOURCE_PATH and not (
            os.path.exists(CORPUS_PATH) and _count_rows(CORPUS_PATH) == ROWS):
        print(f"[1/5] Slicing the first {ROWS:,} rows -> {CORPUS_PATH}")
        tmp = CORPUS_PATH + ".tmp"
        with open(SOURCE_PATH) as src, open(tmp, "w") as dst:
            written = 0
            for line in src:
                if not line.strip():
                    continue
                dst.write(line)
                written += 1
                if written == ROWS:
                    break
        if written != ROWS:
            os.remove(tmp)
            raise SystemExit(f"only {written:,} of {ROWS:,} rows available")
        os.replace(tmp, CORPUS_PATH)

    rows = _count_rows(CORPUS_PATH)
    if rows != ROWS:
        raise SystemExit(
            f"{CORPUS_PATH} has {rows:,} rows, expected {ROWS:,} "
            f"(RANK_AB_ROWS). Refusing to train arms on a mismatched budget.")
    meta = _read_json(CORPUS_META) or {}
    print(f"[1/5] Corpus ready: {CORPUS_PATH} ({rows:,} rows of the "
          f"{SOURCE_ROWS:,}-row slice {DATASET_KEY})")
    return {"key": DATASET_KEY, "rows": rows, "source_rows": SOURCE_ROWS,
            "path": CORPUS_PATH,
            "params": meta.get("params") or (
                (dataset_registry.get_entry(DATASET_KEY) or {}).get("params"))}


# --------------------------------------------------------------------------- #
# Phase 2: train one arm, fresh from base
# --------------------------------------------------------------------------- #
# Provider training futures can block forever with the process still alive and
# healthy-looking -- observed mid-campaign: the child sat on step 761 for 12
# minutes, parent and child both in S state, nothing in the log. The remedy is
# always the same (kill it; the arm resumes from its last checkpoint), so the
# orchestrator does it itself rather than waiting to be nursed by hand across a
# ~24h run.
STALL_SECS = int(os.environ.get("RANK_AB_STALL_SECS", "900"))
MAX_STALL_RESTARTS = int(os.environ.get("RANK_AB_MAX_STALL_RESTARTS", "40"))


def _doc_mtime() -> float:
    try:
        return os.path.getmtime(f"{ART}/runs/{RUN_ID}.json")
    except OSError:
        return 0.0


def _run_watched(cmd: list[str], env: dict, label: str) -> int:
    """Run a child, restarting it if it stops reporting progress.

    Progress is the run doc's mtime, which the trainer touches every step. A
    child that has not advanced it for STALL_SECS is wedged on a provider
    future -- no timeout of its own will ever fire -- so it is killed and
    respawned; the arm picks up from its last checkpoint. Only genuinely
    stalled children are killed: the clock starts at spawn and resets on every
    observed write, so slow init and long checkpoint drains are safe.
    """
    for attempt in range(MAX_STALL_RESTARTS + 1):
        proc = subprocess.Popen(cmd, env=env)
        last_seen, last_change = _doc_mtime(), time.time()
        while True:
            try:
                return proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            mtime = _doc_mtime()
            if mtime != last_seen:
                last_seen, last_change = mtime, time.time()
                continue
            stalled_for = time.time() - last_change
            if stalled_for < STALL_SECS:
                continue
            if attempt >= MAX_STALL_RESTARTS:
                print(f"[stall] {label} wedged {stalled_for/60:.0f}m and the "
                      f"restart budget ({MAX_STALL_RESTARTS}) is spent; "
                      "leaving it alone.", flush=True)
                return proc.wait()
            print(f"[stall] {label} has not reported progress for "
                  f"{stalled_for/60:.0f}m -- killing and resuming from the "
                  f"last checkpoint (restart {attempt + 1}/"
                  f"{MAX_STALL_RESTARTS}).", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            _bump_stall_count()
            break  # respawn
    return 1


def _bump_stall_count() -> None:
    """Record stall restarts so the wall-clock numbers can be read honestly."""
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc["stall_restarts"] = int(doc.get("stall_restarts") or 0) + 1
    _write_json(CAMPAIGN_PATH, doc)


def _train_arm(rank: int, steps: int, step_offset: int, total_steps: int,
               rs: RunStatus) -> dict:
    prefix = _arm_prefix(rank)
    status_path = f"{ART}/{RUN_ID}_r{rank}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[2/5] Arm rank-{rank} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Fresh-workspace resume: the git-tracked registry is the durable record.
    for e in checkpoints.list_checkpoints(include_archived=True):
        tag = (e.get("metrics") or {}).get("rank_ab") or {}
        if tag.get("lora_rank") == rank and tag.get("dataset_key") == DATASET_KEY \
                and e.get("sampler_path"):
            print(f"[2/5] Arm rank-{rank} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}

    print(f"[2/5] Training arm rank-{rank} FRESH FROM {MODEL} "
          f"({steps:,} steps, batch {BATCH}, prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "LORA_RANK":        str(rank),
        "SFT_DATASET_PATH": CORPUS_PATH,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_MODES":        "terse,cot",  # the corpus carries the CoT blend
    })
    # A rank change cannot be a continuation -- the adapter shape differs, so
    # there is no parent to resume from. Strip every warm-start route so the
    # trainer can only take its fresh-from-base branch, no matter what the
    # launching shell or a previous arm left in the environment.
    for var in ("SFT_RESUME", "SFT_INIT_FROM", "RESUME_FROM_POINTER",
                "DATASET_PATH"):
        env.pop(var, None)

    rs.update(phase=f"train_rank{rank}", force=True)
    rc = _run_watched(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"],
        env, f"arm rank-{rank} trainer",
    )
    if rc != 0:
        raise SystemExit(f"arm rank-{rank} trainer exited with {rc}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm rank-{rank} trainer returned 0 but {status_path} is not "
            "marked done with a checkpoint; refusing to guess."
        )
    # Stamp the arm identity immediately: this is what lets a fresh workspace
    # (or a later phase after a reboot) recognise the arm without the status
    # file, and what records lora_rank structurally on the registry entry --
    # sft_train itself does not record the rank it trained at.
    checkpoints.merge_metrics(status["checkpoint_id"], {"rank_ab": {
        "lora_rank": rank, "dataset_key": DATASET_KEY, "rows": ROWS,
        "base_model": MODEL, "from_scratch": True, "batch": BATCH,
        "train_seconds": status.get("train_seconds_total"),
    }})
    return status


# --------------------------------------------------------------------------- #
# Phase 3: benches -- standard 50+50, and the shipped always-score policy
# --------------------------------------------------------------------------- #
def _bench(ckpt_id: str, sampler_path: str, *, argmax: bool) -> dict | None:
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
    print(f"  running {key} on {ckpt_id} ({games} games) ...")
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"{key} for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get(key)


# --------------------------------------------------------------------------- #
# Phase 4: verdict
# --------------------------------------------------------------------------- #
def _noise_threshold(n: int) -> float:
    """~2 SE band for the DIFFERENCE of two arms' rates, each over ``n``
    independent trials (games or scored moves; conservative p=0.5). Both
    arms are measured, so the one-arm band would be ~1.41x too tight
    (task #500 shared rule)."""
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(n)


def _scored_moves(arms: dict) -> int:
    """The smallest per-arm scored-move count, for a conservative threshold.

    Match score and blunder rate are averages over *moves*, not games -- a
    50-game bench scores a couple of thousand moves. Judging them against a
    per-game threshold (~0.14) would be so slack that no rank effect could
    ever clear it, which would manufacture a null result. Completion rate is
    genuinely per-game and keeps the per-game threshold.
    """
    counts = [v for r in RANKS
              if (v := _m(arms, r, "wide_bench_argmax", "scored_moves"))]
    return int(min(counts)) if counts else 0


def _arm_seconds(arms: dict, rank: int) -> float | None:
    """Wall-clock training seconds for an arm, however the arm was recovered.

    An arm trained in this process carries the trainer's own accumulated total;
    an arm recognised from the registry after a restart carries the copy
    stamped onto its checkpoint. Either way this is the *observed* per-rank
    throughput, which is worth more than the probe's forecast.
    """
    a = arms.get(rank) or {}
    for v in (a.get("train_seconds_total"), a.get("train_seconds")):
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    ckpt = a.get("checkpoint_id")
    if ckpt:
        tag = ((checkpoints.get_checkpoint(ckpt) or {}).get("metrics")
               or {}).get("rank_ab") or {}
        v = tag.get("train_seconds")
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def _m(arms: dict, rank: int, bench: str, key: str):
    b = (arms.get(rank) or {}).get(bench) or {}
    v = (b.get("greedy") or {}).get(key)
    return v if isinstance(v, (int, float)) else None


def _fmt(v, pct=True) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.3f}"


def _delta(a, b) -> str:
    if a is None or b is None:
        return "n/a"
    return f"{a - b:+.3f}"


# In-run bench points are tiny (8 greedy + 4 sampled games), so most metrics
# are quantised into uselessness: sampled completion can only take the values
# 0, .25, .5, .75, 1 and in practice sits on one of them for a whole campaign,
# while greedy match is scored over a handful of moves and stays at 0.00. Mean
# game length is the one signal with real resolution at this scale, and it is
# an accepted strength proxy here (how long the model survives before an
# illegal move ends the game). Try the metrics in order and use the first that
# actually moves; a metric that never varies cannot show a plateau.
_TREND_METRICS: list[tuple[str, str, str]] = [
    ("sampled", "completion_rate", "sampled completion"),
    ("greedy", "avg_game_plies", "greedy game length (plies)"),
    ("sampled", "avg_game_plies", "sampled game length (plies)"),
    ("greedy", "match_score", "greedy match"),
]


def _arm_trends(steps_per_arm: int) -> tuple[dict[int, list[float]], str]:
    """Per-arm in-run strength trajectory, bucketed out of the shared doc.

    All arms report into one campaign run doc with campaign-absolute steps, so
    arm *i* owns steps [i*steps_per_arm, (i+1)*steps_per_arm]. Returns the
    per-arm series and the name of the metric they are drawn from.
    """
    from chess_trainer.run_status import load_bench
    rows = [r for r in load_bench(RUN_ID)
            if isinstance(r.get("step"), (int, float))]

    def _series(block: str, key: str) -> dict[int, list[float]]:
        out: dict[int, list[float]] = {r: [] for r in RANKS}
        for row in rows:
            v = (row.get(block) or {}).get(key)
            if not isinstance(v, (int, float)):
                continue
            idx = min(int(row["step"]) // max(steps_per_arm, 1), len(RANKS) - 1)
            out[RANKS[idx]].append(float(v))
        return out

    fallback: dict[int, list[float]] = {r: [] for r in RANKS}
    label = _TREND_METRICS[0][2]
    for block, key, name in _TREND_METRICS:
        cand = _series(block, key)
        flat = [v for s in cand.values() for v in s]
        if not flat:
            continue
        if not any(s for s in fallback.values()):
            fallback, label = cand, name
        if max(flat) > min(flat):          # the metric actually moves
            return cand, name
    return fallback, label


def _plateaued(series: list[float]) -> bool:
    """True only when the arm demonstrably stopped improving.

    Requires three or more points, *actual movement* in the series, and a last
    point below the arm's own high-water mark. A flat or all-zero series is
    NOT a plateau -- it is an absence of signal, and it must not be allowed to
    license the claim that the arm ran out of capacity.
    """
    if len(series) < 3 or max(series) <= min(series):
        return False
    return series[-1] < max(series)


def _rank_ordering(arms: dict, thr: float) -> tuple[str, str]:
    """Whether the primary metric is actually ordered by adapter rank.

    A single interior arm beating the control is not a capacity result. If
    adapter capacity were the binding constraint, spending *more* adapter
    could not produce a worse model -- so the sweep only supports "rank buys
    capacity" when the best arm is also the biggest one. Returns one of:

    ``monotone``      the highest rank is also the best arm;
    ``interior-peak`` a middle rank peaks, top rank within noise of control;
    ``inverted``      the top rank is worse than the control beyond noise;
    ``insufficient``  fewer than three arms scored, so ordering says nothing.

    Delegates to the shared primitive (task #456); adapter capacity is a
    treatment that cannot hurt, so both non-monotone shapes veto the win.
    """
    return verdict_fallback.ordering_along_axis(
        [(r, _m(arms, r, "wide_bench_argmax", "match_score"))
         for r in sorted(RANKS)],
        CONTROL, thr, label="rank")


def _ladder_elo(v) -> float | None:
    """Point estimate out of a ladder entry (full rating block or bare number)."""
    return verdict_fallback.rating_point(v)


def _ladder_check(ladder: dict, winner: int | None) -> tuple[str, str]:
    """Does the independent ladder rating back the bench winner?

    The wide bench and the Elo ladder measure the same shipped policy by
    different means -- move agreement against Stockfish's choice versus game
    results against a rung of opponents. When they disagree about which arm is
    strongest, the spread between arms is measurement noise, and a win on
    either one alone must not be reported as a capacity finding. Delegates to
    the shared primitive (task #456).
    """
    return verdict_fallback.independent_check(ladder or {}, winner, CONTROL,
                                              label="rank")


def _write_verdict(arms: dict, corpus: dict, probe: dict | None,
                   ladder: dict, trends: dict[int, list[float]] | None = None,
                   trend_metric: str = "sampled completion") -> tuple[str, dict]:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    moves = _scored_moves(arms)
    thr = _noise_threshold(moves) if moves else _noise_threshold(games)
    thr_game = _noise_threshold(games)
    ranked = sorted(RANKS, key=lambda r: (_m(arms, r, "wide_bench_argmax",
                                             "match_score") or -1),
                    reverse=True)
    best = ranked[0]
    ctl_score = _m(arms, CONTROL, "wide_bench_argmax", "match_score")

    def gain(r: int):
        s = _m(arms, r, "wide_bench_argmax", "match_score")
        return None if (s is None or ctl_score is None) else s - ctl_score

    def guard_ok(r: int) -> bool:
        # Secondary guard: the shipped policy must still finish its games and
        # must not blunder more than the control beyond noise.
        comp = _m(arms, r, "wide_bench_argmax", "completion_rate")
        ctl_comp = _m(arms, CONTROL, "wide_bench_argmax", "completion_rate")
        if comp is None or ctl_comp is None:
            return False
        if comp < ctl_comp - thr_game:   # per-game rate -> per-game threshold
            return False
        bl = _m(arms, r, "wide_bench_argmax", "blunder_rate")
        ctl_bl = _m(arms, CONTROL, "wide_bench_argmax", "blunder_rate")
        if bl is not None and ctl_bl is not None and bl > ctl_bl + thr:
            return False
        return True

    winner, notes = verdict_fallback.pick_guarded_winner(
        [r for r in ranked if r != CONTROL], gain, guard_ok, thr)

    won = winner is not None
    # Ordering check. One arm clearing the noise bar only means "rank buys
    # capacity" if strength is ordered by rank; a peak at an interior rank
    # (or a top rank below the control) is the signature of run-to-run
    # variance, not of an adapter budget being relaxed.
    ordering, ordering_detail = _rank_ordering(arms, thr)
    non_monotone = won and ordering in ("inverted", "interior-peak")
    # Second, independent check: the ladder plays the same policy for real.
    ladder_verdict, ladder_note = _ladder_check(ladder, winner)
    contradicted = won and ladder_verdict == "contradicts"
    rank_matters = won and not non_monotone and not contradicted
    # Power check. A rank sweep can only speak to *saturation* if the control
    # actually saturated. If the control's in-run strength was still climbing
    # when its row budget ran out, "no rank effect" means "no rank effect yet",
    # which is not evidence that adapter capacity is not the wall.
    trends = trends or {}
    control_plateaued = _plateaued(trends.get(CONTROL) or [])
    underpowered = (not won) and not control_plateaued
    # The pilot's premise: does rank explain the flattening, or does it not?
    if non_monotone:
        implication = (
            f"**Non-monotone -- the gain does not track rank.** Rank {winner} "
            f"beats the rank-{CONTROL} control on the shipped policy by "
            f"{gain(winner):+.3f} match score (threshold +{thr:.3f}), but the "
            f"sweep is not ordered by rank: {ordering_detail}. If a rank-"
            f"{CONTROL} adapter were the binding constraint, spending "
            f"{max(RANKS) // CONTROL}x that adapter budget could not have "
            f"produced a *worse* model. A single interior arm clearing the "
            f"bar is therefore much better explained by run-to-run variation "
            f"-- each arm is one draw: one initialisation, one data order, one "
            f"bench -- than by adaptation capacity. Read practically: at this "
            f"row budget the variance *between runs* is larger than the "
            f"within-run noise bar the arms are judged against, so no "
            f"single-seed rank comparison at this size can carry the "
            f"conclusion."
            + (f" The independent ladder rating says the same thing: "
               f"{ladder_note} -- the two measurements do not even agree on "
               f"which arm is strongest." if contradicted else
               (f" ({ladder_note.capitalize()}.)" if ladder_note else ""))
            + f"\n\n"
            f"For the **capacity pilot**, this lands much closer to the flat "
            f"result than to the positive one: nothing here demonstrates "
            f"adapter capacity binding at {corpus['rows']:,} rows, so the "
            f"pilot's premise -- that **base** capacity is the wall -- is "
            f"still the surviving explanation. It survives on weaker evidence "
            f"than a clean flat sweep would have given. And the pilot must "
            f"still design around the confound this campaign *did* establish "
            f"firmly: the provider's LoRA-rank ceiling falls as the base "
            f"grows, so a bigger-base arm is forced onto a smaller adapter. "
            f"Rate the pilot against this campaign's rank-64 arm, which "
            f"subtracts that difference out, rather than against the "
            f"rank-128 lineage leader.")
        knob = (
            "**No -- not on this evidence.** A win that does not order by rank "
            "is not a capacity finding, so rank does not become a standing "
            f"knob. Keep the existing rank-{max(RANKS)} default: it is the "
            "provider ceiling for this base, so it is also the safe choice, "
            "and it costs nothing extra (training is billed per token). The "
            "one durable practice this campaign does justify is recording a "
            "base's rank cap before costing it, because that cap moves with "
            "base size. Settling rank itself needs several seeds per rank so "
            "between-run variance can be separated from the rank axis; at one "
            "seed per arm it cannot be.")
    elif contradicted:
        implication = (
            f"**Not corroborated -- the two measurements disagree.** Rank "
            f"{winner} beats the rank-{CONTROL} control on the shipped-policy "
            f"bench by {gain(winner):+.3f} match score (threshold "
            f"+{thr:.3f}), and the sweep is ordered by rank, but the Elo "
            f"ladder does not reproduce it: {ladder_note}. The bench and the "
            f"ladder play the *same* policy and differ only in how they score "
            f"it, so a gain that appears on one and reverses on the other is "
            f"a property of the measurement, not of the adapter. Treat the "
            f"rank axis as unresolved at this row budget rather than as a "
            f"capacity finding, and do not re-price the capacity pilot on "
            f"it. The pilot's premise -- that **base** capacity is the wall "
            f"-- is untouched by this campaign, while the confound the "
            f"campaign did establish stands: the provider's rank ceiling "
            f"falls as the base grows, so a bigger-base arm is forced onto a "
            f"smaller adapter.")
        knob = (
            "**Not yet.** A bench win that the ladder reverses is not enough "
            f"to make rank a standing knob. Keep the rank-{max(RANKS)} "
            "default (the provider ceiling for this base, and free in dollars "
            "since training is billed per token), keep recording a base's "
            "rank cap before costing it, and re-run the sweep with several "
            "seeds per rank if the question is worth settling.")
    elif rank_matters:
        implication = (
            f"**Rank moves strength.** Rank {winner} beats the rank-{CONTROL} "
            f"control on the shipped policy by {gain(winner):+.3f} match score "
            f"(threshold +{thr:.3f}) at matched data. Adaptation capacity is a "
            "binding constraint at this data volume, so the flattening of the "
            "SFT scaling curve is at least partly an adapter effect and not "
            "purely a base-capacity effect. This **re-prices the capacity "
            "pilot**: every large base in the catalog caps LoRA rank at 64 or "
            "32, *below* the 128 this lineage already trains at, so a "
            "bigger-base arm would buy more base parameters while spending "
            "less adaptation capacity -- the two move in opposite directions "
            "and the pilot cannot be read as a clean capacity test. The pilot "
            "should either be re-scoped to a base that allows rank 128 (the "
            "catalog offers Qwen3.5-9B, Qwen3.5-9B-Base and Qwen3.6-27B) or "
            "run against this campaign's rank-64 arm rather than against the "
            "rank-128 lineage leader.")
        knob = ("**Yes -- rank is now a first-class knob.** Future runs should "
                f"train at rank {winner}"
                + (" (the provider ceiling for this base, so there is no "
                   "headroom left to buy)"
                   if winner >= max(RANKS) else
                   f", and rank {max(RANKS)} is worth a further look since "
                   f"the ceiling for this base is {max(RANKS)}")
                + ", and any provider/base change must be checked against its "
                  "rank cap before it is costed.")
    elif underpowered:
        implication = (
            f"**Inconclusive -- the control was never shown to saturate.** No "
            f"arm beats the rank-{CONTROL} control beyond noise (+{thr:.3f}), "
            f"but nothing in the run demonstrates that the control had "
            f"finished learning when its {corpus['rows']:,}-row budget ran out "
            "(see the trajectory table: it either never plateaued or produced "
            "no usable in-run signal). A rank sweep can only speak to "
            "*saturation* "
            "if the smallest adapter actually saturated; a rank-32 adapter "
            "that still had room to learn cannot demonstrate that rank-128 "
            "would not have had room too. Read this as **'no rank effect "
            "yet'**, not as evidence that adapter capacity is not the wall. "
            "The result therefore does **not** settle the capacity pilot's "
            "premise either way. What it does establish is unaffected by "
            "power: the provider's rank ceiling falls as the base grows, so a "
            "bigger-base arm is forced onto a smaller adapter (see below), and "
            "that confound has to be designed out of the pilot regardless of "
            "how this campaign came out. To settle the rank question, re-run "
            "these arms at a row budget large enough that the rank-32 control "
            "plateaus.")
        knob = ("**Not yet.** The experiment did not reach the regime where "
                "rank could bind, so it neither promotes nor retires rank as "
                f"a knob. The existing rank-128 default stands (it is the "
                "provider ceiling for this base, so it is also the safe "
                "choice), and the rank cap of any new base must still be "
                "recorded before that base is costed.")
    else:
        implication = (
            f"**Rank is flat at matched data.** No arm beats the rank-"
            f"{CONTROL} control on the shipped policy beyond noise "
            f"(+{thr:.3f}) at {corpus['rows']:,} rows, and the control had "
            "stopped climbing by the end of its budget, so the comparison was "
            "made in the regime where adapter capacity could have bound. "
            "Adapter capacity is therefore *not* what the added data has been "
            "running into, and the capacity pilot's premise -- that **base** "
            "capacity is the wall -- is the surviving explanation. The pilot "
            "is worth running, and its result becomes much easier to "
            "interpret: a bigger base that does not improve cannot be "
            "dismissed as an adapter-budget artifact. One caveat the pilot "
            "must still carry: every large base caps rank at 64 or 32, so the "
            "bigger-base arm trains a smaller adapter than the 8B lineage -- "
            "this campaign's rank-64 arm is the control that subtracts that "
            "difference out.")
        knob = ("**No.** Rank did not move strength at this data volume, so "
                f"the existing rank-128 default stands and rank is not worth "
                "sweeping on future runs. Revisit only if the row budget grows "
                "by an order of magnitude, since capacity saturation is a "
                "function of data volume, not of rank alone.")

    lines: list[str] = []
    lines.append("# Is the capacity wall adapter rank, or model size?\n")
    lines.append(f"*Task #438 -- generated "
                 f"{time.strftime('%Y-%m-%d', time.gmtime())}.*\n")
    lines.append("## Verdict\n")
    lines.append(implication + "\n")
    lines.append("**Does rank become a standing knob for future runs?** " + knob + "\n")

    lines.append("## What was run\n")
    lines.append(
        f"Three arms, **fresh from `{MODEL}`** (a rank change cannot be a "
        f"continuation -- the adapter shape differs), on the **same "
        f"{corpus['rows']:,}-row corpus** (`{corpus['key']}`: the settled "
        f"production recipe -- 30% pre-blend Syzygy endgame, the standard ~8% "
        f"CoT blend, general rows past every prior lineage default), with an "
        f"identical recipe (batch {BATCH}, 1 epoch, same LR, same shuffle "
        f"seed). **Rank is the only variable.**\n")
    lines.append(
        f"Primary axis is the **shipped policy** -- always-score argmax-legal "
        f"on every ply, which is what the app plays -- over {games} games vs "
        f"Stockfish skill 0. Match score and blunder rate are per-*move* "
        f"averages over {moves:,} scored moves, so their noise threshold is "
        f"{thr:+.3f}; completion rate is per-game, threshold {thr_game:+.3f}.\n")

    lines.append("## Results\n")
    lines.append("| arm | shipped match | vs control | shipped completion | "
                 "blunder | severe | greedy match | greedy completion |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in RANKS:
        tag = " (control)" if r == CONTROL else ""
        lines.append(
            f"| rank {r}{tag} "
            f"| {_fmt(_m(arms, r, 'wide_bench_argmax', 'match_score'), False)} "
            f"| {_delta(_m(arms, r, 'wide_bench_argmax', 'match_score'), ctl_score)} "
            f"| {_fmt(_m(arms, r, 'wide_bench_argmax', 'completion_rate'))} "
            f"| {_fmt(_m(arms, r, 'wide_bench_argmax', 'blunder_rate'))} "
            f"| {_fmt(_m(arms, r, 'wide_bench_argmax', 'severe_blunder_rate'))} "
            f"| {_fmt(_m(arms, r, 'wide_bench', 'match_score'), False)} "
            f"| {_fmt(_m(arms, r, 'wide_bench', 'completion_rate'))} |")
    lines.append("")
    if any(trends.get(r) for r in RANKS):
        lines.append(f"### In-run strength trajectory -- {trend_metric} "
                     "(8+4-game points; read the shape, not the dots)\n")
        lines.append(f"| arm | {trend_metric} by bench point | "
                     "demonstrably plateaued? |")
        lines.append("|---:|:---|:---|")
        for r in RANKS:
            series = trends.get(r) or []
            fmt = "{:.0%}".format if max(series or [0]) <= 1 else "{:.0f}".format
            shown = " -> ".join(fmt(x) for x in series) or "n/a"
            if _plateaued(series):
                state = "yes"
            elif len(series) < 3:
                state = "**no** -- too few points"
            elif max(series) <= min(series):
                state = "**no** -- flat series, no signal"
            else:
                state = "**no** -- still at its high-water mark"
            lines.append(f"| rank {r} | {shown} | {state} |")
        lines.append("")
    if ladder:
        def _elo_cell(v) -> tuple[str, float | None]:
            if isinstance(v, dict):
                n = v.get("elo")
                return (str(v.get("display") or n or "n/a"),
                        n if isinstance(n, (int, float)) else None)
            return (str(v), v if isinstance(v, (int, float)) else None)

        ctl_elo = _elo_cell(ladder.get(CONTROL))[1] if CONTROL in ladder else None
        lines.append("### Ladder (shipped policy, mate + draw guards)\n")
        lines.append("| arm | Elo | vs control |")
        lines.append("|---:|---:|---:|")
        for r, elo in sorted(ladder.items()):
            cell, num = _elo_cell(elo)
            tag = " (control)" if r == CONTROL else ""
            if num is None or ctl_elo is None or r == CONTROL:
                delta = "--"
            else:
                delta = f"{num - ctl_elo:+.0f}"
            lines.append(f"| rank {r}{tag} | {cell} | {delta} |")
        lines.append(
            "\nEvery arm here is a 250k-row from-scratch run, so these are "
            "weak-engine ratings well below the lineage leader; what matters "
            "is the *spread between them*. Overlapping confidence intervals "
            "mean the ladder cannot separate the arms either.\n")
    lines.append(f"Context (not an arm): the lineage leader `{BASELINE_ID}` is a "
                 f"rank-128 checkpoint trained by *continuation* over many more "
                 f"rows than any arm here, so it is not comparable to these "
                 f"from-scratch arms and is listed only for orientation.\n")
    if notes:
        lines.append("Verdict-rule notes:\n")
        for n in notes:
            lines.append(f"* {n}")
        lines.append("")

    lines.append("## Capability and price (step 1, recorded before spending)\n")
    obs = {r: _arm_seconds(arms, r) for r in RANKS}
    if any(obs.values()):
        lines.append("### Observed throughput per rank (from the arms "
                     "themselves, not the probe)\n")
        lines.append("| arm | train wall clock | examples/hour |")
        lines.append("|---:|---:|---:|")
        for r in RANKS:
            s = obs.get(r)
            if s:
                lines.append(f"| rank {r} | {s / 3600:.1f} h "
                             f"| {int(corpus['rows'] / s * 3600):,} |")
            else:
                lines.append(f"| rank {r} | n/a | n/a |")
        rates = [corpus["rows"] / s * 3600 for s in obs.values() if s]
        note = ("\nThese are measured on the same corpus at the trainer's real "
                "pipeline depth, under whatever contention the account "
                "actually saw.")
        if len(rates) > 1 and max(rates) > 2 * min(rates):
            note += (
                " **They are not a clean per-rank throughput measurement.** "
                "The spread here is far wider than the probe's (below), and "
                "the campaign was interrupted and resumed several times, so "
                "any arm that straddled a restart carries that dead time in "
                "its wall clock. Rank does not plausibly change throughput by "
                "this much. Budget from the probe's per-rank figures and read "
                "these only as an upper bound on real elapsed time.")
        lines.append(note + "\n")
    if probe:
        from chess_trainer import rank_probe
        lines.append(rank_probe.markdown(probe))
        lines.append(
            "Two things to read off that table. **Rank is free in dollars** -- "
            "training is billed per token and token count does not depend on "
            "rank, so the arms cost the same and differ only in wall clock. "
            "And **the rank ceiling falls as the base grows**: the 8B allows "
            "128, every large base allows 64 or 32. Buying a bigger base on "
            "this provider means buying a smaller adapter.\n")
    else:
        lines.append(f"_No probe report at `{PROBE_PATH}`._\n")

    lines.append("## Scope\n")
    lines.append(
        "* No arm is promoted to serving default; promotion stays an explicit "
        "step gated on the ladder.\n"
        "* Full-parameter training is out of scope (that lane produces "
        "non-tunable outputs and lives elsewhere).\n"
        "* The base model, the corpus and every recipe knob other than rank "
        "were held fixed.\n")

    verdict_tables.write(VERDICT_PATH, "\n".join(lines))
    outcome = ("rank matters" if rank_matters else
               ("NON-MONOTONE -- gain does not track rank" if non_monotone else
                ("NOT CORROBORATED -- ladder reverses the bench win"
                 if contradicted else
                 ("INCONCLUSIVE -- control never saturated" if underpowered
                  else "rank flat at matched data"))))
    summary = f"rank {best} best on the shipped policy; {outcome}"
    return summary, {
        "winner": winner, "best": best, "control": CONTROL,
        "noise_threshold": round(thr, 4),
        "noise_threshold_per_game": round(thr_game, 4),
        "scored_moves": moves,
        "rank_matters": rank_matters,
        "ordering": ordering,
        "ordering_detail": ordering_detail,
        "non_monotone": non_monotone,
        "ladder_verdict": ladder_verdict,
        "ladder_note": ladder_note,
        "ladder_contradicts": contradicted,
        "underpowered": underpowered,
        "control_plateaued": control_plateaued,
        "trends": {str(r): trends.get(r) or [] for r in RANKS},
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        return

    steps_per_arm = (ROWS + BATCH - 1) // BATCH
    total_steps = steps_per_arm * len(RANKS)
    print(f"RANK A/B  arms={RANKS} (control rank {CONTROL})  "
          f"rows={ROWS:,}  steps/arm={steps_per_arm:,}  base={MODEL}")

    _update_campaign(state="in_progress", ranks=RANKS, control=CONTROL,
                     dataset_key=DATASET_KEY, rows=ROWS, base_model=MODEL)
    # bench_every must be set on the doc the *orchestrator* creates: RunStatus
    # only fills identity fields when they are absent, so a campaign doc opened
    # without it pins bench_every=0 and the trainer's own value is ignored --
    # the run then produces no in-flight bench trend at all.
    rs = RunStatus(RUN_ID, kind="sft", total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        corpus = _ensure_corpus()

        arms: dict[int, dict] = {}
        for idx, rank in enumerate(RANKS):
            arms[rank] = _train_arm(rank, steps_per_arm,
                                    idx * steps_per_arm, total_steps, rs)

        rs.update(phase="bench", force=True)
        for rank in RANKS:
            a = arms[rank]
            print(f"[3/5] Benching arm rank-{rank} ({a['checkpoint_id']}) ...")
            a["wide_bench"] = _bench(a["checkpoint_id"], a["sampler_path"],
                                     argmax=False)
            a["wide_bench_argmax"] = _bench(a["checkpoint_id"],
                                            a["sampler_path"], argmax=True)
            wb = a["wide_bench_argmax"] or {}
            checkpoints.merge_metrics(a["checkpoint_id"], {"rank_ab": {
                "lora_rank": rank, "dataset_key": DATASET_KEY, "rows": ROWS,
                "base_model": MODEL, "from_scratch": True, "batch": BATCH,
                "control": rank == CONTROL,
            }})
            checkpoints.annotate_checkpoint(
                a["checkpoint_id"],
                label=(f"Rank A/B arm rank-{rank} ({ROWS // 1000}k rows from "
                       f"scratch on {MODEL}, {DATASET_KEY}) shipped match "
                       f"{((wb.get('greedy') or {}).get('match_score'))}"))

        # Ladder ratings are produced by the "Elo Ladder" workflow (one
        # checkpoint per arming, ~40-60 min each); pick up whatever has landed.
        # Keep the whole rating block (elo + confidence interval + display
        # string), not just the point estimate: with arms this close, the
        # interval is the part of the answer that matters.
        ladder: dict[int, dict | float] = {}
        for rank in RANKS:
            e = checkpoints.get_checkpoint(arms[rank]["checkpoint_id"]) or {}
            el = ((e.get("metrics") or {}).get("elo_ladder") or {}).get("elo")
            if isinstance(el, dict) and isinstance(el.get("elo"), (int, float)):
                ladder[rank] = el
            elif isinstance(el, (int, float)):
                ladder[rank] = el

        rs.update(phase="verdict", force=True)
        probe = _read_json(PROBE_PATH)
        trends, trend_metric = _arm_trends(steps_per_arm)
        summary, decision = _write_verdict(arms, corpus, probe, ladder,
                                           trends, trend_metric)

        _write_json(RESULTS_PATH, {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_model": MODEL, "corpus": corpus, "control": CONTROL,
            "baseline_id": BASELINE_ID,
            "arms": {str(r): {k: v for k, v in arms[r].items()
                              if k in ("checkpoint_id", "sampler_path",
                                       "wide_bench", "wide_bench_argmax")}
                     for r in RANKS},
            "ladder": {str(k): v for k, v in ladder.items()},
            "decision": decision,
        })
        _update_campaign(state="done", summary=summary,
                         checkpoints={str(r): arms[r]["checkpoint_id"]
                                      for r in RANKS})
        rs.finish(note=f"rank A/B complete: {summary}")
        print(f"\nCampaign complete: {summary}")
        print(f"Verdict: {VERDICT_PATH}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
