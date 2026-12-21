"""
cot_ab_run.py -- fixed-budget A/B: does a CoT slice make the TERSE engine stronger?
-----------------------------------------------------------------------------------

Task #242. All three mix-frontier checkpoints score ~0.43-0.47 sampled match on
the 50-game wide bench vs the shipped engine's 0.11 -- but the mix lineage also
saw MORE terse rows, so the lift can't be attributed to the CoT slice. This
campaign runs the controlled experiment:

    At a FIXED data budget and identical hyperparameters, warm-started from the
    SAME parent (``scale30m_sft``), does replacing ~7.7% of terse rows with
    grounded frontier CoT rows improve TERSE strength?

Design:

* **Arm A (terse control, ``abt_``):** TOTAL_ROWS fresh terse tail rows.
* **Arm B (mix, ``abm_``):** the FIRST ``TOTAL_ROWS - cot_rows`` of the *same*
  terse rows + the full registry CoT slice (default
  ``mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000``, 12,273 rows -- the
  best-evidenced gpt slice under the strictest cp15 gate). So B differs from A
  in exactly one way: its last 12,273 terse rows are swapped for CoT rows.
* **Same everything else:** parent state, LoRA rank 128, batch 128, default LR,
  1 epoch, same shuffle seed. Arms train serially (one training run at a time).
* **Judged on the terse interface:** each arm gets the standard 50+50 wide
  bench (completion, match score, blunder rate). Verdict compares B vs A.

Terse rows are cache tail ``[GENERAL_OFFSET_ROWS, +TOTAL_ROWS)`` -- default
offset 24,880,000 = rows consumed by every prior lineage (10M, 30M, mixed,
mix_deep, mixf, mixf2, mixf3 ended at 24.7M+180k) -- disjoint by the cache's
append-only dedup-by-FEN construction.

Launch (arm-file guarded workflow "CoT AB Run")::

    touch chess-trainer/artifacts/.arm-cot-ab
    # then restart the workflow

Env (all defaulted):
  COT_AB_TOTAL_ROWS      160000     fixed per-arm row budget
  COT_AB_COT_KEY         mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000
  COT_AB_SYN_SOURCE_KEY  mixed_cot_d12_k3_mp40_s5000   synthetic slice source
  GENERAL_OFFSET_ROWS    24880000   cache rows consumed by all prior runs
  RESUME_FROM_POINTER    scale30m_sft
  LORA_RANK              128        must match the lineage
  PUBLIC_MIN_DEPTH       20         must match the cache key
  WIDE_BENCH_GAMES       50         per-arm final gate
  SFT_BATCH_SIZE         128
  SFT_BENCH_EVERY        500
  RUN_ID                 cot_ab
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "COT_AB_TOTAL_ROWS":    "160000",
    "COT_AB_COT_KEY":       "mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000",
    "COT_AB_SYN_SOURCE_KEY": "mixed_cot_d12_k3_mp40_s5000",
    "GENERAL_OFFSET_ROWS":  "24880000",
    "RESUME_FROM_POINTER":  "scale30m_sft",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "cot_ab",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: per-arm prefixes are
# passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

ART        = "chess-trainer/artifacts"
ARM_FILE   = f"{ART}/.arm-cot-ab"
TOTAL      = int(os.environ["COT_AB_TOTAL_ROWS"])
COT_KEY    = os.environ["COT_AB_COT_KEY"]
SYN_SRC_KEY = os.environ["COT_AB_SYN_SOURCE_KEY"]
GEN_OFFSET = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH  = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
BATCH      = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID     = os.environ["RUN_ID"]

CAMPAIGN_PATH = f"{ART}/cot_ab_campaign.json"
COT_SLICE_OUT = f"{ART}/cot_ab_cot_slice.jsonl"
SYN_SRC_OUT   = f"{ART}/cot_ab_syn_source.jsonl"
SYN_SLICE_OUT = f"{ART}/cot_ab_syn_slice.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/cot_ab_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/COT_AB_VERDICT.md"

# Step-0 reference checkpoints for the verdict (wide_bench annotations).
STEP0_MIX_SFT = "mix_sft-35d76d5f"

# Optional third arm (task #263: human-commentary slice). Setting
# COT_AB_THIRD_KEY to a dataset-registry key adds one more arm that swaps the
# SAME leading terse rows for that slice; already-finished arms are resumed
# from the checkpoint registry / prior results doc, so re-arming the campaign
# only trains and benches the new arm.
THIRD_ARM = os.environ.get("COT_AB_THIRD_ARM", "commentary")
THIRD_KEY = os.environ.get("COT_AB_THIRD_KEY", "")

ARMS = [
    # (arm name, pointer prefix, corpus path)
    ("terse", "abt_", f"{ART}/cot_ab_terse_dataset.jsonl"),
    ("mix",   "abm_", f"{ART}/cot_ab_mix_dataset.jsonl"),
    # Task #262 third arm: identical corpus geometry to "mix" but the CoT
    # slice is drawn from the free synthetic synthesize_reasoning pipeline
    # instead of the paid gpt frontier slice.
    ("syn",   "abs_", f"{ART}/cot_ab_syn_dataset.jsonl"),
]
# Which registry slice each non-terse arm swaps in.
ARM_SLICE_KEYS = {"mix": COT_KEY}
if THIRD_KEY:
    ARMS.append((THIRD_ARM, f"ab{THIRD_ARM[0]}_",
                 f"{ART}/cot_ab_{THIRD_ARM}_dataset.jsonl"))
    ARM_SLICE_KEYS[THIRD_ARM] = THIRD_KEY

# Task #310: further fixed-budget arms beyond the third, as a comma list of
# "name=slice_key[=pointer_prefix]". The explicit prefix exists because the
# default ab<initial>_ collides once two arm names share a first letter
# (v2commentary and v3commentary both start with 'v'), and a shared prefix
# would silently resume the new arm from the OLD arm's final weights.
for _spec in filter(None, os.environ.get("COT_AB_EXTRA_ARMS", "").split(",")):
    _parts = _spec.split("=")
    if len(_parts) not in (2, 3):
        raise SystemExit(f"Bad COT_AB_EXTRA_ARMS entry {_spec!r} "
                         "(want name=key[=prefix]).")
    _name, _key = _parts[0], _parts[1]
    _prefix = _parts[2] if len(_parts) == 3 else f"ab{_name[0]}_"
    if any(_name == n for n, _, _ in ARMS):
        raise SystemExit(f"Duplicate arm name {_name!r} in COT_AB_EXTRA_ARMS.")
    if any(_prefix == p for _, p, _ in ARMS):
        raise SystemExit(
            f"Arm {_name!r} prefix {_prefix!r} collides with an existing arm; "
            "pass an explicit prefix (name=key=prefix).")
    ARMS.append((_name, _prefix, f"{ART}/cot_ab_{_name}_dataset.jsonl"))
    ARM_SLICE_KEYS[_name] = _key

# Task #324 dose A/B: arms named dose<pct> (e.g. dose16, dose24) are compared
# against the SAME-slice-family control arm below (default: the validated ~8%
# v3-commentary arm) to decide whether a bigger commentary share helps.
DOSE_CONTROL_ARM = os.environ.get("COT_AB_DOSE_CONTROL", "v3commentary")
DOSE_ARMS = [n for n, _, _ in ARMS if n.startswith("dose")]

from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import verdict_fallback
from chess_trainer import verdict_tables
from chess_trainer.config import Config
from chess_trainer.run_status import RunStatus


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
# Phase 1: seed both arms' state pointers from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _, prefix, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[1/4] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/4] Seeded {name} from {RESUME_FROM}: {src}")
    return src

def _slice_path(key: str) -> str:
    # Legacy filename for the original mix slice (matches the first campaign).
    if key == COT_KEY:
        return COT_SLICE_OUT
    return f"{ART}/cot_ab_slice_{key}.jsonl"
_SUB_KEY_RE = __import__("re").compile(r"^(?P<src>.+)_sub(?P<n>\d+)_seed(?P<seed>\d+)$")


def _pull_cot_slice(key: str) -> tuple[str, int]:
    out = _slice_path(key)
    if os.path.exists(out):
        return out, _count_rows(out)
    meta = out.replace(".jsonl", ".meta.json")
    dataset_registry.pull(key, out, meta)
    if not os.path.exists(out):
        # Deterministic subsample keys (<src>_sub<n>_seed<s>) are rebuildable
        # exactly from their registry source; anything else must exist as-is.
        m = _SUB_KEY_RE.match(key)
        if not m:
            raise SystemExit(
                f"CoT slice {key!r} could not be pulled from the dataset "
                "registry; refusing to regenerate (the A/B needs the exact slice)."
            )
        _build_subsample_slice(m.group("src"), int(m.group("n")),
                               int(m.group("seed")), key, out, meta)
    return out, _count_rows(out)


def _build_subsample_slice(src_key: str, n_rows: int, seed: int,
                           key: str, out: str, meta: str) -> None:
    """Seed-deterministic, order-preserving subsample of a registry slice,
    pushed under its own key so every workspace pulls identical bytes
    (same construction as the syn/commentary sub-slices)."""
    src_path, src_rows = _pull_cot_slice(src_key)
    if src_rows < n_rows:
        raise SystemExit(
            f"Subsample source {src_key} has {src_rows:,} rows < {n_rows:,}.")
    src: list[str] = []
    with open(src_path) as f:
        for line in f:
            line = line.strip()
            if line:
                src.append(line)
    idx = sorted(random.Random(seed).sample(range(len(src)), n_rows))
    rows = [src[i] for i in idx]
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, out)
    with open(meta, "w") as f:
        json.dump({"rows": n_rows, "source_key": src_key, "seed": seed}, f)
    dataset_registry.push(key, out, meta, rows=n_rows, exhausted=False,
                          params={"source_key": src_key, "seed": seed,
                                  "order": "source order preserved"})
    print(f"  built subsample slice {key}: {n_rows:,}/{len(src):,} rows of "
          f"{src_key} (seed-{seed} sample) -> {out}")


def _build_syn_slice(n_rows: int) -> tuple[str, int]:
    """Deterministic n_rows subsample of the synthetic templated CoT slice.

    Registry-keyed so a re-run (or another workspace) pulls the exact same
    slice instead of re-sampling. Returns (registry_key, rows).
    """
    syn_key = f"{SYN_SRC_KEY}_sub{n_rows}_seed0"
    meta = SYN_SLICE_OUT.replace(".jsonl", ".meta.json")
    if os.path.exists(SYN_SLICE_OUT) and _count_rows(SYN_SLICE_OUT) == n_rows:
        return syn_key, n_rows
    if dataset_registry.pull(syn_key, SYN_SLICE_OUT, meta):
        got = _count_rows(SYN_SLICE_OUT)
        if got == n_rows:
            return syn_key, got
        raise SystemExit(
            f"Pulled syn slice {syn_key} has {got:,} rows, expected {n_rows:,}.")
    src_meta = SYN_SRC_OUT.replace(".jsonl", ".meta.json")
    if not os.path.exists(SYN_SRC_OUT):
        dataset_registry.pull(SYN_SRC_KEY, SYN_SRC_OUT, src_meta)
    if not os.path.exists(SYN_SRC_OUT):
        raise SystemExit(
            f"Synthetic source slice {SYN_SRC_KEY!r} could not be pulled from "
            "the dataset registry; refusing to regenerate (the A/B needs the "
            "exact slice mix_sft trained on)."
        )
    src: list[str] = []
    with open(SYN_SRC_OUT) as f:
        for line in f:
            line = line.strip()
            if line:
                src.append(line)
    if len(src) < n_rows:
        raise SystemExit(
            f"Synthetic source has {len(src):,} rows < needed {n_rows:,}.")
    idx = sorted(random.Random(0).sample(range(len(src)), n_rows))
    rows = [src[i] for i in idx]
    tmp = SYN_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, SYN_SLICE_OUT)
    with open(meta, "w") as f:
        json.dump({"rows": n_rows, "source_key": SYN_SRC_KEY, "seed": 0}, f)
    dataset_registry.push(syn_key, SYN_SLICE_OUT, meta, rows=n_rows,
                          exhausted=False,
                          params={"source_key": SYN_SRC_KEY, "seed": 0,
                                  "order": "source order preserved"})
    print(f"  syn slice built: {n_rows:,}/{len(src):,} rows of {SYN_SRC_KEY} "
          f"(seed-0 sample) -> {SYN_SLICE_OUT}")
    return syn_key, n_rows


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
    if rows < GEN_OFFSET:
        raise SystemExit(
            f"General cache has {rows:,} rows < the offset ({GEN_OFFSET:,}); "
            "this is not the cache the prior runs trained from. Refusing."
        )
    if rows >= need_total:
        print(f"  general cache has {rows:,} rows (need {need_total:,}); no top-up.")
        return cache_path
    print(f"  topping up general cache {rows:,} -> {need_total:,} rows ...")
    seen: set[int] = set()
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(hash(json.loads(line)["fen"]))
                except (json.JSONDecodeError, KeyError):
                    pass

    class _H:
        def __contains__(self, s: str) -> bool:
            return hash(s) in seen

        def add(self, s: str) -> None:
            seen.add(hash(s))

    added = 0
    with open(cache_path, "a") as cf:
        for ex in general._stream_examples(source, MIN_DEPTH, _H()):
            cf.write(ex.to_json() + "\n")
            added += 1
            if rows + added >= need_total:
                break
        else:
            raise SystemExit(
                f"Public DB ran dry at {rows + added:,} rows (< {need_total:,})."
            )
    total = rows + added
    with open(meta_path, "w") as mf:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "rows": total, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": MIN_DEPTH})
    print(f"  top-up done: +{added:,} rows")
    return cache_path


def _build_corpora() -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='cot_ab_run',
        report=report, corpora=[path for _, _, path in ARMS])

    non_terse = {a for a, _, _ in ARMS} - {"terse"}
    if (
        report
        and set(report.get("slices",
                           {"mix": {"key": report.get("cot_key")}})) == non_terse
        and all(os.path.exists(p) and _count_rows(p) == TOTAL for _, _, p in ARMS)
    ):
        print(f"[2/4] Corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    # The syn arm (task #262) subsamples its slice from the synthetic source to
    # match the gpt slice's row count, so resolve the gpt slice first.
    if "syn" in non_terse and "syn" not in ARM_SLICE_KEYS:
        _, mix_rows = _pull_cot_slice(COT_KEY)
        syn_key, _ = _build_syn_slice(mix_rows)
        ARM_SLICE_KEYS["syn"] = syn_key

    slices: dict[str, dict] = {}
    slice_lines: dict[str, list[str]] = {}
    for arm, key in ARM_SLICE_KEYS.items():
        path, rows = _pull_cot_slice(key)
        if rows >= TOTAL:
            raise SystemExit(f"CoT slice {key} ({rows:,}) >= budget ({TOTAL:,}); nonsense.")
        slices[arm] = {"key": key, "rows": rows}
        with open(path) as f:
            slice_lines[arm] = [ln.strip() for ln in f if ln.strip()]
        print(f"[2/4] arm {arm}: {TOTAL - rows:,} terse + {rows:,} CoT ({key})")

    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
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
                terse.append(line)
            i += 1
    if len(terse) < TOTAL:
        raise SystemExit(f"Terse tail came up short: {len(terse):,} < {TOTAL:,}.")

    corpora = {"terse": list(terse)}
    for arm, lines in slice_lines.items():
        corpora[arm] = terse[: TOTAL - len(lines)] + lines
    for arm, _, path in ARMS:
        lines = corpora[arm]
        assert len(lines) == TOTAL, (arm, len(lines))
        random.Random(0).shuffle(lines)  # same seed: same schedule geometry
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
        print(f"  arm {arm}: {len(lines):,} rows -> {path}")

    cot_rows = slices["mix"]["rows"]
    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "cot_key": COT_KEY,
        "cot_rows": cot_rows,
        "mix_terse_rows": TOTAL - cot_rows,
        "cot_fraction": round(cot_rows / TOTAL, 4),
        "slices": slices,
        **({"syn_key": slices["syn"]["key"],
            "syn_source_key": SYN_SRC_KEY,
            "syn_rows": slices["syn"]["rows"]} if "syn" in slices else {}),
        "steps_per_arm": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": "terse = cache tail rows [offset, offset+total) of the "
                        "append-only dedup-by-FEN general cache; each non-terse "
                        "arm's terse rows are the first (total - slice) rows of "
                        "arm A's slice",
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 3: train both arms serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, corpus: str, steps: int,
               step_offset: int, total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/cot_ab_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[3/4] Arm {arm} already trained (ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Status files live in gitignored artifacts/ and don't survive task-env
    # resets; the registry (git-tracked) is the durable record. An entry
    # annotated as this campaign's arm means the arm finished training.
    # Identity lookup (resume correctness), not a sweep: an arm entry must be
    # found even if it gets archived later, so include archived entries.
    for e in checkpoints.list_checkpoints(include_archived=True):
        ca = (e.get("metrics") or {}).get("cot_ab") or {}
        if ca.get("arm") == arm and e.get("sampler_path"):
            print(f"[3/4] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[3/4] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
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
        # Explicit registry modes: only the pure-terse control arm is
        # terse-only; every other arm swaps in a CoT slice (dual-format).
        "SFT_MODES":        "terse" if arm == "terse" else "terse,cot",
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
    return status


# --------------------------------------------------------------------------- #
# Phase 4: wide-bench both arms + verdict
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str, arm: str | None = None) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    # Fresh-workspace resume: a prior campaign's results doc carries the full
    # wide-bench dict for this exact checkpoint -- restore instead of re-running.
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


def _noise_threshold(games: int) -> float:
    # Cross-bench gap (arm minus control, independently measured benches):
    # the band is the SE of the DIFFERENCE -- sqrt(2) wider than the old
    # one-arm band, which over-called BEAT/LOSE (task #500 shared rule).
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


def _write_verdict(report: dict, arms_out: dict, step0: dict | None) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)

    def _g(d, *ks):
        for k in ks:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else float("nan")

    arm_names = [a for a, _, _ in ARMS]
    wa = arms_out["terse"]["wide_bench"]
    slices = report.get("slices", {"mix": {"key": report["cot_key"],
                                           "rows": report["cot_rows"]}})

    # Per-arm deltas vs the terse control.
    deltas: dict[str, dict[str, float]] = {}
    for arm in arm_names[1:]:
        w = arms_out[arm]["wide_bench"]
        deltas[arm] = {
            "sampled_match": _g(w, "sampled", "match_score") - _g(wa, "sampled", "match_score"),
            "greedy_match": _g(w, "greedy", "match_score") - _g(wa, "greedy", "match_score"),
            "sampled_completion": _g(w, "sampled", "completion_rate") - _g(wa, "sampled", "completion_rate"),
        }

    d_sam = deltas["mix"]["sampled_match"]
    if d_sam >= thr:
        rec = ("COT-AS-REGULARIZER IS REAL -- at a fixed budget, swapping "
               f"{report['cot_rows']:,} terse rows for CoT rows lifted sampled "
               f"match score by {d_sam:+.2f} (> {thr:.2f} noise); future terse "
               "corpora should include a ~8% CoT slice.")
    elif d_sam <= -thr:
        rec = ("COT SLICE HURTS at fixed budget -- sampled match score "
               f"{d_sam:+.2f} (beyond {thr:.2f} noise); the mix lineage's lift "
               "was extra terse data, keep corpora pure terse.")
    else:
        rec = ("NO EFFECT BEYOND NOISE -- B - A sampled match "
               f"{d_sam:+.2f} within +/-{thr:.2f}; the mix lineage's lift was "
               "just extra terse rows (and/or lineage depth), not the CoT slice.")

    extra_recs = []
    for arm in arm_names[2:]:
        d = deltas[arm]["sampled_match"]
        d_vs_mix = d - deltas["mix"]["sampled_match"]
        if d < thr:
            verdict = ("does NOT replicate the CoT lift beyond noise -- keep the "
                       "engine-templated/gpt slices")
        elif d_vs_mix >= thr:
            verdict = "BEATS the gpt slice beyond noise -- prefer it (it's free)"
        elif d_vs_mix <= -thr:
            verdict = "lifts terse strength but trails the gpt slice beyond noise"
        else:
            verdict = ("matches the gpt slice within noise -- a free, equivalent "
                       "source for future corpora")
        extra_recs.append(
            f"ARM {arm.upper()} (`{slices[arm]['key']}`): sampled match "
            f"{d:+.2f} vs terse, {d_vs_mix:+.2f} vs the gpt mix arm "
            f"(noise +/-{thr:.2f}) -- {verdict}.")

    def _row(name, *ks, fmt="{:.0%}"):
        cells = []
        for w in [arms_out[a]["wide_bench"] for a in arm_names] + [step0]:
            v = _g(w, *ks)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return "| " + name + " | " + " | ".join(cells) + " |"

    arm_letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    header_cells = [f"{arm_letter[i]} {a}" for i, a in enumerate(arm_names)]
    lines = [
        "# CoT A/B verdict (task #242 fixed-budget reasoning-mix test"
        + ("; task #263 human-commentary arm" if len(arm_names) > 2 else "") + ")",
        "",
        f"- Parent: `{RESUME_FROM}`; per-arm budget {report['total_rows']:,} rows, "
        f"1 epoch, rank {os.environ['LORA_RANK']}, batch {BATCH}, same shuffle seed.",
        f"- Arm A (terse, `{arms_out['terse']['checkpoint_id']}`): all-terse tail "
        f"rows [{report['general_offset']:,}, +{report['total_rows']:,}).",
    ]
    for i, arm in enumerate(arm_names[1:], start=1):
        s = slices[arm]
        lines.append(
            f"- Arm {arm_letter[i]} ({arm}, `{arms_out[arm]['checkpoint_id']}`): "
            f"same first {report['total_rows'] - s['rows']:,} terse rows + "
            f"{s['rows']:,} CoT rows from `{s['key']}` "
            f"({s['rows'] / report['total_rows'] * 100:.1f}%).")
    lines += [
        f"- Gate: {games}+{games}-game wide bench, terse prompt, both policies.",
        "",
        f"## Verdict: **{rec}**",
    ]
    for er in extra_recs:
        lines += ["", f"### {er}"]
    lines.append("")
    for arm in arm_names[1:]:
        d = deltas[arm]
        lines.append(
            f"- {arm} vs terse: sampled match {d['sampled_match']:+.3f} "
            f"(noise +/-{thr:.3f}), greedy match {d['greedy_match']:+.3f}, "
            f"sampled completion {d['sampled_completion']:+.3f}")
    lines += [
        "",
        "## Wide-bench side-by-side (step-0 mix_sft included for reference)",
        "",
        "| metric | " + " | ".join(header_cells) + " | mix_sft (step 0) |",
        "|---|" + "---:|" * (len(arm_names) + 1),
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("greedy severe blunders", "greedy", "severe_blunder_rate"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", fmt="{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        "",
        "## Step-0 context",
        "",
        f"- `{STEP0_MIX_SFT}` (460k terse + 40k *synthetic templated* CoT, "
        "different budget/lineage) wide bench is the last column: it separates "
        "gpt-vs-synthetic slices from the extra-terse-rows confound.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    # Preserve manually-appended sections (e.g. the production-default note)
    # across regeneration: keep everything from the first preserved marker on.
    preserved = ""
    if os.path.exists(VERDICT_PATH):
        with open(VERDICT_PATH) as f:
            old = f.read()
        mark = "## Production default switched"
        if mark in old:
            preserved = "\n" + old[old.index(mark):].rstrip() + "\n"
    text += preserved
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return rec if not extra_recs else rec + " || " + " || ".join(extra_recs)


SYN_SECTION_MARK = "## Synthetic vs gpt CoT slice (task #262)"


def _syn_verdict(report: dict, arms_out: dict) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)

    def _m(arm, pol, key):
        return ((arms_out[arm]["wide_bench"] or {}).get(pol) or {}).get(
            key, float("nan"))

    d_gpt = _m("syn", "sampled", "match_score") - _m("mix", "sampled", "match_score")
    d_terse = _m("syn", "sampled", "match_score") - _m("terse", "sampled", "match_score")
    if d_gpt <= -thr:
        return ("SYNTHETIC FALLS SHORT -- sampled match syn-gpt "
                f"{d_gpt:+.2f} (beyond -{thr:.2f} noise); gpt frontier traces "
                "stay the standard for the CoT slice.")
    if d_terse >= thr:
        return ("SYNTHETIC WORKS -- sampled match syn-gpt "
                f"{d_gpt:+.2f} (within +/-{thr:.2f} noise) while still beating "
                f"the terse control by {d_terse:+.2f}; future corpora use the "
                "free synthesize_reasoning slice instead of paying for "
                "frontier traces.")
    return ("INCONCLUSIVE -- synthetic neither clearly matches gpt "
            f"(syn-gpt {d_gpt:+.2f}) nor beats terse beyond noise "
            f"(syn-terse {d_terse:+.2f}, noise +/-{thr:.2f}); gpt traces stay "
            "the standard until a bigger bench says otherwise.")


def _append_syn_verdict(report: dict, arms_out: dict, rec: str) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    existing = ""
    if os.path.exists(VERDICT_PATH):
        with open(VERDICT_PATH) as f:
            existing = f.read()
    if SYN_SECTION_MARK in existing:
        print("  syn verdict section already appended; skipping.")
        return

    def _m(arm, pol, key):
        return ((arms_out[arm]["wide_bench"] or {}).get(pol) or {}).get(
            key, float("nan"))

    def _row(name, pol, key, fmt="{:.0%}"):
        cells = []
        for arm in ("terse", "mix", "syn"):
            try:
                cells.append(fmt.format(_m(arm, pol, key)))
            except (ValueError, TypeError):
                cells.append("n/a")
        return f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} |"

    lines = [
        "",
        SYN_SECTION_MARK,
        "",
        f"- Arm C (syn, `{arms_out['syn']['checkpoint_id']}`): same first "
        f"{report['mix_terse_rows']:,} terse rows + {report['syn_rows']:,} "
        f"*synthetic templated* CoT rows (`{report['syn_key']}`, a seed-0 "
        f"subsample of `{report['syn_source_key']}`). Identical budget, "
        "parent, hyperparameters, and shuffle seed as arms A/B.",
        f"- Gate: same {games}+{games}-game wide bench, terse prompt.",
        "",
        f"### Verdict: **{rec}**",
        "",
        f"- sampled match syn-gpt: "
        f"{_m('syn','sampled','match_score') - _m('mix','sampled','match_score'):+.3f} "
        f"(noise +/-{thr:.3f})",
        f"- sampled match syn-terse: "
        f"{_m('syn','sampled','match_score') - _m('terse','sampled','match_score'):+.3f}",
        f"- greedy match syn-gpt: "
        f"{_m('syn','greedy','match_score') - _m('mix','greedy','match_score'):+.3f}",
        f"- sampled completion syn-gpt: "
        f"{_m('syn','sampled','completion_rate') - _m('mix','sampled','completion_rate'):+.3f}",
        "",
        "| metric | A terse | B gpt mix | C syn mix |",
        "|---|---:|---:|---:|",
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("greedy severe blunders", "greedy", "severe_blunder_rate"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", fmt="{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        "",
        "(Auto-appended at syn-arm completion, task #262.)",
    ]
    verdict_tables.append(VERDICT_PATH, "\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Task #324: commentary dose A/B (CoT-interface bench + dose verdict section)
# --------------------------------------------------------------------------- #
DOSE_SECTION_MARK = "## Commentary dose A/B (task #324)"
COT_LEGAL_GUARD_PP = 0.05  # max greedy CoT legal-rate drop vs the 8% control


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """Greedy CoT-prompt interface metrics (legal / format / reason chars /
    groundedness) on the standard frozen pack; cached on the checkpoint."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing
    import math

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


def _append_dose_verdict(report: dict, arms_out: dict,
                         cot_iface: dict[str, dict]) -> str | None:
    if not DOSE_ARMS:
        return None
    if DOSE_CONTROL_ARM not in arms_out:
        raise SystemExit(
            f"Dose arms {DOSE_ARMS} present but control arm "
            f"{DOSE_CONTROL_ARM!r} is not in this campaign.")
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    slices = report["slices"]

    def _m(arm, pol, key):
        return ((arms_out[arm]["wide_bench"] or {}).get(pol) or {}).get(
            key, float("nan"))

    ctl = DOSE_CONTROL_ARM
    ctl_frac = slices[ctl]["rows"] / report["total_rows"]
    deltas = {a: _m(a, "sampled", "match_score") - _m(ctl, "sampled", "match_score")
              for a in DOSE_ARMS}
    best_arm = max(deltas, key=lambda a: deltas[a])

    # CoT-interface guard: a bigger share must not tank the CoT prompt's
    # greedy legal rate vs the control (drift check, not a strength gate).
    guard_lines = []
    arm_guard_ok: dict[str, bool] = {}
    ctl_legal = (cot_iface.get(ctl) or {}).get("greedy_legal_rate")
    for a in DOSE_ARMS:
        al = (cot_iface.get(a) or {}).get("greedy_legal_rate")
        if ctl_legal is None or al is None:
            arm_guard_ok[a] = True  # missing bench = skipped, not failed
            guard_lines.append(f"- {a}: CoT legal-rate guard SKIPPED (missing bench).")
            continue
        drop = ctl_legal - al
        ok = drop <= COT_LEGAL_GUARD_PP
        arm_guard_ok[a] = ok
        guard_lines.append(
            f"- {a}: greedy CoT legal rate {al:.0%} vs control {ctl_legal:.0%} "
            f"(drop {drop:+.1%}, guard <= {COT_LEGAL_GUARD_PP:.0%}) -- "
            f"{'PASS' if ok else 'FAIL'}")
    guard_ok = all(arm_guard_ok.values())

    # Task #394 rule: a recommendation other than the control requires the
    # arm to beat the control on the PRIMARY metric (sampled match) beyond
    # noise AND pass its own guard; a guard-failing best arm may only fall
    # back to another such arm, never to one that doesn't beat control.
    ranked = sorted(DOSE_ARMS, key=lambda a: deltas[a], reverse=True)
    winner, fb_notes = verdict_fallback.pick_guarded_winner(
        ranked, primary_gain=lambda a: deltas[a],
        guard_ok=lambda a: arm_guard_ok[a], thr=thr)
    # Task #456 corroboration guards (shared with every campaign): the win
    # must be ordered along the dose axis (a lone interior dose is variance,
    # not a dose response) and any Elo ladder ratings on the arms must agree.
    dose_axis = sorted([ctl] + DOSE_ARMS, key=lambda a: slices[a]["rows"])
    winner, corro, corro_notes = verdict_fallback.corroborate(
        winner, thr,
        axis_points=[(a, _m(a, "sampled", "match_score")) for a in dose_axis],
        control=ctl,
        ratings={a: verdict_fallback.registry_elo(
                     (arms_out.get(a) or {}).get("checkpoint_id"))
                 for a in dose_axis},
        label="dose")
    fb_notes = list(fb_notes) + corro_notes
    if not corro["corroborated"] and corro_notes:
        rec = (f"NOT CORROBORATED -- the best dose arm cleared the bench bar "
               f"but the win did not survive the shared corroboration guards "
               f"(see notes); keep the {ctl_frac*100:.0f}% default.")
    elif winner is not None:
        frac = slices[winner]["rows"] / report["total_rows"]
        rec = (f"RAISE THE DEFAULT SHARE -- {winner} beat the "
               f"{ctl_frac*100:.0f}% control by {deltas[winner]:+.2f} sampled "
               f"match (> {thr:.2f} noise) with the CoT interface intact; "
               f"cot_blend.DEFAULT_COT_FRACTION should move to ~{frac:.2f}.")
    elif all(d <= -thr for d in deltas.values()):
        rec = (f"HIGHER DOSE HURTS -- every dose arm trails the "
               f"{ctl_frac*100:.0f}% control beyond {thr:.2f} noise; keep the "
               "~8% share.")
    else:
        rec = (f"DOSE IS NOT THE BINDING CONSTRAINT -- no guard-passing dose "
               f"arm beats the {ctl_frac*100:.0f}% control beyond "
               f"+/-{thr:.2f} noise"
               + ("" if guard_ok else " (a CoT-interface guard FAILED)")
               + "; keep the ~8% default and record the dose curve.")
    guard_lines += [f"- {n}" for n in fb_notes]

    existing = ""
    if os.path.exists(VERDICT_PATH):
        with open(VERDICT_PATH) as f:
            existing = f.read()
    if DOSE_SECTION_MARK in existing:
        print("  dose verdict section already appended; skipping.")
        return rec

    cols = [ctl] + DOSE_ARMS

    def _row(name, pol, key, fmt="{:.0%}"):
        cells = []
        for arm in cols:
            try:
                cells.append(fmt.format(_m(arm, pol, key)))
            except (ValueError, TypeError):
                cells.append("n/a")
        return "| " + name + " | " + " | ".join(cells) + " |"

    def _irow(name, key, fmt="{:.0%}"):
        cells = []
        for arm in cols:
            v = (cot_iface.get(arm) or {}).get(key)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return "| " + name + " | " + " | ".join(cells) + " |"

    hdr = " | ".join(
        f"{a} ({slices[a]['rows'] / report['total_rows'] * 100:.0f}%)"
        for a in cols)
    lines = [
        "",
        DOSE_SECTION_MARK,
        "",
        f"- Same fixed budget ({report['total_rows']:,} rows), parent, "
        "hyperparameters, and shuffle seed; every arm's slice is drawn from "
        "`commentary_cot_cp15_v3` (seed-0 order-preserving subsamples), so the "
        "arms differ ONLY in the commentary share.",
    ] + [
        f"- Arm {a} (`{arms_out[a]['checkpoint_id']}`): {slices[a]['rows']:,} "
        f"CoT rows (`{slices[a]['key']}`, "
        f"{slices[a]['rows'] / report['total_rows'] * 100:.1f}%)."
        for a in cols
    ] + [
        f"- Gate: same {games}+{games}-game wide bench (terse prompt) + greedy "
        "CoT-interface bench on the frozen pack.",
        "",
        f"### Verdict: **{rec}**",
        "",
    ] + [
        f"- {a} vs {ctl}: sampled match {deltas[a]:+.3f} (noise +/-{thr:.3f}), "
        f"greedy match {_m(a, 'greedy', 'match_score') - _m(ctl, 'greedy', 'match_score'):+.3f}, "
        f"sampled completion {_m(a, 'sampled', 'completion_rate') - _m(ctl, 'sampled', 'completion_rate'):+.3f}"
        for a in DOSE_ARMS
    ] + [
        "",
        "| metric | " + hdr + " |",
        "|---|" + "---:|" * len(cols),
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", fmt="{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _irow("CoT greedy legal rate", "greedy_legal_rate"),
        _irow("CoT greedy format ok", "greedy_format_ok_rate"),
        _irow("CoT avg reason chars", "avg_reason_chars", fmt="{:.0f}"),
        _irow("CoT grounded claims", "grounded_claim_rate"),
        "",
        "### CoT-interface guard",
        "",
    ] + guard_lines + [
        "",
        "(Auto-appended at dose-arm completion, task #324.)",
    ]
    verdict_tables.append(VERDICT_PATH, "\n".join(lines) + "\n")
    print("\n".join(lines))
    return rec


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"COT A/B  budget={TOTAL:,} rows/arm  cot_key={COT_KEY}  "
          f"parent={RESUME_FROM}  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    steps = (TOTAL + BATCH - 1) // BATCH
    total_steps = steps * len(ARMS)
    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointers",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointers()
        rs.update(phase="corpora", force=True)
        report = _build_corpora()

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, corpus) in enumerate(ARMS):
            status = _train_arm(arm, prefix, corpus, steps,
                                step_offset=idx * steps,
                                total_steps=total_steps, rs=rs)
            arms_out[arm] = {
                "checkpoint_id": status["checkpoint_id"],
                "sampler_path": status["sampler_path"],
            }

        for arm, prefix, _ in ARMS:
            out = arms_out[arm]
            print(f"\n[4/4] Wide bench arm {arm} ({out['checkpoint_id']}) ...")
            rs.update(phase=f"wide_bench_{arm}", force=True)
            out["wide_bench"] = _run_wide_bench(
                out["checkpoint_id"], out["sampler_path"], arm=arm)
            if not out["wide_bench"]:
                raise SystemExit(f"arm {arm} wide bench left no annotation.")

        # Task #324: CoT-interface bench for the dose arms + their control
        # (drift check -- a bigger commentary share must not silently trade
        # terse strength for a broken CoT prompt interface).
        cot_iface: dict[str, dict] = {}
        if DOSE_ARMS:
            for arm in [DOSE_CONTROL_ARM] + DOSE_ARMS:
                out = arms_out[arm]
                print(f"\n[4/4] CoT interface bench arm {arm} "
                      f"({out['checkpoint_id']}) ...")
                rs.update(phase=f"cot_iface_{arm}", force=True)
                cot_iface[arm] = _cot_interface_bench(
                    out["checkpoint_id"], out["sampler_path"])

        step0_entry = checkpoints.get_checkpoint(STEP0_MIX_SFT) or {}
        step0 = (step0_entry.get("metrics") or {}).get("wide_bench")

        rec = _write_verdict(report, arms_out, step0)
        syn_rec = None
        if "syn" in arms_out:
            syn_rec = _syn_verdict(report, arms_out)
            _append_syn_verdict(report, arms_out, syn_rec)
        dose_rec = _append_dose_verdict(report, arms_out, cot_iface)

        slices = report.get("slices", {})
        for arm, _, _ in ARMS:
            out = arms_out[arm]
            wb = out["wide_bench"]
            frac = (slices.get(arm, {}).get("rows", report["cot_rows"])
                    / report["total_rows"])
            kind = {"syn": "synthetic ", "mix": "gpt "}.get(arm, "")
            # annotate_checkpoint REPLACES metrics: merge with what's there
            # (notably the wide_bench annotation) instead of clobbering it.
            prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                     ).get("metrics") or {}
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"COT A/B arm {arm} ({report['total_rows']//1000}k rows"
                       + ("" if arm == "terse" else
                          f", {frac*100:.0f}% {kind}CoT")
                       + f", from {RESUME_FROM}, rank-{cfg.lora_rank}) wide "
                       f"sampled match {(wb.get('sampled') or {}).get('match_score')}"),
                metrics={**prior, "wide_bench": wb,
                         "cot_ab": {"arm": arm, "corpus_report": report}},
            )

        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "arms": arms_out,
            "step0_mix_sft_wide_bench": step0,
            "noise_threshold": _noise_threshold(int(os.environ["WIDE_BENCH_GAMES"])),
            "verdict": rec,
            **({"syn_verdict": syn_rec} if syn_rec else {}),
            **({"dose_verdict": dose_rec,
                "cot_interface": cot_iface} if dose_rec else {}),
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", verdict=rec,
                         **({"syn_verdict": syn_rec} if syn_rec else {}),
                         **({"dose_verdict": dose_rec} if dose_rec else {}),
                         arms={a: arms_out[a]["checkpoint_id"] for a in arms_out})
        rs.finish(note=dose_rec or syn_rec or rec)
        print(f"\nCOT_AB_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
