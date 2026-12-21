"""
rawtext_run.py -- structure or text? the raw-prose vs commentary-CoT A/B
========================================================================

Task #434. Every production terse corpus ships a ~8% grounded commentary-CoT
slice. The fixed-budget A/B that put it there (``COT_AB_VERDICT.md``) proved
the slice pays for itself as a TERSE-strength regulariser (+0.16 sampled match,
+24pp completion) -- nobody is buying the CoT interface with it. What that
experiment could not say is *what* in the slice does the work:

* **structure** -- rows are move-aligned, NAG-filtered, cp<=15-gated and
  FEN-grounded: prose tied to one legal move in one concrete position; or
* **text** -- the chess prose itself, an English chess-knowledge prior that
  happens to arrive in CoT clothing.

The question is worth a campaign because the answer sets supply. Alignment
throws away almost everything: a whole OCR'd book survives as a few thousand
graded rows, unmatched video transcripts are discarded outright, and the
commentary corpus tops out near ~163k unique rows (the reason
``COMMREP_VERDICT.md`` had to settle how to *repeat* them). Raw chunks of the
same sources are effectively unlimited.

Design -- a same-source swap, so structure is the only variable:

* **Parent:** the production default ``commscale5_sft``
  (``commscale5_sft-3e25da17``), continued from its *state* checkpoint.
* **Shared terse base:** ONE pool, the ``egsweep_eg30_dataset_s400000`` corpus
  (the ~30%-endgame production recipe) split into its 368k terse rows and its
  own 32k commentary-CoT rows. Both arms train on the *same* 368k terse rows
  in the same order.
* **Arms (trained serially, identical hyperparameters and shuffle seed):**

  - ``ctl`` -- terse base + the standard 8% commentary-CoT slice: exactly the
    corpus the blend standard prescribes (400,000 rows).
  - ``raw`` -- terse base + raw prose chunks from the SAME sources
    (:mod:`chess_trainer.rawtext_pipeline`), sized to the **same token budget**
    as the control's CoT slice.

  Matching tokens (not rows) is the honest fixed budget: a CoT row is ~318
  tokens and a raw chunk ~531, so equal row counts would hand one arm several
  times the compute. The residual asymmetry runs the other way and is reported:
  CoT rows spend ~85% of their tokens on the repeated board prompt, which is
  masked out of the loss, so at equal *total* tokens the raw arm sees several
  times more loss-bearing tokens. A LOSE verdict is therefore strong; a BEAT
  verdict must be read with that asymmetry in mind.
* **Trainer handling:** raw rows are completion-only -- a one-line constant
  prompt, loss over the whole chunk (``tests/test_rawtext_pipeline.py`` pins
  the mask). Modes are declared explicitly per arm so the registry does not
  advertise a CoT interface the raw arm never trained.

**Pre-registered decision rule** (primary axis, then guards, then outcome):

1. Primary: wide-bench **sampled match score** -- the axis the CoT A/B was
   decided on, so this verdict is comparable to it.
2. Guards: the always-score **argmax** bench's match score (the policy the app
   actually ships) and **sampled completion rate** (survival discipline: match
   and blunder rates are confounded by how long an arm survives).
3. Noise band: ~2 SE over the bench's game count (+-0.14 at 50 games).

   * **BEAT** -- raw beats ctl on the primary beyond noise and trips no guard:
     raw text becomes the default regulariser, the alignment pipeline is
     demoted to optional, and the mid-training follow-on gets spec'd.
   * **MATCH** -- everything inside the noise band: raw text becomes the
     unlimited overflow source wherever structured supply runs short
     (replacing repeat-fill); structured stays the default while it is free.
   * **LOSE** -- ctl beats raw beyond noise on the primary, or raw trips a
     guard without winning the primary: structure is the value, the
     OCR/alignment investment is reaffirmed, lane closed.

No arm is promoted to serving default here; that is the Elo ladder's job.

Launch (arm-file guarded, like every one-shot trainer in this repo)::

    touch chess-trainer/artifacts/.arm-rawtext
    # then restart the launcher workflow

Once in flight (campaign doc says ``in_progress``) a restart resumes WITHOUT
the arm file; only a fresh campaign needs arming.

Env (all defaulted):
  RAWTEXT_TOTAL_ROWS   400000   control budget (terse base + 8% CoT)
  COT_FRACTION         0.08     the standard blend fraction
  RAWTEXT_SRC_KEY      egsweep_eg30_dataset_s400000   shared source corpus
  RAWTEXT_SLICE_KEY    rawtext_chunks_v1              raw-prose slice
  RAWTEXT_MATCH        total    match slice budget on total|loss tokens
  RAWTEXT_COT_IFACE    1        run the (non-gate) CoT-interface diagnostic
  RESUME_FROM_POINTER  commscale5_sft
  PARENT_ID            commscale5_sft-3e25da17
  LORA_RANK            128      must match the lineage
  WIDE_BENCH_GAMES     50       per-arm final gate
  SFT_BATCH_SIZE       128
  RUN_ID               rawtext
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
    "RAWTEXT_TOTAL_ROWS":   "400000",
    "COT_FRACTION":         "0.08",
    "RAWTEXT_SRC_KEY":      "egsweep_eg30_dataset_s400000",
    "RAWTEXT_SLICE_KEY":    "rawtext_chunks_v1",
    "RAWTEXT_MATCH":        "total",
    "RAWTEXT_COT_IFACE":    "1",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "PARENT_ID":            "commscale5_sft-3e25da17",
    "LORA_RANK":            "128",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "rawtext",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must not run under a namespace: per-arm prefixes are passed
# explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)
# Arm corpora are assembled here, not by a stray blend env default.
os.environ.pop("COT_FILL", None)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-rawtext"
TOTAL         = int(os.environ["RAWTEXT_TOTAL_ROWS"])
FRACTION      = float(os.environ["COT_FRACTION"])
SRC_KEY       = os.environ["RAWTEXT_SRC_KEY"]
SLICE_KEY     = os.environ["RAWTEXT_SLICE_KEY"]
MATCH_ON      = os.environ["RAWTEXT_MATCH"].strip().lower()
WITH_IFACE    = os.environ["RAWTEXT_COT_IFACE"] not in ("", "0", "false", "False")
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
PARENT_ID     = os.environ["PARENT_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID        = os.environ["RUN_ID"]
SEED          = 434          # one seed for every shuffle: identical geometry

if MATCH_ON not in ("total", "loss"):
    raise SystemExit("RAWTEXT_MATCH must be 'total' (compute) or 'loss'.")

COT_ROWS      = int(round(FRACTION * TOTAL))     # 32,000 at the standard 8%
TERSE_ROWS    = TOTAL - COT_ROWS                 # 368,000 shared terse rows

# (arm, checkpoint prefix, slice kind, declared play modes)
ARMS: list[tuple[str, str, str, str]] = [
    ("ctl", "rtc_", "commentary_cot", "terse,cot"),
    ("raw", "rtr_", "rawtext",        "terse"),
]
CONTROL = "ctl"

CAMPAIGN_PATH = f"{ART}/rawtext_campaign.json"
SRC_PATH      = f"{ART}/{SRC_KEY}.jsonl"
TERSE_POOL    = f"{ART}/rawtext_terse_pool.jsonl"
COT_POOL      = f"{ART}/rawtext_cot_pool.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/rawtext_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/RAWTEXT_VERDICT.md"

from chess_trainer import checkpoints            # noqa: E402
from chess_trainer import dataset_registry       # noqa: E402
from chess_trainer import raw_freshness          # noqa: E402
from chess_trainer import rawtext_pipeline       # noqa: E402
from chess_trainer import verdict_tables         # noqa: E402
from chess_trainer.run_status import RunStatus   # noqa: E402


def _corpus_path(arm: str) -> str:
    return f"{ART}/rawtext_{arm}_dataset.jsonl"


# --------------------------------------------------------------------------- #
# small helpers (atomic write; tolerant read)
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


def _is_cot_row(obj: dict) -> bool:
    return obj.get("prompt", "").rstrip().endswith("Reasoning:")


# --------------------------------------------------------------------------- #
# Phase 1: seed every arm's state pointer from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _, prefix, _, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[1/6] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/6] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: split ONE source corpus into the shared terse base + its CoT slice
# --------------------------------------------------------------------------- #
def _split_source() -> dict:
    """Both arms' terse rows and the control's CoT rows come from one corpus.

    Taking the control's commentary rows out of the very corpus that supplies
    the terse base makes the control an exact rebuild of the production 8%
    blend, and guarantees the arms differ in nothing but the slice.
    """
    if (os.path.exists(TERSE_POOL) and os.path.exists(COT_POOL)
            and _count_rows(TERSE_POOL) >= TERSE_ROWS
            and _count_rows(COT_POOL) >= COT_ROWS):
        print(f"[2/6] pools ready: {_count_rows(TERSE_POOL):,} terse / "
              f"{_count_rows(COT_POOL):,} CoT rows.")
        return {"terse_pool_rows": _count_rows(TERSE_POOL),
                "cot_pool_rows": _count_rows(COT_POOL), "source_key": SRC_KEY}

    if not os.path.exists(SRC_PATH):
        dataset_registry.pull(SRC_KEY, SRC_PATH,
                              SRC_PATH.replace(".jsonl", ".meta.json"))
    if not os.path.exists(SRC_PATH):
        raise SystemExit(
            f"Source corpus {SRC_KEY!r} could not be pulled from the dataset "
            "registry; refusing to build a different pool.")

    terse, cot = [], []
    with open(SRC_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            (cot if _is_cot_row(json.loads(line)) else terse).append(line)
    if len(terse) < TERSE_ROWS:
        raise SystemExit(
            f"Terse pool short: {len(terse):,} rows < {TERSE_ROWS:,} needed.")
    if len(cot) < COT_ROWS:
        raise SystemExit(
            f"CoT pool short: {len(cot):,} rows < {COT_ROWS:,} needed.")
    random.Random(SEED).shuffle(terse)
    random.Random(SEED).shuffle(cot)
    for path, rows in ((TERSE_POOL, terse), (COT_POOL, cot)):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
    print(f"[2/6] split {SRC_KEY}: {len(terse):,} terse + {len(cot):,} CoT rows")
    return {"terse_pool_rows": len(terse), "cot_pool_rows": len(cot),
            "source_key": SRC_KEY}


# --------------------------------------------------------------------------- #
# Phase 3: size the raw slice to the control's CoT token budget
# --------------------------------------------------------------------------- #
def _token_stats(rows: list[dict]) -> dict:
    """Total / prompt / completion(loss) tokens over a list of rows."""
    tok = rawtext_pipeline.get_tokenizer()
    prompts = [r.get("prompt", "") for r in rows]
    completions = [r.get("completion", "") for r in rows]
    pt = sum(len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"])
    ct = sum(len(x) for x in tok(completions, add_special_tokens=False)["input_ids"])
    n = max(1, len(rows))
    return {"rows": len(rows), "prompt_tokens": pt, "loss_tokens": ct,
            "total_tokens": pt + ct, "mean_total_tokens": round((pt + ct) / n, 1),
            "mean_loss_tokens": round(ct / n, 1)}


def _select_raw_rows(cot_rows: list[dict]) -> tuple[list[dict], dict]:
    """Pick raw chunks until they match the control slice's token budget."""
    raw_slice = rawtext_pipeline.OUT_PATH
    rawtext_pipeline.ensure_slice(raw_slice)
    if not os.path.exists(raw_slice):
        raise SystemExit(f"raw-text slice missing at {raw_slice}.")
    with open(raw_slice) as f:
        pool = [json.loads(line) for line in f if line.strip()]
    if not pool:
        raise SystemExit("raw-text slice is empty.")

    cot_stats = _token_stats(cot_rows)
    target = cot_stats["total_tokens" if MATCH_ON == "total" else "loss_tokens"]

    tok = rawtext_pipeline.get_tokenizer()
    lens_p = [len(x) for x in tok([r["prompt"] for r in pool],
                                  add_special_tokens=False)["input_ids"]]
    lens_c = [len(x) for x in tok([r["completion"] for r in pool],
                                  add_special_tokens=False)["input_ids"]]
    # The selection geometry lives in raw_freshness so a later run can *replay*
    # this exact choice (rather than re-implement it) when it needs to prove
    # which rows this campaign consumed.
    costs = ([a + b for a, b in zip(lens_p, lens_c)] if MATCH_ON == "total"
             else list(lens_c))
    chosen = raw_freshness.select_by_token_budget(costs, target, seed=SEED)
    running = sum(costs[i] for i in chosen)
    if running < 0.9 * target:
        raise SystemExit(
            f"raw slice too small: {running:,} tokens available vs a "
            f"{target:,}-token budget. Rebuild it with more sources.")

    rows = [pool[i] for i in chosen]
    raw_stats = _token_stats(rows)
    per_source: dict[str, dict] = {}
    for i in chosen:
        s = pool[i].get("source", "?")
        d = per_source.setdefault(s, {"rows": 0, "tokens": 0})
        d["rows"] += 1
        d["tokens"] += lens_p[i] + lens_c[i]
    report = {
        "match_on": MATCH_ON,
        "target_tokens": target,
        "cot_slice": cot_stats,
        "raw_slice": raw_stats,
        "raw_slice_per_source": per_source,
        "raw_pool_rows": len(pool),
        "raw_pool_tokens": sum(lens_p) + sum(lens_c),
        "loss_token_ratio": round(
            raw_stats["loss_tokens"] / max(1, cot_stats["loss_tokens"]), 2),
    }
    print(f"[3/6] slice budget matched on {MATCH_ON} tokens: "
          f"CoT {cot_stats['rows']:,} rows / {cot_stats['total_tokens']:,} tok "
          f"vs raw {raw_stats['rows']:,} chunks / "
          f"{raw_stats['total_tokens']:,} tok "
          f"(raw sees {report['loss_token_ratio']}x the loss tokens)")
    return rows, report


# --------------------------------------------------------------------------- #
# Phase 4: build the two corpora
# --------------------------------------------------------------------------- #
def _build_corpora(pools: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and all(os.path.exists(_corpus_path(a)) for a, _, _, _ in ARMS):
        ok = all(_count_rows(_corpus_path(a)) ==
                 (report.get("arms", {}).get(a, {}) or {}).get("rows")
                 for a, _, _, _ in ARMS)
        if ok:
            print("[4/6] Arm corpora already built; skipping.")
            return report

    with open(TERSE_POOL) as f:
        terse = [ln.strip() for ln in f if ln.strip()][:TERSE_ROWS]
    with open(COT_POOL) as f:
        cot_lines = [ln.strip() for ln in f if ln.strip()][:COT_ROWS]
    cot_rows = [json.loads(ln) for ln in cot_lines]

    raw_rows, budget = _select_raw_rows(cot_rows)
    terse_stats = _token_stats([json.loads(ln) for ln in terse[:5000]])
    terse_scale = len(terse) / max(1, min(5000, len(terse)))

    arms_meta: dict[str, dict] = {}
    for arm, _, kind, modes in ARMS:
        extra = cot_lines if kind == "commentary_cot" else [
            json.dumps(r, allow_nan=False) for r in raw_rows]
        rows = list(terse) + list(extra)
        random.Random(SEED).shuffle(rows)
        path = _corpus_path(arm)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)

        slice_stats = (budget["cot_slice"] if kind == "commentary_cot"
                       else budget["raw_slice"])
        params = {
            "arm": arm, "slice_kind": kind, "modes": modes,
            "terse_rows": len(terse), "slice_rows": len(extra),
            "rows": len(rows), "shuffle_seed": SEED,
            "terse_source_key": SRC_KEY,
            "slice_source_key": (SRC_KEY if kind == "commentary_cot"
                                 else SLICE_KEY),
            "slice_tokens": slice_stats,
            "terse_tokens_est": {
                "total_tokens": int(terse_stats["total_tokens"] * terse_scale),
                "loss_tokens": int(terse_stats["loss_tokens"] * terse_scale),
            },
        }
        meta_path = path.replace(".jsonl", ".meta.json")
        _write_json(meta_path, {"rows": len(rows), "params": params})
        dataset_registry.push(f"rawtext_{arm}_dataset_s{len(rows)}", path,
                              meta_path, rows=len(rows), exhausted=False,
                              params=params)
        # Provenance twin of the CoT blend record: what filled the slice budget.
        dataset_registry.record_blend(f"rawtext_{arm}_dataset_s{len(rows)}", {
            "slice_kind": kind,
            "slice_source": params["slice_source_key"],
            "slice_rows": len(extra),
            "slice_total_tokens": slice_stats["total_tokens"],
            "slice_loss_tokens": slice_stats["loss_tokens"],
            "terse_rows": len(terse),
            "matched_on": MATCH_ON,
        })
        arms_meta[arm] = params
        print(f"  arm {arm}: {len(terse):,} terse + {len(extra):,} {kind} rows "
              f"= {len(rows):,} rows "
              f"({slice_stats['total_tokens']:,} slice tokens)")

    report = {
        "total_rows_nominal": TOTAL,
        "cot_fraction": FRACTION,
        "terse_rows": len(terse),
        "budget": budget,
        **pools,
        "arms": arms_meta,
        "steps_per_arm": {a: (arms_meta[a]["rows"] + BATCH - 1) // BATCH
                          for a, _, _, _ in ARMS},
        "identical_terse_base": (
            f"both arms train on the SAME {len(terse):,} terse rows (the "
            f"{SRC_KEY} corpus with its own CoT rows removed), so the only "
            "difference is whether the slice is structured commentary-CoT "
            "rows or raw prose chunks from the same sources"),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 5: train the arms serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, modes: str, steps: int, step_offset: int,
               total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/rawtext_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/6] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Fresh-workspace resume: the git-tracked registry is the durable record.
    for e in checkpoints.list_checkpoints(include_archived=True):
        rec = (e.get("metrics") or {}).get("rawtext") or {}
        if rec.get("arm") == arm and e.get("sampler_path"):
            print(f"[5/6] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[5/6] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}, modes {modes}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": _corpus_path(arm),
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",     # continue the seeded per-arm state pointer
        "SFT_MODES":        modes,   # raw rows are not a CoT interface
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint; refusing to guess.")
    return status


# --------------------------------------------------------------------------- #
# Phase 6: benches
# --------------------------------------------------------------------------- #
def _bench(ckpt_id: str, sampler_path: str, arm: str, *, argmax: bool) -> dict | None:
    """Wide bench (greedy + shipped sampled policy) or the always-score argmax
    bench, cached on the registry entry and restorable from the results doc."""
    games = int(os.environ["WIDE_BENCH_GAMES"])
    key = "wide_bench_argmax" if argmax else "wide_bench"
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= games:
        print(f"  {key} already annotated on {ckpt_id}; skipping.")
        return existing
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (prior.get("checkpoint_id") == ckpt_id
            and (prior.get(key) or {}).get("games", 0) >= games):
        print(f"  {key} restored from prior results doc for {ckpt_id}.")
        merged = {**(entry.get("metrics") or {}), key: prior[key]}
        checkpoints.annotate_checkpoint(ckpt_id, metrics=merged)
        return prior[key]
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
    """CoT-prompt metrics on the frozen pack -- a DIAGNOSTIC, never a gate.

    The raw arm trains no CoT rows at all, so it is expected to lose the
    interface; what the verdict needs to record is how much, because the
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


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def _noise_threshold(games: int) -> float:
    # Cross-bench gap (arm minus control, independently measured benches):
    # the band is the SE of the DIFFERENCE -- sqrt(2) wider than the old
    # one-arm band, which over-called BEAT/LOSE (task #500 shared rule).
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


def _metric(arms_out: dict, arm: str, bench: str, pol: str, key: str) -> float:
    v = ((arms_out[arm].get(bench) or {}).get(pol) or {}).get(key)
    return float("nan") if v is None else float(v)


def _decide(arms_out: dict, thr: float) -> tuple[str, list[str]]:
    """The pre-registered three-outcome rule. Returns (outcome, notes)."""
    notes: list[str] = []
    # Task #500: say on the verdict's face which policy each bench measured.
    # The stamp is written by wide_bench; pre-#500 benches simply lack it.
    from chess_trainer import ab_stats

    for axis, bench in (("sampled bench", "wide_bench"),
                        ("argmax bench", "wide_bench_argmax")):
        pn = ab_stats.policy_note((arms_out.get("ctl") or {}).get(bench),
                                  axis=axis)
        if pn:
            notes.append(pn)
    gaps: dict[str, float] = {
        "sampled match (primary)": (
            _metric(arms_out, "raw", "wide_bench", "sampled", "match_score")
            - _metric(arms_out, "ctl", "wide_bench", "sampled", "match_score")),
        "argmax match (shipped policy)": (
            _metric(arms_out, "raw", "wide_bench_argmax", "greedy", "match_score")
            - _metric(arms_out, "ctl", "wide_bench_argmax", "greedy", "match_score")),
        "sampled completion (survival)": (
            _metric(arms_out, "raw", "wide_bench", "sampled", "completion_rate")
            - _metric(arms_out, "ctl", "wide_bench", "sampled", "completion_rate")),
    }
    for label, g in gaps.items():
        notes.append(f"{label}: raw - ctl = "
                     + (f"{g:+.3f}" if g == g else "unmeasured")
                     + f" (noise band +-{thr:.2f})")

    primary = gaps["sampled match (primary)"]
    guards = {k: v for k, v in gaps.items() if k != "sampled match (primary)"}
    if primary != primary:
        notes.append("primary axis unmeasured -- no verdict can be drawn; "
                     "treating as LOSE is wrong, so this is reported as MATCH "
                     "pending a re-bench")
        return "MATCH", notes

    failed = [k for k, v in guards.items() if v == v and v <= -thr]
    won = [k for k, v in guards.items() if v == v and v >= thr]

    if primary >= thr and not failed:
        notes.append("raw text beats structured commentary on the primary axis "
                     "beyond noise with no guard tripped -> BEAT")
        return "BEAT", notes
    if primary <= -thr:
        notes.append("structured commentary beats raw text on the primary axis "
                     "beyond noise -> LOSE")
        return "LOSE", notes
    if failed:
        notes.append("raw text does not win the primary axis and is worse "
                     f"beyond noise on: {', '.join(failed)} -> LOSE")
        return "LOSE", notes
    if primary >= thr and failed:      # defensive: covered above
        notes.append("mixed result -> treated as LOSE (a guard failed)")
        return "LOSE", notes
    if won:
        notes.append(f"primary within noise but raw leads on: {', '.join(won)} "
                     "-- not enough for BEAT under the pre-registered rule")
    notes.append("every axis inside the noise band -> MATCH")
    return "MATCH", notes


def _supply_report() -> dict:
    """Supply economics: what each source yields structured vs raw."""
    out: dict = {}
    meta = _read_json(rawtext_pipeline.META_PATH) or {}
    out["raw"] = (meta.get("params") or {}).get("per_source") or {}
    out["raw_total_tokens"] = (meta.get("params") or {}).get("total_tokens")
    out["raw_total_rows"] = meta.get("rows")
    structured: dict = {}
    for key in ("commentary_cot_cp15_v5", "commentary_cot_cp15_v7",
                "commentary_cot_cp15_v8"):
        e = dataset_registry.get_entry(key)
        if e:
            structured[key] = {"rows": e.get("rows"),
                               "sources": (e.get("params") or {}).get("sources")
                               or (e.get("params") or {}).get("per_source")}
    out["structured"] = structured
    return out


def _write_verdict(report: dict, arms_out: dict, outcome: str,
                   notes: list[str], supply: dict) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    names = [a for a, _, _, _ in ARMS]
    label_of = {"ctl": "ctl (commentary-CoT)", "raw": "raw (prose chunks)"}
    budget = report.get("budget") or {}

    def _row(title, bench, pol, key, fmt="{:.0%}"):
        cells = []
        for a in names:
            v = _metric(arms_out, a, bench, pol, key)
            cells.append(fmt.format(v) if v == v else "--")
        return f"| {title} | " + " | ".join(cells) + " |"

    def _iface_row(title, key, fmt="{:.0%}"):
        cells = []
        for a in names:
            v = (arms_out[a].get("cot_interface") or {}).get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "--")
        return f"| {title} | " + " | ".join(cells) + " |"

    decision = {
        "BEAT": (
            "**Raw text becomes the default regulariser.** The alignment "
            "pipeline (NAG/cp gating, FEN grounding, video matching) is demoted "
            "to optional: keep it for the explain interface, stop paying for it "
            "as a strength lever. Spec the mid-training follow-on -- millions of "
            "book/transcript tokens ahead of the settled terse recipe."),
        "MATCH": (
            "**Raw text becomes the overflow source.** Structured commentary "
            "stays the default while it is free, but wherever the blend budget "
            "outgrows unique supply, raw chunks replace repeat-fill: the "
            "repetition ceiling (`COMMREP_VERDICT.md`) stops binding, because "
            "raw supply from the same sources is effectively unlimited."),
        "LOSE": (
            "**Structure is the value.** Move alignment, the cp/NAG gate and "
            "FEN grounding are what make the slice a regulariser -- chess prose "
            "on its own is not. The OCR/alignment investment is reaffirmed and "
            "this lane is closed; do not re-run it with a different chunker."),
    }[outcome]

    lines = [
        "# Raw text vs structured commentary as the blend slice (task #434)",
        "",
        f"**Outcome: {outcome}.** {decision}",
        "",
        "## What was tested",
        "",
        "The ~8% CoT slice is a terse-strength regulariser, not an interface "
        "anyone asked for. This campaign asks whether its value is the "
        "*structure* (move-aligned, NAG/cp-gated, FEN-grounded rows) or the "
        "chess *text*, by swapping the slice for raw prose chunks mined from "
        "the SAME sources -- no alignment, no gates, no FENs.",
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state; "
        f"1 epoch, rank {os.environ['LORA_RANK']}, batch {BATCH}, same shuffle "
        f"seed ({SEED}), arms trained serially.",
        f"- Shared terse base: {report.get('terse_rows', 0):,} rows from "
        f"`{SRC_KEY}` with its own CoT rows removed -- **identical rows in "
        "both arms**.",
        f"- Slice budget matched on **{budget.get('match_on', MATCH_ON)} "
        f"tokens**: {budget.get('target_tokens', 0):,}.",
        "",
        "## Slice budget (rows differ, tokens match)",
        "",
        "| | ctl: commentary-CoT | raw: prose chunks |",
        "|---|---:|---:|",
    ]
    cot_s = budget.get("cot_slice") or {}
    raw_s = budget.get("raw_slice") or {}
    for title, key, fmt in (("rows", "rows", "{:,}"),
                            ("total tokens", "total_tokens", "{:,}"),
                            ("loss-bearing tokens", "loss_tokens", "{:,}"),
                            ("mean tokens/row", "mean_total_tokens", "{:.0f}")):
        a = cot_s.get(key)
        b = raw_s.get(key)
        lines.append(f"| {title} | " +
                     (fmt.format(a) if isinstance(a, (int, float)) else "--") +
                     " | " +
                     (fmt.format(b) if isinstance(b, (int, float)) else "--") +
                     " |")
    lines += [
        "",
        f"A CoT row spends ~{100 * cot_s.get('prompt_tokens', 0) / max(1, cot_s.get('total_tokens', 1)):.0f}% "
        "of its tokens on the repeated board prompt, which is masked out of the "
        f"loss; at equal total tokens the raw arm therefore sees "
        f"{budget.get('loss_token_ratio', '--')}x the loss-bearing tokens. The "
        "asymmetry favours the raw arm, which is why a LOSE verdict is strong "
        "and a BEAT verdict has to be read with it in mind.",
        "",
        "Raw slice composition (selected chunks):",
        "",
        "| source | chunks | tokens |",
        "|---|---:|---:|",
    ]
    for src, d in sorted((budget.get("raw_slice_per_source") or {}).items(),
                         key=lambda kv: -kv[1]["tokens"]):
        lines.append(f"| {src} | {d['rows']:,} | {d['tokens']:,} |")

    lines += [
        "",
        f"## Wide bench ({games}+{games} games per arm)",
        "",
        "| metric | " + " | ".join(label_of[a] for a in names) + " |",
        "|---|---:|---:|",
        _row("sampled match score (PRIMARY)", "wide_bench", "sampled",
             "match_score", "{:.2f}"),
        _row("sampled completion", "wide_bench", "sampled", "completion_rate"),
        _row("sampled blunder rate", "wide_bench", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "wide_bench", "sampled",
             "severe_blunder_rate"),
        _row("greedy match score", "wide_bench", "greedy", "match_score",
             "{:.2f}"),
        _row("greedy completion", "wide_bench", "greedy", "completion_rate"),
        _row("greedy median forfeit ply", "wide_bench", "greedy",
             "median_forfeit_ply", "{:.0f}"),
        "",
        f"## Always-score argmax bench ({games} games per arm; the shipped policy)",
        "",
        "| metric | " + " | ".join(label_of[a] for a in names) + " |",
        "|---|---:|---:|",
        _row("match score", "wide_bench_argmax", "greedy", "match_score",
             "{:.2f}"),
        _row("completion", "wide_bench_argmax", "greedy", "completion_rate"),
        _row("blunder rate", "wide_bench_argmax", "greedy", "blunder_rate"),
        _row("severe blunders", "wide_bench_argmax", "greedy",
             "severe_blunder_rate"),
        "",
        "Move-quality numbers are survival-confounded: read match and blunder "
        "rates next to completion rate and forfeit ply, never alone.",
        "",
        "## CoT interface (frozen pack) -- diagnostic, NOT a gate",
        "",
        "| metric | " + " | ".join(label_of[a] for a in names) + " |",
        "|---|---:|---:|",
        _iface_row("greedy legal rate", "greedy_legal_rate"),
        _iface_row("greedy format ok", "greedy_format_ok_rate"),
        _iface_row("grounded claim rate", "grounded_claim_rate"),
        _iface_row("avg reason chars", "avg_reason_chars", "{:.0f}"),
        "",
        "The raw arm trains zero CoT rows, so this is the price of dropping "
        "the structured slice from a corpus: the explain mode the app ships is "
        "routed by exactly these numbers (`explain-quality-routing`).",
        "",
        "## Decision",
        "",
    ]
    lines += [f"- {n}." for n in notes]
    lines += [
        "",
        f"Noise band: ~2 SE over {games} games = +-{thr:.2f} on rates and match "
        "score.",
        "",
        "## Supply economics",
        "",
        "| source | raw chunks | raw tokens |",
        "|---|---:|---:|",
    ]
    for src, d in sorted((supply.get("raw") or {}).items(),
                         key=lambda kv: -(kv[1].get("tokens") or 0)):
        lines.append(f"| {src} | {(d.get('rows') or 0):,} | "
                     f"{(d.get('tokens') or 0):,} |")
    lines += [
        f"| **total** | **{(supply.get('raw_total_rows') or 0):,}** | "
        f"**{(supply.get('raw_total_tokens') or 0):,}** |",
        "",
        "Structured supply from the same sources, for comparison:",
        "",
        "| slice | rows |",
        "|---|---:|",
    ]
    for key, d in (supply.get("structured") or {}).items():
        lines.append(f"| `{key}` | {(d.get('rows') or 0):,} |")
    lines += [
        "",
        "The structured corpus is finite and expensive (every row needs a "
        "position replay, a NAG/critique filter, a Stockfish grade and a FEN "
        "dedup, and a whole book survives as a few thousand rows); the raw "
        "corpus above was mined from the same cached sources in about a minute "
        "with no engine at all, and is not close to exhausted -- unmatched "
        "transcripts and books that fail alignment still count.",
        "",
        "## Interactions",
        "",
        "- **Commentary blending (`cot-blend-standard`, `COMMREP_VERDICT.md`)** "
        "-- the repeat-fill ceiling only binds because structured supply is "
        "scarce. " + ("Raw overflow removes that ceiling." if outcome in
                      ("BEAT", "MATCH") else
                      "It still binds: raw chunks are not a substitute."),
        "- **OCR / alignment lane (`pd-books-ocr`)** -- book yield dies to FEN "
        "dedup, not OCR access. " + ("With raw text working, the yield fight is "
                                     "no longer the constraint." if outcome == "BEAT"
                                     else "This verdict reaffirms why the "
                                     "alignment work matters." if outcome == "LOSE"
                                     else "Raw text is a cheap top-up, but "
                                     "alignment still carries the default."),
        "- **Explain mode** -- any corpus without the structured slice gives up "
        "the CoT interface; see the diagnostic table above before dropping it "
        "from production corpora.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "touch chess-trainer/artifacts/.arm-rawtext   # then restart the launcher",
        "```",
        "",
        f"Results JSON: `{RESULTS_PATH.split('chess-trainer/')[-1]}`. Slice "
        f"builder: `chess_trainer/rawtext_pipeline.py` (registry key "
        f"`{SLICE_KEY}`).",
        "",
    ]
    verdict_tables.write(VERDICT_PATH, "\n".join(lines))
    print(f"Verdict -> {VERDICT_PATH}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        return
    campaign = _update_campaign(state="in_progress", arms=[a for a, _, _, _ in ARMS],
                                parent=PARENT_ID, total_rows_nominal=TOTAL)
    print(f"=== rawtext A/B: {' vs '.join(a for a, _, _, _ in ARMS)} "
          f"(parent {PARENT_ID}) ===")

    _seed_pointers()
    pools = _split_source()
    report = _build_corpora(pools)

    steps = report["steps_per_arm"]
    total_steps = sum(steps.values())
    rs = RunStatus(RUN_ID, kind="sft", total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    rs.update(phase="corpora", force=True)

    arms_out: dict[str, dict] = {}
    offset = 0
    for arm, prefix, kind, modes in ARMS:
        status = _train_arm(arm, prefix, modes, steps[arm], offset,
                            total_steps, rs)
        offset += steps[arm]
        arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                         "sampler_path": status["sampler_path"],
                         "slice_kind": kind}

    rs.update(phase="bench", force=True)
    for arm, _, _, _ in ARMS:
        out = arms_out[arm]
        print(f"\nBenching arm {arm} ({out['checkpoint_id']}) ...")
        out["wide_bench"] = _bench(out["checkpoint_id"], out["sampler_path"],
                                   arm, argmax=False)
        out["wide_bench_argmax"] = _bench(out["checkpoint_id"],
                                          out["sampler_path"], arm, argmax=True)
        if WITH_IFACE:
            try:
                out["cot_interface"] = _cot_interface_bench(
                    out["checkpoint_id"], out["sampler_path"])
            except Exception as exc:      # diagnostic only: never fail the run
                print(f"  cot interface diagnostic failed for {arm}: {exc}")
                out["cot_interface"] = {"error": str(exc)}
        _write_json(RESULTS_PATH, {"corpus_report": report, "arms": arms_out,
                                   "parent_id": PARENT_ID})

    thr = _noise_threshold(int(os.environ["WIDE_BENCH_GAMES"]))
    outcome, notes = _decide(arms_out, thr)
    supply = _supply_report()
    _write_verdict(report, arms_out, outcome, notes, supply)
    _write_json(RESULTS_PATH, {
        "corpus_report": report, "arms": arms_out, "parent_id": PARENT_ID,
        "noise_threshold": thr, "outcome": outcome, "notes": notes,
        "supply": supply,
    })

    for arm, _, kind, _ in ARMS:
        out = arms_out[arm]
        wb = out.get("wide_bench") or {}
        prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                 ).get("metrics") or {}
        checkpoints.annotate_checkpoint(
            out["checkpoint_id"],
            label=(f"Raw-text vs commentary A/B arm {arm} (slice={kind}, "
                   f"{report['arms'][arm]['slice_rows']:,} slice rows / "
                   f"{report['arms'][arm]['slice_tokens']['total_tokens']:,} "
                   f"tokens, from {RESUME_FROM}) sampled match "
                   f"{((wb.get('sampled') or {}).get('match_score'))}"),
            metrics={**prior, "rawtext": {
                "arm": arm, "slice_kind": kind,
                "slice_rows": report["arms"][arm]["slice_rows"],
                "slice_tokens": report["arms"][arm]["slice_tokens"],
                "outcome": outcome}})

    _update_campaign(state="done", outcome=outcome,
                     finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rs.finish(f"rawtext A/B complete: {outcome}")
    print(f"\n=== rawtext A/B complete: {outcome} ===")
    for n in notes:
        print(f"  - {n}")


if __name__ == "__main__":
    main()
