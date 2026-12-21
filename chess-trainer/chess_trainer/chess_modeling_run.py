"""
chess_modeling_run.py -- teach the rules directly: the chess-modeling A/B
=========================================================================

Task #492. Legality is the documented wall: unassisted greedy completion sits
at 0%, and every lane that tried to buy it indirectly has closed (cp-loss RL,
legal-action RL, dense traces, perception-in-the-prompt, raw data scale). The
ChessGPT paper's *chess modeling dataset* (section 3.1) is the one subset of
the corpus we already mine that aims at the plausible mechanism directly:
1.9M synthetic python-chess tasks (PGN->FEN, UCI->FEN, legal-move prediction,
board drawing, format conversion) that train a model to *compute* the board
instead of being handed it.

The diagnostic that gates this campaign already ran: the shipped default
scores **0.000 exact on every state-tracking task** and **0.005 legal-set F1**
on the held-out diagnostic (``chess_modeling_eval``, results in
``artifacts/chess_modeling/diag_results.jsonl``). The weakness the paper
attributes to baseline LLMs is real in our engine, so the lane proceeds to
one clean fixed-token-budget A/B.

Design -- a token-matched swap into the production recipe:

* **Parent:** the production default ``commscale5_sft``
  (``commscale5_sft-3e25da17``), continued from its *state* checkpoint.
* **ctl:** the exact production recipe -- the ``egsweep_eg30_dataset_s400000``
  corpus's terse base + its own standard ~8% commentary-CoT slice (400k rows).
* **mod:** the SAME corpus, with terse rows removed from the shared shuffled
  pool until the removed rows' **total tokens** match the modeling slice's,
  and the modeling slice (``chess_modeling_v1`` rows, corpus-proportional
  task mix) blended in. The CoT slice is identical in both arms (it is the
  recipe standard, not the variable). Fixed total token budget; rows differ.
* Matching on tokens, not rows, is the honest budget: a terse row is ~150
  tokens with ~5 loss-bearing, a modeling row is longer with a mostly
  loss-bearing completion, so at matched total tokens the mod arm sees far
  more loss-bearing tokens. That asymmetry is reported in the verdict; it
  makes a LOSE strong and a FOLD one to read with care.
* Arms train serially -- identical hyperparameters, shuffle seed, LoRA rank
  128, one epoch. Modeling rows are NOT a serving interface: both arms
  declare ``terse,cot`` (both carry the standard CoT slice); nothing new is
  advertised to the registry.

**Pre-registered decision rule** (recorded in the campaign doc at launch,
before any training):

1. Primary: wide-bench **sampled match score** (the only instrument proven to
   predict Elo, next to completion).
2. Guards: the always-score **argmax match score** (the shipped policy) and
   **sampled completion rate** (survival discipline).
3. Noise band: ~2 SE at the bench's game count (+-0.14 at 50 games).

   * **FOLD** -- mod beats ctl on the primary beyond noise and trips no
     guard: the modeling slice joins the standard recipe (a dose sweep gets
     spec'd as follow-up work, not run here).
   * **MATCH** -- all axes inside the noise band: the lane CLOSES. Scaling up
     is explicitly not the answer (the data-scale lane's lesson); the
     diagnostic transfer numbers get recorded as the mechanism's epitaph.
   * **LOSE** -- ctl beats mod beyond noise on the primary, or mod trips a
     guard without winning the primary: the lane closes hard.

The held-out state-tracking diagnostic is scored on BOTH arms after training
-- it is the mechanism probe (did state tracking move? did it transfer?),
never a verdict axis.

No arm is promoted to serving default here; that is the Elo ladder's job.

Launch (arm-file guarded, like every one-shot trainer in this repo)::

    touch chess-trainer/artifacts/.arm-chessmodeling
    # then restart the launcher workflow

Once in flight (campaign doc says ``in_progress``) a restart resumes WITHOUT
the arm file; only a fresh campaign needs arming.

Env (all defaulted):
  CHESSMODELING_TOTAL_ROWS  400000   control budget (terse base + 8% CoT)
  COT_FRACTION              0.08     the standard blend fraction
  CHESSMODELING_SRC_KEY     egsweep_eg30_dataset_s400000
  CHESSMODELING_SLICE_KEY   chess_modeling_v1
  CHESSMODELING_FRACTION    0.10     modeling slice, fraction of ctl TOTAL tokens
  RESUME_FROM_POINTER       commscale5_sft
  PARENT_ID                 commscale5_sft-3e25da17
  LORA_RANK                 128      must match the lineage
  WIDE_BENCH_GAMES          50       per-arm final gate
  SFT_BATCH_SIZE            128
  RUN_ID                    chessmodeling
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "CHESSMODELING_TOTAL_ROWS": "400000",
    "COT_FRACTION":             "0.08",
    "CHESSMODELING_SRC_KEY":    "egsweep_eg30_dataset_s400000",
    "CHESSMODELING_SLICE_KEY":  "chess_modeling_v1",
    "CHESSMODELING_FRACTION":   "0.10",
    "RESUME_FROM_POINTER":      "commscale5_sft",
    "PARENT_ID":                "commscale5_sft-3e25da17",
    "LORA_RANK":                "128",
    "WIDE_BENCH_GAMES":         "50",
    "SFT_BATCH_SIZE":           "128",
    "SFT_EPOCHS":               "1",
    "SFT_BENCH_EVERY":          "500",
    "SFT_CHECKPOINT_EVERY":     "250",
    "RUN_ID":                   "chessmodeling",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
os.environ.pop("CKPT_PREFIX", None)
os.environ.pop("COT_FILL", None)

ART          = "chess-trainer/artifacts"
ARM_FILE     = f"{ART}/.arm-chessmodeling"
TOTAL        = int(os.environ["CHESSMODELING_TOTAL_ROWS"])
FRACTION     = float(os.environ["COT_FRACTION"])
MOD_FRACTION = float(os.environ["CHESSMODELING_FRACTION"])
SRC_KEY      = os.environ["CHESSMODELING_SRC_KEY"]
SLICE_KEY    = os.environ["CHESSMODELING_SLICE_KEY"]
RESUME_FROM  = os.environ["RESUME_FROM_POINTER"]
PARENT_ID    = os.environ["PARENT_ID"]
BATCH        = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID       = os.environ["RUN_ID"]
SEED         = 492           # one seed for every shuffle: identical geometry

COT_ROWS   = int(round(FRACTION * TOTAL))
TERSE_ROWS = TOTAL - COT_ROWS

# (arm, checkpoint prefix, declared play modes)
ARMS: list[tuple[str, str, str]] = [
    ("ctl", "cmc_", "terse,cot"),
    ("mod", "cmm_", "terse,cot"),
]

CAMPAIGN_PATH = f"{ART}/chessmodeling_campaign.json"
SRC_PATH      = f"{ART}/{SRC_KEY}.jsonl"
TERSE_POOL    = f"{ART}/chessmodeling_terse_pool.jsonl"
COT_POOL      = f"{ART}/chessmodeling_cot_pool.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/chessmodeling_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/CHESSMODELING_VERDICT.md"

PREREG = {
    "primary": "wide_bench sampled match_score (mod - ctl)",
    "guards": ["wide_bench_argmax greedy match_score",
               "wide_bench sampled completion_rate"],
    "noise_band": "2*sqrt(0.25/games) (~0.14 at 50 games)",
    "FOLD": ("mod wins the primary beyond noise with no guard tripped -> the "
             "modeling slice joins the standard recipe; a dose sweep is "
             "follow-up work, not run in this campaign"),
    "MATCH": ("all axes inside the noise band -> lane CLOSED; scaling the "
              "slice up is pre-declared NOT to be the next step (data-scale "
              "lane lesson); diagnostic transfer recorded for the record"),
    "LOSE": ("ctl wins the primary beyond noise, or mod trips a guard without "
             "winning the primary -> lane closed hard"),
    "diagnostic": ("chess_modeling_eval state-tracking scores on both arms "
                   "are a mechanism probe only, NEVER a verdict axis"),
    "baseline_diag": {"state_tracking_exact": 0.0, "legal_set_f1": 0.0053,
                      "conversion_exact": 0.0761,
                      "label": "shipped_default 2026-08-08"},
}

from chess_trainer import checkpoints            # noqa: E402
from chess_trainer import dataset_registry       # noqa: E402
from chess_trainer import verdict_tables         # noqa: E402
from chess_trainer.run_status import RunStatus   # noqa: E402
from chess_trainer import chess_modeling_pipeline as cm_pipe  # noqa: E402


def _corpus_path(arm: str) -> str:
    return f"{ART}/chessmodeling_{arm}_dataset.jsonl"


# --------------------------------------------------------------------------- #
# small helpers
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
    with open(path) as f:
        return sum(1 for ln in f if ln.strip())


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


def _get_tokenizer():
    from transformers import AutoTokenizer
    from chess_trainer.config import CONFIG
    return AutoTokenizer.from_pretrained(CONFIG.model_name)


def _token_lens(tok, rows: list[dict]) -> tuple[list[int], list[int]]:
    p = [len(x) for x in tok([r.get("prompt", "") for r in rows],
                             add_special_tokens=False)["input_ids"]]
    c = [len(x) for x in tok([r.get("completion", "") for r in rows],
                             add_special_tokens=False)["input_ids"]]
    return p, c


def _token_stats(tok, rows: list[dict]) -> dict:
    p, c = _token_lens(tok, rows)
    n = max(1, len(rows))
    return {"rows": len(rows), "prompt_tokens": sum(p), "loss_tokens": sum(c),
            "total_tokens": sum(p) + sum(c),
            "mean_total_tokens": round((sum(p) + sum(c)) / n, 1),
            "mean_loss_tokens": round(sum(c) / n, 1)}


# --------------------------------------------------------------------------- #
# Phase 1: seed per-arm state pointers from the shared parent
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
            print(f"[1/6] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/6] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: split the source corpus into shared terse base + its CoT slice
# --------------------------------------------------------------------------- #
def _split_source() -> dict:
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
        raise SystemExit(f"Source corpus {SRC_KEY!r} could not be pulled.")
    terse, cot = [], []
    with open(SRC_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            (cot if _is_cot_row(json.loads(line)) else terse).append(line)
    if len(terse) < TERSE_ROWS or len(cot) < COT_ROWS:
        raise SystemExit(f"pool short: {len(terse):,} terse / {len(cot):,} CoT.")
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
# Phase 3+4: size the modeling slice and build both corpora
# --------------------------------------------------------------------------- #
def _build_corpora(pools: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and all(os.path.exists(_corpus_path(a)) for a, _, _ in ARMS):
        ok = all(_count_rows(_corpus_path(a)) ==
                 (report.get("arms", {}).get(a, {}) or {}).get("rows")
                 for a, _, _ in ARMS)
        if ok:
            print("[3/6] Arm corpora already built; skipping.")
            return report

    with open(TERSE_POOL) as f:
        terse = [ln.strip() for ln in f if ln.strip()][:TERSE_ROWS]
    with open(COT_POOL) as f:
        cot_lines = [ln.strip() for ln in f if ln.strip()][:COT_ROWS]

    tr, _ = cm_pipe.ensure_slices()
    with open(cm_pipe.TRAIN_PATH) as f:
        mod_pool = [json.loads(ln) for ln in f if ln.strip()]

    tok = _get_tokenizer()
    print("[3/6] token accounting ...", flush=True)
    terse_rows_obj = [json.loads(ln) for ln in terse]
    tp, tc = _token_lens(tok, terse_rows_obj)
    terse_tok = [a + b for a, b in zip(tp, tc)]
    cot_stats = _token_stats(tok, [json.loads(ln) for ln in cot_lines])
    ctl_total = sum(terse_tok) + cot_stats["total_tokens"]
    target = int(MOD_FRACTION * ctl_total)

    # Select modeling rows (pool order is already a seeded shuffle from the
    # pipeline; keep corpus-proportional mix by taking a prefix) up to target.
    mp, mc = _token_lens(tok, mod_pool)
    mod_rows, running = [], 0
    for r, a, b in zip(mod_pool, mp, mc):
        cost = a + b
        if running + cost > target and mod_rows:
            if abs(running + cost - target) < abs(running - target):
                mod_rows.append(r)
                running += cost
            break
        mod_rows.append(r)
        running += cost
    if running < 0.9 * target:
        raise SystemExit(f"modeling slice too small: {running:,} < {target:,} tokens")
    mod_stats = _token_stats(tok, mod_rows)

    # Remove terse rows (from the tail of the shared shuffled pool) until the
    # removed total tokens match the modeling slice's.
    removed_tok, keep_n = 0, len(terse)
    while keep_n > 0 and removed_tok < mod_stats["total_tokens"]:
        keep_n -= 1
        removed_tok += terse_tok[keep_n]
    terse_mod = terse[:keep_n]
    removed_stats = {"rows": len(terse) - keep_n, "total_tokens": removed_tok}

    arms_meta: dict[str, dict] = {}
    for arm, _, modes in ARMS:
        if arm == "ctl":
            rows = list(terse) + list(cot_lines)
            slice_stats = None
        else:
            rows = (list(terse_mod) + list(cot_lines)
                    + [json.dumps({k: r[k] for k in ("prompt", "completion", "task")},
                                  allow_nan=False) for r in mod_rows])
            slice_stats = mod_stats
        random.Random(SEED).shuffle(rows)
        path = _corpus_path(arm)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
        params = {
            "arm": arm, "modes": modes, "rows": len(rows),
            "terse_rows": len(terse) if arm == "ctl" else len(terse_mod),
            "cot_rows": len(cot_lines),
            "modeling_rows": 0 if arm == "ctl" else len(mod_rows),
            "modeling_tokens": None if arm == "ctl" else slice_stats,
            "removed_terse": None if arm == "ctl" else removed_stats,
            "shuffle_seed": SEED, "terse_source_key": SRC_KEY,
            "slice_source_key": None if arm == "ctl" else SLICE_KEY,
        }
        meta_path = path.replace(".jsonl", ".meta.json")
        _write_json(meta_path, {"rows": len(rows), "params": params})
        dataset_registry.push(f"chessmodeling_{arm}_dataset_s{len(rows)}", path,
                              meta_path, rows=len(rows), exhausted=False,
                              params=params)
        arms_meta[arm] = params
        print(f"  arm {arm}: {params['terse_rows']:,} terse + "
              f"{params['cot_rows']:,} CoT + {params['modeling_rows']:,} "
              f"modeling rows = {len(rows):,} rows")

    mod_mix: dict[str, int] = {}
    for r in mod_rows:
        mod_mix[r["task"]] = mod_mix.get(r["task"], 0) + 1
    report = {
        "total_rows_nominal": TOTAL, "cot_fraction": FRACTION,
        "mod_fraction_of_total_tokens": MOD_FRACTION,
        "ctl_total_tokens": ctl_total, "target_slice_tokens": target,
        "modeling_slice": mod_stats, "modeling_slice_task_mix": mod_mix,
        "removed_terse": removed_stats,
        "cot_slice": cot_stats,
        "loss_token_note": (
            "terse rows carry ~5 loss tokens each; modeling completions are "
            "mostly loss-bearing, so at matched TOTAL tokens the mod arm sees "
            "far more loss-bearing tokens -- reported, favours mod, makes a "
            "LOSE strong and a FOLD one to read carefully"),
        **pools,
        "arms": arms_meta,
        "steps_per_arm": {a: (arms_meta[a]["rows"] + BATCH - 1) // BATCH
                          for a, _, _ in ARMS},
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 5: train serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, modes: str, steps: int, step_offset: int,
               total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/chessmodeling_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/6] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    for e in checkpoints.list_checkpoints(include_archived=True):
        rec = (e.get("metrics") or {}).get("chessmodeling") or {}
        if rec.get("arm") == arm and e.get("sampler_path"):
            print(f"[5/6] Arm {arm} already trained per registry ({e['id']}).")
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
        "SFT_RESUME":       "1",
        "SFT_MODES":        modes,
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
# Phase 6: benches + diagnostic
# --------------------------------------------------------------------------- #
def _bench(ckpt_id: str, sampler_path: str, arm: str, *, argmax: bool) -> dict | None:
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


def _diag(ckpt_id: str, sampler_path: str, arm: str) -> dict:
    """State-tracking diagnostic -- the mechanism probe, never a gate."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("chess_modeling_diag")
    if existing:
        print(f"  diagnostic already annotated on {ckpt_id}; skipping.")
        return existing
    from chess_trainer.chess_modeling_eval import score_sampler
    report = score_sampler(sampler_path, f"chessmodeling_{arm}")
    slim = {k: report[k] for k in
            ("state_tracking_exact", "legal_set_f1", "conversion_exact",
             "rows", "label")}
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "chess_modeling_diag": slim})
    return slim


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def _noise_threshold(games: int) -> float:
    return 2 * (0.25 / max(games, 1)) ** 0.5


def _metric(arms_out: dict, arm: str, bench: str, pol: str, key: str) -> float:
    v = ((arms_out[arm].get(bench) or {}).get(pol) or {}).get(key)
    return float("nan") if v is None else float(v)


def _decide(arms_out: dict, thr: float) -> tuple[str, list[str]]:
    notes: list[str] = []
    gaps = {
        "sampled match (primary)": (
            _metric(arms_out, "mod", "wide_bench", "sampled", "match_score")
            - _metric(arms_out, "ctl", "wide_bench", "sampled", "match_score")),
        "argmax match (shipped policy)": (
            _metric(arms_out, "mod", "wide_bench_argmax", "greedy", "match_score")
            - _metric(arms_out, "ctl", "wide_bench_argmax", "greedy", "match_score")),
        "sampled completion (survival)": (
            _metric(arms_out, "mod", "wide_bench", "sampled", "completion_rate")
            - _metric(arms_out, "ctl", "wide_bench", "sampled", "completion_rate")),
    }
    for label, g in gaps.items():
        notes.append(f"{label}: mod - ctl = "
                     + (f"{g:+.3f}" if g == g else "unmeasured")
                     + f" (noise band +-{thr:.2f})")
    primary = gaps["sampled match (primary)"]
    guards = {k: v for k, v in gaps.items() if k != "sampled match (primary)"}
    if primary != primary:
        notes.append("primary axis unmeasured -- reported as MATCH pending re-bench")
        return "MATCH", notes
    failed = [k for k, v in guards.items() if v == v and v <= -thr]
    if primary >= thr and not failed:
        notes.append("modeling data wins the primary beyond noise with no "
                     "guard tripped -> FOLD")
        return "FOLD", notes
    if primary <= -thr:
        notes.append("control wins the primary beyond noise -> LOSE")
        return "LOSE", notes
    if failed:
        notes.append("mod does not win the primary and is worse beyond noise "
                     f"on: {', '.join(failed)} -> LOSE")
        return "LOSE", notes
    notes.append("every axis inside the noise band -> MATCH (lane closes; "
                 "scaling up is pre-declared not to be the answer)")
    return "MATCH", notes


def _write_verdict(report: dict, arms_out: dict, outcome: str,
                   notes: list[str]) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    names = [a for a, _, _ in ARMS]
    label_of = {"ctl": "ctl (production recipe)",
                "mod": "mod (+ modeling slice)"}

    def _row(title, bench, pol, key, fmt="{:.0%}"):
        cells = []
        for a in names:
            v = _metric(arms_out, a, bench, pol, key)
            cells.append(fmt.format(v) if v == v else "--")
        return f"| {title} | " + " | ".join(cells) + " |"

    def _diag_row(title, key, fmt="{:.3f}"):
        cells = []
        for a in names:
            v = (arms_out[a].get("chess_modeling_diag") or {}).get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "--")
        return f"| {title} | " + " | ".join(cells) + " |"

    decision = {
        "FOLD": ("**The modeling slice joins the standard recipe.** Spec a "
                 "dose sweep as follow-up (this campaign ran one dose only)."),
        "MATCH": ("**Lane closed.** State-tracking data at this dose does not "
                  "move the instruments that predict Elo. Scaling the slice up "
                  "is pre-declared NOT to be the next step -- that is the "
                  "data-scale lane's lesson. The diagnostic transfer numbers "
                  "below are the mechanism's record."),
        "LOSE": ("**Lane closed hard.** The modeling slice actively costs "
                 "playing strength at matched token budget."),
    }[outcome]

    ms = report.get("modeling_slice") or {}
    lines = [
        "# Direct rules-teaching: the chess-modeling data A/B (task #492)",
        "",
        f"**Outcome: {outcome}.** {decision}",
        "",
        "## What was tested",
        "",
        "The ChessGPT paper's synthetic *chess modeling* subset (1.9M "
        "python-chess tasks: PGN->FEN, UCI->FEN, legal-move prediction, board "
        "drawing, move-format conversion) was blended into the production "
        "recipe at a fixed total-token budget, displacing token-matched terse "
        "rows. The standard ~8% commentary-CoT slice is identical in both "
        "arms. Training-side only: zero serving cost.",
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state; "
        f"1 epoch, rank {os.environ['LORA_RANK']}, batch {BATCH}, shuffle "
        f"seed {SEED}, arms trained serially.",
        f"- Modeling slice: {ms.get('rows', 0):,} rows / "
        f"{ms.get('total_tokens', 0):,} tokens "
        f"(~{100 * MOD_FRACTION:.0f}% of the control's total tokens), "
        "corpus-proportional task mix.",
        f"- Displaced terse rows: {(report.get('removed_terse') or {}).get('rows', 0):,} "
        f"({(report.get('removed_terse') or {}).get('total_tokens', 0):,} tokens).",
        "",
        "Loss-token asymmetry (reported, favours mod): terse rows carry ~5 "
        "loss tokens each; modeling completions are mostly loss-bearing. A "
        "LOSE is therefore strong; a FOLD must be read with this in mind.",
        "",
        "## Pre-registered decision rule",
        "",
    ]
    lines += [f"- **{k}**: {v}" for k, v in PREREG.items()
              if k not in ("baseline_diag",)]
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
        "",
        f"## Always-score argmax bench ({games} games per arm; shipped policy)",
        "",
        "| metric | " + " | ".join(label_of[a] for a in names) + " |",
        "|---|---:|---:|",
        _row("match score", "wide_bench_argmax", "greedy", "match_score",
             "{:.2f}"),
        _row("completion", "wide_bench_argmax", "greedy", "completion_rate"),
        _row("blunder rate", "wide_bench_argmax", "greedy", "blunder_rate"),
        "",
        "Move-quality numbers are survival-confounded: read them next to "
        "completion rate, never alone.",
        "",
        "## State-tracking diagnostic (mechanism probe -- NEVER a gate)",
        "",
        "Shipped-default baseline (pre-campaign): state-tracking exact "
        f"{PREREG['baseline_diag']['state_tracking_exact']:.3f}, legal-set F1 "
        f"{PREREG['baseline_diag']['legal_set_f1']:.3f}, conversion exact "
        f"{PREREG['baseline_diag']['conversion_exact']:.3f}.",
        "",
        "| metric | " + " | ".join(label_of[a] for a in names) + " |",
        "|---|---:|---:|",
        _diag_row("state-tracking exact", "state_tracking_exact"),
        _diag_row("legal-move set F1", "legal_set_f1"),
        _diag_row("conversion exact", "conversion_exact"),
        "",
        "Reading: if mod's diagnostic moved but the bench did not, "
        "state-tracking competence does not transfer to legality in play -- "
        "the honest risk this campaign was designed to price.",
        "",
        "## Decision",
        "",
    ]
    lines += [f"- {n}." for n in notes]
    lines += [
        "",
        f"Noise band: ~2 SE over {games} games = +-{thr:.2f}.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "touch chess-trainer/artifacts/.arm-chessmodeling   # then restart the launcher",
        "```",
        "",
        f"Results JSON: `{RESULTS_PATH.split('chess-trainer/')[-1]}`. Slice "
        f"builder: `chess_trainer/chess_modeling_pipeline.py` (registry keys "
        f"`{SLICE_KEY}`, `{cm_pipe.HOLDOUT_KEY}`); diagnostic: "
        "`chess_trainer/chess_modeling_eval.py`.",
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
    _update_campaign(state="in_progress", arms=[a for a, _, _ in ARMS],
                     parent=PARENT_ID, total_rows_nominal=TOTAL,
                     prereg=PREREG)
    print(f"=== chess-modeling A/B: ctl vs mod (parent {PARENT_ID}) ===")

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
    for arm, prefix, modes in ARMS:
        status = _train_arm(arm, prefix, modes, steps[arm], offset,
                            total_steps, rs)
        offset += steps[arm]
        arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                         "sampler_path": status["sampler_path"]}

    rs.update(phase="bench", force=True)
    for arm, _, _ in ARMS:
        out = arms_out[arm]
        print(f"\nBenching arm {arm} ({out['checkpoint_id']}) ...")
        out["wide_bench"] = _bench(out["checkpoint_id"], out["sampler_path"],
                                   arm, argmax=False)
        out["wide_bench_argmax"] = _bench(out["checkpoint_id"],
                                          out["sampler_path"], arm, argmax=True)
        try:
            out["chess_modeling_diag"] = _diag(out["checkpoint_id"],
                                               out["sampler_path"], arm)
        except Exception as exc:          # diagnostic only: never fail the run
            print(f"  diagnostic failed for {arm}: {exc}")
            out["chess_modeling_diag"] = {"error": str(exc)}
        _write_json(RESULTS_PATH, {"corpus_report": report, "arms": arms_out,
                                   "parent_id": PARENT_ID, "prereg": PREREG})

    thr = _noise_threshold(int(os.environ["WIDE_BENCH_GAMES"]))
    outcome, notes = _decide(arms_out, thr)
    _write_verdict(report, arms_out, outcome, notes)
    _write_json(RESULTS_PATH, {
        "corpus_report": report, "arms": arms_out, "parent_id": PARENT_ID,
        "prereg": PREREG, "noise_threshold": thr, "outcome": outcome,
        "notes": notes,
    })

    for arm, _, _ in ARMS:
        out = arms_out[arm]
        wb = out.get("wide_bench") or {}
        prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                 ).get("metrics") or {}
        checkpoints.annotate_checkpoint(
            out["checkpoint_id"],
            label=(f"Chess-modeling A/B arm {arm} "
                   f"(modeling rows {report['arms'][arm]['modeling_rows']:,}, "
                   f"from {RESUME_FROM}) sampled match "
                   f"{((wb.get('sampled') or {}).get('match_score'))}"),
            metrics={**prior, "chessmodeling": {
                "arm": arm,
                "modeling_rows": report["arms"][arm]["modeling_rows"],
                "outcome": outcome}})

    _update_campaign(state="done", outcome=outcome,
                     finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rs.finish(f"chess-modeling A/B complete: {outcome}")
    print(f"\n=== chess-modeling A/B complete: {outcome} ===")
    for n in notes:
        print(f"  - {n}")


if __name__ == "__main__":
    main()
