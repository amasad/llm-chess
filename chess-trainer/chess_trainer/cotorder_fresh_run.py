"""
cotorder_fresh_run -- does commentary-FIRST teaching help a model that starts
from scratch? (task #479)
=============================================================================

The placement A/B settled ordering **for continuations**: three arms trained
the identical row multiset and neither a commentary-first stage nor a
front-weighted decaying dose beat plain interleaving. But every one of those
arms continued from a parent that had already absorbed ~8% interleaved
commentary across its whole lineage -- a commentary-first block on such a
parent is a tail on a saturated model, not an *initialization*. Whether
commentary-first is a better STARTING curriculum for a fresh base was parked
open, not closed.

This campaign answers it. Three arms, all from a fresh ``Qwen/Qwen3-8B``:

``inter``   uniform shuffle (the production default)
``staged``  all CoT rows first, then all terse rows
``front``   linearly decaying CoT density across 20 segments

Same rows in all three (proven by an order-independent multiset digest --
the campaign hard-fails on a mismatch), same token budget, same steps, and
``SFT_SHUFFLE=0`` so the file's order IS the training order.

Not a drop-in re-run of the continuation A/B: from-scratch models sit on the
bench floor (sampled match 0.04 at 10M rows), so the budget is 1M rows/arm
and the primary metric is **sampled completion + move-level legality**, with
match score secondary. The decision rule, noise band and escalation trigger
are pre-registered in ``docs/research/COTORDER_FRESH_PREREG.md`` -- written
before the first arm trained; this driver only executes it.

The ``staged`` arm trains as TWO consecutive runs (CoT stage, then terse
stage) under one checkpoint prefix, so its commentary stage is benched at the
stage boundary before terse training begins. Constant LR (no schedule) makes
the split schedule-neutral, and optimizer state carries through the resume.

Run it (arm-file-guarded launcher; restart-proof)::

    touch chess-trainer/artifacts/.arm-cotfresh
    # restart the "CoT Order Fresh" workflow

Env (defaults in ``_DEFAULTS``):
  COTFRESH_TOTAL_ROWS    1000000   rows per arm
  COT_FRACTION           0.08      the settled dose
  COT_KEY                commentary_cot_cp15_v3   (108k unique >= 80k budget)
  GENERAL_OFFSET_ROWS    42720000  fresh tail, past every prior lineage
  COTFRESH_ARMS          inter,staged,front
  WIDE_BENCH_GAMES       50        final gate per arm
  COTFRESH_STAGE_GAMES   20        descriptive stage-boundary bench
  COTFRESH_ESCALATE      1         allow the pre-registered escalation
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

NAME = os.environ.get("COTFRESH_NAME", "cotfresh")

_DEFAULTS = {
    "COTFRESH_TOTAL_ROWS":  "1000000",
    "COTFRESH_ARMS":        "inter,staged,front",
    "COTFRESH_SEED":        "479",
    "COTFRESH_SEGMENTS":    "20",
    "COTFRESH_STAGE_GAMES": "20",
    "COTFRESH_ESCALATE":    "1",
    "COTFRESH_ESCALATE_GAMES": "150",
    "COT_FRACTION":         "0.08",
    "COT_KEY":              "commentary_cot_cp15_v3",
    "COT_FILL":             "none",      # unique rows only: no repeat, no raw
    "GENERAL_OFFSET_ROWS":  "42720000",
    "MODEL_NAME":           "Qwen/Qwen3-8B",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "1000",
    "SFT_CHECKPOINT_EVERY": "250",
    "SFT_SHUFFLE":          "0",         # file order IS the curriculum
    "WIDE_BENCH_GAMES":     "50",
    "RUN_ID":               f"{NAME}_campaign",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

# Namespace prodmix's shared corpus/campaign helpers to this campaign before
# importing it (they read env at import): pure general tail, no endgame slice.
os.environ["PRODMIX_NAME"] = NAME
os.environ["PRODMIX_EG_FRACTION"] = "0"
os.environ.setdefault("PRODMIX_TOTAL_ROWS", os.environ["COTFRESH_TOTAL_ROWS"])
# The orchestrator itself must NOT run under a checkpoint namespace: each arm's
# prefix is passed explicitly to its trainer subprocess.
os.environ.pop("CKPT_PREFIX", None)

ART           = "chess-trainer/artifacts"
DOCS          = "chess-trainer/docs/research"
CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
RESULTS_PATH  = f"{DOCS}/cotorder_fresh_results.json"
VERDICT_PATH  = f"{DOCS}/COTORDER_FRESH_VERDICT.md"
PREREG_PATH   = f"{DOCS}/COTORDER_FRESH_PREREG.md"

TOTAL       = int(os.environ["COTFRESH_TOTAL_ROWS"])
ARMS        = tuple(a.strip() for a in os.environ["COTFRESH_ARMS"].split(",") if a.strip())
SEED        = int(os.environ["COTFRESH_SEED"])
SEGMENTS    = int(os.environ["COTFRESH_SEGMENTS"])
COT_FRAC    = float(os.environ["COT_FRACTION"])
COT_KEY     = os.environ["COT_KEY"]
MODEL       = os.environ["MODEL_NAME"]
RANK        = int(os.environ["LORA_RANK"])
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID      = os.environ["RUN_ID"]
STAGE_GAMES = int(os.environ["COTFRESH_STAGE_GAMES"])
ESCALATE    = os.environ["COTFRESH_ESCALATE"] != "0"
ESC_GAMES   = int(os.environ["COTFRESH_ESCALATE_GAMES"])
CONTROL     = "inter"

N_COT   = int(round(COT_FRAC * TOTAL))
N_TERSE = TOTAL - N_COT

from chess_trainer import consumption_ledger          # noqa: E402
from chess_trainer import prodmix_run as pm            # noqa: E402
from chess_trainer import bench_lanes                  # noqa: E402
from chess_trainer import checkpoints                  # noqa: E402
from chess_trainer import cot_blend                    # noqa: E402
from chess_trainer import cot_guard                    # noqa: E402
from chess_trainer import cot_placement as place       # noqa: E402
from chess_trainer import verdict_tables               # noqa: E402
from chess_trainer.run_status import RunStatus         # noqa: E402

ARM_FILE = pm.ARM_FILE          # artifacts/.arm-cotfresh


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def _arm_paths(arm: str) -> dict:
    """Every per-arm path. ``staged`` also owns its two stage corpora."""
    return {
        "prefix":   f"cf{arm}_",
        "corpus":   f"{ART}/{NAME}_{arm}_dataset.jsonl",
        "stage_a":  f"{ART}/{NAME}_{arm}_stage_a.jsonl",
        "stage_b":  f"{ART}/{NAME}_{arm}_stage_b.jsonl",
        "status":   f"{ART}/{NAME}_{arm}_sft_status.json",
        "status_a": f"{ART}/{NAME}_{arm}_a_sft_status.json",
        "run_id":   f"{NAME}_{arm}_sft",
        "run_id_a": f"{NAME}_{arm}_a_sft",
    }


# --------------------------------------------------------------------------- #
# Phase 1: build the three corpora from ONE pool (+ the digest gate)
# --------------------------------------------------------------------------- #
def _est_tokens(lines: list[str]) -> int:
    """Cheap character-based token estimate (~3.7 chars/token).

    Exact token counts are irrelevant here: the arms are the same multiset, so
    their budgets are equal by construction and the digest proves it. This
    number exists only to document the CoT slice's token *share*.
    """
    return int(sum(len(ln) for ln in lines) / 3.7)


def _build_corpora(rs: RunStatus) -> dict:
    campaign = pm._read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and all(os.path.exists(_arm_paths(a)["corpus"]) for a in ARMS):
        if all(pm._count_rows(_arm_paths(a)["corpus"]) == TOTAL for a in ARMS):
            # Resuming into training: recover the interval these corpora were
            # built from, so the completed run advances the mark.
            consumption_ledger.declare_reused(
                [_arm_paths(a)["corpus"] for a in ARMS], report,
                rows=N_TERSE, label=NAME)
            print(f"[1/5] Corpora already built ({TOTAL:,} rows x {len(ARMS)} "
                  "arms); skipping.")
            return report

    # This arm shares prodmix's cache helpers but not its builder, so it
    # reconciles the offset itself: the ledger's mark wins over the constant.
    pm.GEN_OFFSET = consumption_ledger.campaign_offset(
        pm.GEN_OFFSET, rows=N_TERSE, label=NAME,
        corpora=[_arm_paths(a)["corpus"] for a in ARMS])

    print(f"[1/5] Building ONE pool -> {len(ARMS)} orderings: {N_TERSE:,} terse "
          f"rows [{pm.GEN_OFFSET:,}, +{N_TERSE:,}) + {N_COT:,} CoT rows "
          f"({COT_FRAC:.0%}, {COT_KEY}) ...")
    rs.update(phase="build_corpus", force=True)

    # --- terse pool: a fresh tail of the shared general cache ---------------
    cache_path = pm._general_cache_path(pm.GEN_OFFSET + N_TERSE)
    terse: list[str] = []
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= pm.GEN_OFFSET + N_TERSE:
                break
            if i >= pm.GEN_OFFSET:
                terse.append(line)
            i += 1
    if len(terse) < N_TERSE:
        raise SystemExit(f"Terse tail came up short: {len(terse):,} < {N_TERSE:,}.")

    # --- CoT pool: unique rows only -----------------------------------------
    slice_path = f"{ART}/{NAME}_cot_slice.jsonl"
    available = cot_blend.pull_cot_slice(COT_KEY, slice_path)
    if available < N_COT:
        raise SystemExit(
            f"CoT slice {COT_KEY!r} has {available:,} rows < the {N_COT:,}-row "
            "budget. Repeating or raw-padding rows would weaken the "
            "same-multiset claim -- pick a bigger slice or a smaller budget "
            "explicitly (see the pre-registration).")
    cot = place.read_rows(slice_path)[:N_COT]
    non_cot = sum(1 for r in cot if not place.is_cot_row(r))
    if non_cot:
        raise SystemExit(f"{non_cot:,} rows in {COT_KEY!r} are not CoT rows "
                         "(no <move> tag); refusing to mislabel the blend.")

    # --- the three orderings of that one pool -------------------------------
    digests, densities = {}, {}
    for arm in ARMS:
        p = _arm_paths(arm)
        rows = place.order_rows(terse, cot, arm, seed=SEED, segments=SEGMENTS)
        if len(rows) != TOTAL:
            raise SystemExit(f"arm {arm}: {len(rows):,} rows != {TOTAL:,}")
        place.write_rows(p["corpus"], rows)
        digests[arm] = place.multiset_digest(rows)
        densities[arm] = place.density_report(rows, SEGMENTS)
        if arm == "staged":
            a, b = place.staged_stages(terse, cot, seed=SEED)
            place.write_rows(p["stage_a"], a)
            place.write_rows(p["stage_b"], b)
            stage_digest = place.multiset_digest(a + b)
            if stage_digest != digests[arm]:
                raise SystemExit(
                    "staged stages do not reconstitute the staged corpus "
                    f"({stage_digest[:12]} != {digests[arm][:12]}).")
            if any(not place.is_cot_row(r) for r in a):
                raise SystemExit("stage A must be pure CoT rows.")
            if any(place.is_cot_row(r) for r in b):
                raise SystemExit("stage B must be pure terse rows.")
        print(f"  {arm:7s} {len(rows):,} rows, CoT share by segment: "
              f"{densities[arm]['first_segment_share']:.3f} (first) -> "
              f"{densities[arm]['last_segment_share']:.3f} (last), "
              f"digest {digests[arm][:12]}")

    # --- THE GATE: identical row multiset across every arm ------------------
    unique = set(digests.values())
    if len(unique) != 1:
        raise SystemExit(
            "DIGEST GATE FAILED -- the arms are not the same row multiset: "
            + ", ".join(f"{a}={d[:12]}" for a, d in digests.items()))
    print(f"  digest gate PASSED: all {len(ARMS)} arms are the identical "
          f"{TOTAL:,}-row multiset ({unique.pop()[:16]}).")

    tok_terse, tok_cot = _est_tokens(terse), _est_tokens(cot)
    report = {
        "total_rows": TOTAL,
        "terse_rows": N_TERSE,
        "cot_rows": N_COT,
        "cot_fraction": round(N_COT / TOTAL, 4),
        "cot_key": COT_KEY,
        "cot_slice_available": available,
        "cot_fill": "unique",     # no repeat, no raw overflow (asserted above)
        "general_offset": pm.GEN_OFFSET,
        "min_depth": pm.MIN_DEPTH,
        "endgame_rows": 0,        # deviation, recorded in the pre-registration
        "seed": SEED,
        "segments": SEGMENTS,
        "steps": (TOTAL + BATCH - 1) // BATCH,
        "multiset_digest": digests[ARMS[0]],
        "arm_digests": digests,
        "density": densities,
        "est_tokens": {"terse": tok_terse, "cot": tok_cot,
                       "cot_token_share": round(tok_cot / (tok_cot + tok_terse), 4)},
        "disjointness": (
            "terse = tail rows [offset, offset+terse_rows) of the append-only "
            "dedup-by-FEN general cache, offset past every prior lineage's "
            "consumption; CoT = unique rows of the registry slice"),
    }
    pm._update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 2: train the arms, one at a time, from the fresh base
# --------------------------------------------------------------------------- #
def _train_run(*, prefix: str, corpus: str, status_path: str, run_id: str,
               modes: str, resume: bool, label: str) -> dict:
    """One trainer subprocess. Returns its status doc (done + checkpoint)."""
    status = pm._read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"  {label}: already trained (ckpt {status['checkpoint_id']}); "
              "skipping.")
        return status
    rows = pm._count_rows(corpus)
    print(f"  {label}: {rows:,} rows, {(rows + BATCH - 1) // BATCH:,} steps, "
          f"batch {BATCH}, rank {RANK}, prefix {prefix}"
          + (" (RESUMING this prefix)" if resume else f" (FRESH {MODEL})"))
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "MODEL_NAME":       MODEL,
        "SFT_DATASET_PATH": corpus,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           run_id,
        "SFT_MODES":        modes,
        "SFT_SHUFFLE":      "0",     # the whole point: file order == curriculum
    })
    for k in ("SFT_INIT_FROM", "DATASET_PATH", "RUN_TOTAL_STEPS",
              "RUN_STEP_OFFSET", "RUN_FINISH"):
        env.pop(k, None)
    if resume:
        env["SFT_RESUME"] = "1"
    else:
        env.pop("SFT_RESUME", None)
    proc = subprocess.run([sys.executable, "-u", "-m", "chess_trainer.sft_train"],
                          env=env)
    if proc.returncode != 0:
        raise SystemExit(f"{label}: trainer exited with {proc.returncode}")
    status = pm._read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(f"{label}: trainer returned 0 but {status_path} is not "
                         "marked done with a checkpoint; refusing to guess.")
    return status


def _train_arm(arm: str, rs: RunStatus) -> dict:
    p = _arm_paths(arm)
    print(f"[2/5] Arm {arm}: training from scratch ({MODEL}) ...")
    rs.update(phase=f"train:{arm}", force=True)
    out: dict = {"arm": arm}
    if arm == "staged":
        # Stage A (commentary only) -> bench at the boundary -> stage B.
        st_a = _train_run(prefix=p["prefix"], corpus=p["stage_a"],
                          status_path=p["status_a"], run_id=p["run_id_a"],
                          modes="cot", resume=False, label=f"{arm} stage A (CoT)")
        out["stage_a"] = {"checkpoint_id": st_a["checkpoint_id"],
                          "sampler_path": st_a["sampler_path"]}
        st = _train_run(prefix=p["prefix"], corpus=p["stage_b"],
                        status_path=p["status"], run_id=p["run_id"],
                        modes="terse,cot", resume=True,
                        label=f"{arm} stage B (terse)")
    else:
        st = _train_run(prefix=p["prefix"], corpus=p["corpus"],
                        status_path=p["status"], run_id=p["run_id"],
                        modes="terse,cot", resume=False, label=f"arm {arm}")
    out["checkpoint_id"] = st["checkpoint_id"]
    out["sampler_path"] = st["sampler_path"]
    out["steps"] = st.get("step") or st.get("steps")
    out["rows_trained"] = st.get("rows") or st.get("examples")
    return out


# --------------------------------------------------------------------------- #
# Phase 3: benches
# --------------------------------------------------------------------------- #
def _bench_jobs(arms_out: dict, games: int, only: tuple[str, ...] | None = None,
                keys: tuple[str, ...] = ("wide_bench", "wide_bench_argmax")
                ) -> list[bench_lanes.BenchJob]:
    jobs: list[bench_lanes.BenchJob] = []
    for arm in (only or ARMS):
        out = arms_out[arm]
        if "wide_bench" in keys:
            jobs.append(bench_lanes.BenchJob(
                checkpoint_id=out["checkpoint_id"],
                sampler_path=out["sampler_path"],
                key="wide_bench", games=games,
                label=f"{arm}:wide_bench", campaign=RUN_ID))
        if "wide_bench_argmax" in keys:
            jobs.append(bench_lanes.BenchJob(
                checkpoint_id=out["checkpoint_id"],
                sampler_path=out["sampler_path"],
                key="wide_bench_argmax",
                games=int(os.environ["WIDE_BENCH_GAMES"]),
                env=(("WIDE_BENCH_ARGMAX", "1"),),
                label=f"{arm}:wide_bench_argmax", campaign=RUN_ID))
    return jobs


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """CoT-prompt interface metrics on the frozen pack, cached on the entry."""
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
    checkpoints.annotate_checkpoint(ckpt_id,
                                    metrics={**prior, "cot_interface": metrics})
    return metrics


def _bench_stage_boundary(arms_out: dict, rs: RunStatus) -> dict | None:
    """Descriptive bench of the staged arm's commentary-stage checkpoint.

    Runs BEFORE the terse stage would overwrite what a commentary-only model
    looks like. Never a gate (see the pre-registration).
    """
    stage = (arms_out.get("staged") or {}).get("stage_a")
    if not stage:
        return None
    rs.update(phase="bench:stage_boundary", force=True)
    print(f"[3/5] Stage-boundary bench (descriptive, {STAGE_GAMES}+{STAGE_GAMES} "
          f"games): {stage['checkpoint_id']} ...")
    job = bench_lanes.BenchJob(
        checkpoint_id=stage["checkpoint_id"],
        sampler_path=stage["sampler_path"],
        key="wide_bench", games=STAGE_GAMES,
        label="staged_stage_a:wide_bench", campaign=RUN_ID)
    res = bench_lanes.run_benches([job], rs=rs)
    stage["wide_bench"] = res[(stage["checkpoint_id"], "wide_bench")]
    stage["cot_interface"] = _cot_interface_bench(stage["checkpoint_id"],
                                                  stage["sampler_path"])
    return stage


# --------------------------------------------------------------------------- #
# Phase 4: the pre-registered decision
# --------------------------------------------------------------------------- #
def _wb(arms_out: dict, arm: str, key: str, policy: str, field: str):
    v = ((arms_out.get(arm, {}).get(key) or {}).get(policy) or {}).get(field)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _pooled_band(p_a: float | None, n_a: int, p_b: float | None, n_b: int
                 ) -> float | None:
    """2 x pooled two-proportion SE -- the band on a DIFFERENCE of rates."""
    if p_a is None or p_b is None or n_a <= 0 or n_b <= 0:
        return None
    p = (p_a * n_a + p_b * n_b) / (n_a + n_b)
    se = math.sqrt(max(p * (1 - p), 0.0) * (1 / n_a + 1 / n_b))
    return round(2 * se, 4)


def _legality(arms_out: dict, arm: str, policy: str = "sampled"
              ) -> tuple[float | None, int]:
    """Move-level legality implied by a wide bench, and its move count.

    A game ends at the first illegal move, so
    ``scored_moves / (scored_moves + forfeits)`` is the per-move legality rate
    over thousands of moves -- a far tighter signal than the 50-game
    completion rate, which is why the escalation trigger leans on it.
    """
    wb = (arms_out.get(arm, {}).get("wide_bench") or {}).get(policy) or {}
    scored = wb.get("scored_moves")
    games = wb.get("games")
    comp = wb.get("completion_rate")
    if scored is None or games is None or comp is None:
        return None, 0
    forfeits = int(round((1 - float(comp)) * int(games)))
    n = int(scored) + forfeits
    if n <= 0:
        return None, 0
    return int(scored) / n, n


def _decide(arms_out: dict) -> dict:
    """Apply the pre-registered rule. Returns the decision record.

    Clause order is the pre-registration's: OPEN (an arm beats its band on
    sampled completion without losing the match secondary), else REGRESSION
    (an arm falls below its band), else MATCH (every arm inside its band).
    """
    notes: list[str] = []
    games = int(os.environ["WIDE_BENCH_GAMES"])
    ctl_comp = _wb(arms_out, CONTROL, "wide_bench", "sampled", "completion_rate")
    ctl_match = _wb(arms_out, CONTROL, "wide_bench", "sampled", "match_score")
    ctl_leg, ctl_leg_n = _legality(arms_out, CONTROL)

    per_arm: dict[str, dict] = {}
    for arm in ARMS:
        if arm == CONTROL:
            continue
        n_a = int(((arms_out[arm].get("wide_bench") or {}).get("sampled") or {})
                  .get("games") or games)
        n_c = int(((arms_out[CONTROL].get("wide_bench") or {}).get("sampled") or {})
                  .get("games") or games)
        comp = _wb(arms_out, arm, "wide_bench", "sampled", "completion_rate")
        match = _wb(arms_out, arm, "wide_bench", "sampled", "match_score")
        leg, leg_n = _legality(arms_out, arm)
        rec = {
            "completion": comp, "completion_control": ctl_comp,
            "completion_delta": (None if comp is None or ctl_comp is None
                                 else round(comp - ctl_comp, 4)),
            "completion_band": _pooled_band(comp, n_a, ctl_comp, n_c),
            "match": match, "match_control": ctl_match,
            "match_delta": (None if match is None or ctl_match is None
                            else round(match - ctl_match, 4)),
            "match_band": _pooled_band(match, n_a, ctl_match, n_c),
            "legality": leg, "legality_control": ctl_leg,
            "legality_delta": (None if leg is None or ctl_leg is None
                               else round(leg - ctl_leg, 4)),
            "legality_band": _pooled_band(leg, leg_n, ctl_leg, ctl_leg_n),
            "games": n_a,
        }
        d, band = rec["completion_delta"], rec["completion_band"]
        if d is None or band is None:
            rec["outcome"] = "unmeasured"
        elif d > band:
            rec["outcome"] = "beats"
        elif d < -band:
            rec["outcome"] = "regression"
        else:
            rec["outcome"] = "inside_band"
        # An OPEN verdict also requires no secondary loss on sampled match.
        if rec["outcome"] == "beats":
            md, mband = rec["match_delta"], rec["match_band"]
            if md is not None and mband is not None and md < -mband:
                rec["outcome"] = "beats_but_match_regression"
                notes.append(f"{arm}: completion beat the band but sampled match "
                             f"lost by {-md:.3f} (band {mband:.3f}).")
        per_arm[arm] = rec

    winners = [a for a, r in per_arm.items() if r["outcome"] == "beats"]
    regressions = [a for a, r in per_arm.items() if r["outcome"] == "regression"]
    ties = [a for a, r in per_arm.items() if r["outcome"] == "inside_band"]
    # The three pre-registered clauses, applied in their published order. Rule 2
    # is "AN ordering arm has delta < -band" -- ONE arm below its band is a
    # REGRESSION even when a sibling ties, because rule 3 (MATCH) requires
    # EVERY ordering arm to land inside the band. Aggregating that as MATCH
    # would publish "no ordering separates" over a run where one demonstrably
    # did, in the direction that matters least to a reader skimming the
    # headline.
    if winners:
        verdict = "OPEN"
        summary = ("placement IS a lever from scratch: "
                   + ", ".join(f"{a} +{per_arm[a]['completion_delta']:.3f} "
                               f"sampled completion (band "
                               f"{per_arm[a]['completion_band']:.3f})"
                               for a in winners))
        if regressions:
            summary += ("; separately " + ", ".join(
                f"{a} {per_arm[a]['completion_delta']:+.3f}"
                for a in regressions) + " falls BELOW its band")
    elif regressions:
        verdict = "REGRESSION"
        worse = ", ".join(f"{a} {per_arm[a]['completion_delta']:+.3f} "
                          f"(band ±{per_arm[a]['completion_band']:.3f})"
                          for a in regressions)
        summary = (f"placement can HURT from scratch: {worse} on sampled "
                   "completion -- that ordering is actively WORSE than "
                   "interleaving")
        if ties:
            summary += ("; " + ", ".join(ties) + " lands inside the band")
        summary += ("; no ordering beats interleaving, so the interleaved "
                    "default stands")
    else:
        verdict = "MATCH"
        summary = ("no ordering separates from interleaving beyond the noise "
                   "band; placement is not a lever from scratch either")
    return {"verdict": verdict, "summary": summary, "arms": per_arm,
            "notes": notes, "control": CONTROL}


def _escalation_target(decision: dict) -> str | None:
    """The one arm the pre-registered trigger allows extending, if any.

    Fires only when the leader's completion margin is INSIDE the band while
    move-level legality separates in the SAME direction beyond its own band.
    """
    if not ESCALATE:
        return None
    inside = {a: r for a, r in decision["arms"].items()
              if r["outcome"] == "inside_band"}
    if not inside:
        return None
    leader = max(inside, key=lambda a: (inside[a]["completion_delta"] or 0.0))
    r = inside[leader]
    cd, ld, lb = r["completion_delta"], r["legality_delta"], r["legality_band"]
    if cd is None or ld is None or lb is None:
        return None
    if abs(ld) <= lb:
        return None
    if (ld > 0) != (cd >= 0):
        return None       # the two primaries disagree -> MATCH, no escalation
    return leader


# --------------------------------------------------------------------------- #
# Phase 5: verdict
# --------------------------------------------------------------------------- #
def _fmt(v, spec="{:.3f}"):
    return "n/a" if v is None else spec.format(v)


def _write_verdict(report: dict, arms_out: dict, decision: dict,
                   escalated: str | None) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    lines = [
        "# Verdict: commentary placement for a FROM-SCRATCH model (task #479)",
        "",
        f"**{decision['verdict']}** -- {decision['summary']}.",
        "",
        "Pre-registered in `COTORDER_FRESH_PREREG.md` (budget, primary metric, "
        "noise band, decision rule and escalation trigger were all fixed "
        "before the first arm trained); this doc only reports against it.",
        "",
        "## What was run",
        "",
        f"Three orderings of ONE {report['total_rows']:,}-row multiset "
        f"({report['terse_rows']:,} terse public-eval rows at cache offset "
        f"{report['general_offset']:,} + {report['cot_rows']:,} "
        f"`{report['cot_key']}` commentary-CoT rows = "
        f"{report['cot_fraction']:.0%}, ~{report['est_tokens']['cot_token_share']:.0%} "
        "of tokens), each trained from a FRESH "
        f"`{MODEL}` LoRA (rank {RANK}, batch {BATCH}, 1 epoch, "
        f"{report['steps']:,} steps) with `SFT_SHUFFLE=0` so the file's order "
        "is the training order.",
        "",
        f"Identical-multiset digest (all arms): `{report['multiset_digest'][:32]}`. "
        "A mismatch would have hard-failed the build -- \"same rows, different "
        "order\" is a gate here, not an intention.",
        "",
        "| arm | placement | CoT share: first segment -> last |",
        "|---|---|---|",
    ]
    desc = {"inter": "uniform shuffle (production default)",
            "staged": "all CoT rows first, then all terse rows",
            "front": f"linearly decaying CoT density over {SEGMENTS} segments"}
    for arm in ARMS:
        d = report["density"][arm]
        lines.append(f"| `{arm}` | {desc.get(arm, arm)} | "
                     f"{d['first_segment_share']:.3f} -> "
                     f"{d['last_segment_share']:.3f} |")

    lines += [
        "",
        f"## Results ({games}+{games}-game wide bench)",
        "",
        "| arm | sampled completion | sampled legality (moves) | sampled match | "
        "greedy completion | argmax match | blunder rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        leg, leg_n = _legality(arms_out, arm)
        lines.append(
            f"| `{arm}` | "
            f"{_fmt(_wb(arms_out, arm, 'wide_bench', 'sampled', 'completion_rate'))} | "
            f"{_fmt(leg)} ({leg_n:,}) | "
            f"{_fmt(_wb(arms_out, arm, 'wide_bench', 'sampled', 'match_score'))} | "
            f"{_fmt(_wb(arms_out, arm, 'wide_bench', 'greedy', 'completion_rate'))} | "
            f"{_fmt(_wb(arms_out, arm, 'wide_bench_argmax', 'greedy', 'match_score'))} | "
            f"{_fmt(_wb(arms_out, arm, 'wide_bench', 'sampled', 'blunder_rate'))} |")

    lines += ["", "## The decision rule, applied", "",
              "| arm vs `inter` | completion delta | band | legality delta | "
              "band | outcome |", "|---|---|---|---|---|---|"]
    for arm, r in decision["arms"].items():
        lines.append(
            f"| `{arm}` | {_fmt(r['completion_delta'], '{:+.3f}')} | "
            f"±{_fmt(r['completion_band'])} | "
            f"{_fmt(r['legality_delta'], '{:+.4f}')} | "
            f"±{_fmt(r['legality_band'], '{:.4f}')} | {r['outcome']} |")
    lines += ["", "Bands are 2x the pooled two-proportion SE of the "
              "*difference*, recomputed from the observed rates and counts."]
    if escalated:
        lines += ["", f"**Escalated:** `{escalated}` -- its completion margin "
                  "landed inside the band while move-level legality separated "
                  "in the same direction beyond its own band, so the trigger "
                  f"fired and the sampled halves were extended to {ESC_GAMES} "
                  "games (the row above is the post-escalation read)."]
    elif ESCALATE:
        lines += ["", "**Not escalated:** the pre-registered trigger (completion "
                  "inside the band AND legality separating the same way beyond "
                  "its band) did not fire."]

    stage = (arms_out.get("staged") or {}).get("stage_a")
    if stage:
        swb = (stage.get("wide_bench") or {})
        iface = stage.get("cot_interface") or {}
        lines += [
            "", "## The commentary stage on its own (descriptive)", "",
            f"`staged`'s commentary-stage checkpoint (`{stage['checkpoint_id']}`, "
            f"{report['cot_rows']:,} CoT rows and nothing else) benched at the "
            "stage boundary, before terse training began:", "",
            f"* sampled completion "
            f"{_fmt((swb.get('sampled') or {}).get('completion_rate'))}, "
            f"greedy completion "
            f"{_fmt((swb.get('greedy') or {}).get('completion_rate'))} "
            f"({STAGE_GAMES}+{STAGE_GAMES} games)",
            f"* CoT interface: greedy legal "
            f"{_fmt(iface.get('greedy_legal_rate'))}, grounded claims "
            f"{_fmt(iface.get('grounded_claim_rate'))}",
            "", "Descriptive only -- never a gate.",
        ]

    lines += ["", "## CoT interface (guard, reference = `inter`)", "",
              "| arm | guard vs `inter` | detail |", "|---|---|---|"]
    for arm in ARMS:
        if arm == CONTROL:
            lines.append(f"| `{arm}` | reference | "
                         f"greedy legal "
                         f"{_fmt((arms_out[arm].get('cot_interface') or {}).get('greedy_legal_rate'))} |")
            continue
        ok = arms_out[arm].get("cot_guard_ok")
        lines.append(f"| `{arm}` | {'PASS' if ok else 'FAIL'} | "
                     f"{arms_out[arm].get('cot_guard')} |")
    lines += ["", "All three arms carry the identical CoT dose, so a guard "
              "failure here is a *finding about placement* (an ordering that "
              "spends its commentary early leaves the interface to decay), not "
              "a veto on the placement decision."]

    if decision["notes"]:
        lines += ["", "## Notes", ""] + [f"* {n}" for n in decision["notes"]]

    lines += [
        "", "## Scope", "",
        "* This is a research A/B. No checkpoint here is promotable and the "
        "production interleaved default is unchanged by any outcome.",
        "* The corpus deliberately carries **no Syzygy endgame slice** (the "
        "production recipe blends ~30%), so these arms sit on the public-data "
        "scale lineage, not the production one. Every arm carries the same "
        "deviation, which is what makes them comparable to each other.",
        "* Placement was tested at 1M rows from scratch. A null here does not "
        "prove a null at 10M+ rows, where the from-scratch curve is still "
        "climbing.",
        "",
        "## Cross-reference", "",
        "This answers the caveat the continuation-placement verdict left open "
        "on purpose: [`COTORDER_VERDICT.md`](COTORDER_VERDICT.md) settled "
        "ordering for *continuations from a commentary-saturated parent* and "
        "explicitly did not test placement as an **initialization**. That is "
        "what this run measured, and that verdict's \"left open on purpose\" "
        "bullet now points back here.",
    ]
    os.makedirs(os.path.dirname(VERDICT_PATH), exist_ok=True)
    # Publish through the shared guard, never a raw open(): it counts the cells
    # in every table row before touching the file, so a render that drops a
    # column (silently attributing each arm's numbers to its neighbour) is
    # rejected instead of published.
    verdict_tables.write(VERDICT_PATH, "\n".join(lines) + "\n")
    print(f"[5/5] Verdict written: {VERDICT_PATH}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not pm._check_launch_allowed():
        return
    if not os.path.exists(PREREG_PATH):
        raise SystemExit(
            f"Pre-registration {PREREG_PATH} is missing. The decision rule must "
            "exist before the first arm trains -- refusing to run.")

    pm._update_campaign(state="in_progress", campaign=NAME, arms=list(ARMS),
                        total_rows=TOTAL, model=MODEL,
                        prereg=PREREG_PATH)
    rs = RunStatus(RUN_ID, kind="sft", total_steps=None,
                   phase="build_corpus", campaign=NAME)
    try:
        report = _build_corpora(rs)

        arms_out: dict[str, dict] = (pm._read_json(CAMPAIGN_PATH) or {}).get(
            "arms_out") or {}
        for arm in ARMS:
            if arms_out.get(arm, {}).get("checkpoint_id"):
                print(f"[2/5] Arm {arm} already trained "
                      f"({arms_out[arm]['checkpoint_id']}); skipping.")
                continue
            arms_out[arm] = _train_arm(arm, rs)
            pm._update_campaign(arms_out=arms_out)
            if arm == "staged":
                # Bench the commentary stage on its own -- the whole point of
                # splitting the arm in two. The stage-A checkpoint is frozen the
                # moment stage B starts from it, so grading it here (rather than
                # pausing between the stages) measures the identical model and
                # keeps the arm's training uninterrupted.
                _bench_stage_boundary(arms_out, rs)
                pm._update_campaign(arms_out=arms_out)

        rs.update(phase="bench", force=True)
        games = int(os.environ["WIDE_BENCH_GAMES"])
        results = bench_lanes.run_benches(_bench_jobs(arms_out, games), rs=rs)
        for arm in ARMS:
            out = arms_out[arm]
            out["wide_bench"] = results[(out["checkpoint_id"], "wide_bench")]
            out["wide_bench_argmax"] = results[(out["checkpoint_id"],
                                                "wide_bench_argmax")]
            out["cot_interface"] = _cot_interface_bench(out["checkpoint_id"],
                                                        out["sampler_path"])
        for arm in ARMS:
            if arm == CONTROL:
                continue
            guard, ok = cot_guard.cot_guard(arms_out[CONTROL]["cot_interface"],
                                            arms_out[arm]["cot_interface"])
            arms_out[arm]["cot_guard"], arms_out[arm]["cot_guard_ok"] = guard, ok
        pm._update_campaign(arms_out=arms_out)

        decision = _decide(arms_out)
        escalated = _escalation_target(decision)
        if escalated:
            print(f"[4/5] Escalation trigger FIRED for {escalated}: extending "
                  f"{escalated} and {CONTROL} to {ESC_GAMES} sampled games ...")
            rs.update(phase="escalate", force=True)
            more = bench_lanes.run_benches(
                _bench_jobs(arms_out, ESC_GAMES, only=(escalated, CONTROL),
                            keys=("wide_bench",)), rs=rs)
            for arm in (escalated, CONTROL):
                arms_out[arm]["wide_bench"] = more[
                    (arms_out[arm]["checkpoint_id"], "wide_bench")]
            pm._update_campaign(arms_out=arms_out)
            decision = _decide(arms_out)
            decision["escalated"] = escalated
        else:
            decision["escalated"] = None

        slim = {}
        for arm, out in arms_out.items():
            iface = out.get("cot_interface") or {}
            slim[arm] = {k: v for k, v in out.items() if k != "cot_interface"}
            slim[arm]["cot_interface"] = {k: v for k, v in iface.items()
                                          if k != "per_position"}
            stage = slim[arm].get("stage_a")
            if isinstance(stage, dict) and stage.get("cot_interface"):
                stage = dict(stage)
                stage["cot_interface"] = {
                    k: v for k, v in stage["cot_interface"].items()
                    if k != "per_position"}
                slim[arm]["stage_a"] = stage
        pm._write_json(RESULTS_PATH, {
            "campaign": NAME, "task": 479, "model": MODEL,
            "prereg": PREREG_PATH,
            "corpus": report, "arms": slim, "decision": decision,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        _write_verdict(report, arms_out, decision, escalated)

        for arm in ARMS:
            out = arms_out[arm]
            comp = _wb(arms_out, arm, "wide_bench", "sampled", "completion_rate")
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"], merge=True,
                label=(f"Fresh-base commentary placement arm {arm} "
                       f"({TOTAL // 1000}k rows from {MODEL}, "
                       f"{report['cot_fraction']:.0%} CoT) sampled completion "
                       f"{_fmt(comp)}"),
                metrics=_arm_metrics(arm, out, report, decision["verdict"]))

        pm._update_campaign(state="done", verdict=decision["verdict"],
                            summary=decision["summary"])
        rs.finish(note=decision["summary"])
        print(f"\n{decision['verdict']}: {decision['summary']}")
    except BaseException as exc:                      # noqa: BLE001
        rs.update(phase="failed", note=f"{type(exc).__name__}: {exc}", force=True)
        raise


def _arm_metrics(arm: str, out: dict, report: dict, verdict: str) -> dict:
    """The registry metrics block for one arm.

    Shared by the live run and :func:`republish` because ``annotate_checkpoint``
    merges only the TOP level of ``metrics``: passing a partial
    ``{"cotorder_fresh": {...}}`` REPLACES the whole sub-dict, so a re-publish
    that names one key would silently drop the arm's digest and guard result.
    Building the full block from the durable record in one place makes that
    impossible.
    """
    return {"cotorder_fresh": {
        "arm": arm, "run": RUN_ID, "placement": arm,
        "total_rows": report["total_rows"], "cot_rows": report["cot_rows"],
        "multiset_digest": report["multiset_digest"],
        "verdict": verdict,
        "cot_guard_ok": out.get("cot_guard_ok")}}


def republish() -> None:
    """Re-derive the published outputs from a finished run's recorded numbers.

    The campaign's scratch state is disposable (gitignored artifacts, wiped by
    any fresh container); the results JSON is the durable record of what the
    benches measured. When the *rule's implementation* is corrected after a run
    -- as happened here, where an aggregate that reported one arm's regression
    as a global MATCH was fixed -- the verdict must be recomputed from those
    recorded numbers rather than hand-edited, so the doc, the JSON and the
    registry can never disagree about what the same benches said.
    """
    data = pm._read_json(RESULTS_PATH) or {}
    if not data.get("arms"):
        raise SystemExit(f"{RESULTS_PATH} has no recorded arms to re-decide.")
    arms_out = data["arms"]
    escalated = (data.get("decision") or {}).get("escalated")
    decision = _decide(arms_out)
    decision["escalated"] = escalated
    data["decision"] = decision
    pm._write_json(RESULTS_PATH, data)
    _write_verdict(data["corpus"], arms_out, decision, escalated)
    for arm in ARMS:
        out = arms_out.get(arm) or {}
        if out.get("checkpoint_id"):
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"], merge=True,
                metrics=_arm_metrics(arm, out, data["corpus"],
                                     decision["verdict"]))
    print(f"\n{decision['verdict']}: {decision['summary']}")


if __name__ == "__main__":
    if "--republish" in sys.argv:
        republish()
    else:
        main()
