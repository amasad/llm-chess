"""
legal_policy_run.py -- orchestrate the legal-action policy-improvement A/B
==========================================================================

Task #297. The served terse engine does not decode one token at a time: it
teacher-forces every legal UCI completion and plays the sequence-logprob
argmax (``evaluate.constrained_terse_argmax`` / the always-score policy). This
campaign asks one question with a matched, position-disjoint A/B:

    Does teaching the *complete legal-action ranking* toward a
    KL-regularized, Stockfish-improved soft target (:mod:`legal_policy`)
    beat an equal budget of ordinary continued training -- on the ranking
    the shipped engine actually uses, without eroding the untouched CoT
    commentary interface, and in real games?

Nothing here trains a value head, an RL objective, a separate action policy,
or a harness-assisted inference path. Both arms warm-start from the SAME frozen
parent state and consume the SAME ordered logical schedule; the treatment arm
simply swaps a fixed share of terse slots for full-action soft targets.

Pipeline (all phases resume-safe; run order is load-bearing):

  0. Guard: arm file for a FRESH campaign; an in-flight campaign resumes with
     no arm file. Verify the frozen parent registry entry matches EXACTLY.
  1. Build the deterministic full-action target pack from phase-balanced
     task-286 hard states: score every legal move under the parent
     (``compute_logprobs``) and Stockfish (fixed depth), compute parent probs
     and ``legal_policy.improved_target``, classify phase + parent-top
     severity, stratified position-disjoint train/holdout. Register + push.
  2. BEFORE training: parent ranking baseline (from stored probs), parent CoT
     holdout interface metrics, and a FRESH 50-game always-score bench with
     the game cache retained for clustered CIs.
  3. Build ONE logical schedule (identical for both arms): 8% commentary CoT
     rows + frozen-parent static rehearsal terse rows, with fixed treatment
     slots (25% overall target share) marked among terse rows only.
  4. Train control then treatment serially (isolated ``lpctl_``/``lptrt_``
     prefixes), same parent state / batch / steps / lr / rank; never default.
  5. AFTER training, per arm: full-legal-set ranking metrics on the frozen
     holdout, then CoT holdout metrics, then a FRESH 50-game always-score
     bench + clustered CIs; treatment-vs-control clustered difference.
  6. Verdict (exact categories), strict-JSON results, teaching markdown.

The heavy math/statistics live in :mod:`legal_policy` (pure, exactly tested);
the matched trainer lives in :mod:`legal_policy_train`. This module owns the
provider calls, Stockfish, checkpointing, Object Storage, and the ordered
campaign state -- and never touches the served default.

Launch (disarmed workflow "Legal Policy Run")::

    touch chess-trainer/artifacts/.arm-legal-policy
    # then (re)start the workflow

Env (all defaulted; bounded to run now):
  LP_FINAL_POSITIONS   360    positions in the target pack
  LP_HOLDOUT_FRACTION  0.2    per-stratum holdout share
  LP_MAX_CANDIDATES    1800   hard-state candidates to score (in chunks)
  LP_CHUNK             120    candidates scored per persisted chunk
  LP_SEED              297    the one fixed seed
  LP_SCORE_DEPTH       12     Stockfish depth for every after-move value
  LP_SCHEDULE_ROWS     4096   logical schedule rows (identical for both arms)
  LP_COMMENTARY_FRAC   0.08   commentary CoT share of the schedule
  LP_TARGET_SHARE      0.25   fraction of terse slots replaced in treatment
  LP_LOGICAL_BATCH      4     logical rows per optimizer step (both arms)
  LP_BENCH_GAMES       50     always-score bench games (baseline + each arm)
  LP_COT_HOLDOUT       120    CoT interface holdout positions (from commentary)
  RUN_ID               legal_policy
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "LP_FINAL_POSITIONS":   "360",
    "LP_HOLDOUT_FRACTION":  "0.2",
    "LP_MAX_CANDIDATES":    "1800",
    "LP_CHUNK":             "120",
    "LP_SEED":              "297",
    "LP_SCORE_DEPTH":       "12",
    "LP_SCHEDULE_ROWS":     "4096",
    "LP_COMMENTARY_FRAC":   "0.08",
    "LP_TARGET_SHARE":      "0.25",
    "LP_LOGICAL_BATCH":     "4",
    "LP_TRAIN_CKPT_EVERY":  "100",
    "LP_BENCH_GAMES":       "50",
    "LP_COT_HOLDOUT":       "120",
    "LP_VALUE_TEMPERATURE": "120.0",
    "LP_IMPROVEMENT_MIX":   "0.80",
    "LP_UNIFORM_FLOOR":     "0.02",
    "RUN_ID":               "legal_policy",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator itself must NEVER run under a namespace: per-arm prefixes are
# handed explicitly to the trainer subprocesses so this experiment can never
# overwrite the live flat serving pointers.
os.environ.pop("CKPT_PREFIX", None)

# ---- frozen inputs (verified against the registry before anything runs) ----
PARENT_ID     = "commscale_sft-bf6c5d9c"
PARENT_STATE  = ("tinker://sample-040bcd14ea7b:train:0/"
                 "weights/chess-sft-final")
PARENT_SAMPLER = ("tinker://sample-040bcd14ea7b:train:0/"
                  "sampler_weights/chess-sft-sampler-1e66eaff")

HARD_KEY       = "mistake_mix_sft_35d76d5f_cp100_g4000"
REHEARSAL_KEY  = "rehearsal_commscale_n1000_cp40"
COMMENTARY_KEY = "commentary_cot_cp15_all"

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-legal-policy"
CAMPAIGN_PATH = f"{ART}/legal_policy_campaign.json"
RESULTS_PATH  = "chess-trainer/docs/research/legal_policy_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/LEGAL_POLICY_VERDICT.md"

HARD_PATH        = f"{ART}/legal_policy_hard_states.jsonl"
REHEARSAL_PATH   = f"{ART}/legal_policy_parent_rehearsal.jsonl"
COMMENTARY_PATH  = f"{ART}/legal_policy_commentary.jsonl"

PACK_PATH        = f"{ART}/legal_policy_pack.jsonl"
PACK_META_PATH   = f"{ART}/legal_policy_pack.meta.json"
CHUNK_DIR        = f"{ART}/cache/legal_policy_chunks"
SCHEDULE_CTL     = f"{ART}/legal_policy_schedule_ctl.jsonl"
SCHEDULE_TRT     = f"{ART}/legal_policy_schedule_trt.jsonl"
BENCH_DIR        = f"{ART}/cache/legal_policy_bench"

RUN_ID = os.environ["RUN_ID"]

FINAL_POSITIONS = int(os.environ["LP_FINAL_POSITIONS"])
HOLDOUT_FRACTION = float(os.environ["LP_HOLDOUT_FRACTION"])
MAX_CANDIDATES  = int(os.environ["LP_MAX_CANDIDATES"])
CHUNK           = int(os.environ["LP_CHUNK"])
SEED            = int(os.environ["LP_SEED"])
SCORE_DEPTH     = int(os.environ["LP_SCORE_DEPTH"])
SCHEDULE_ROWS   = int(os.environ["LP_SCHEDULE_ROWS"])
COMMENTARY_FRAC = float(os.environ["LP_COMMENTARY_FRAC"])
TARGET_SHARE    = float(os.environ["LP_TARGET_SHARE"])
LOGICAL_BATCH   = int(os.environ["LP_LOGICAL_BATCH"])
TRAIN_CKPT_EVERY = int(os.environ["LP_TRAIN_CKPT_EVERY"])
BENCH_GAMES     = int(os.environ["LP_BENCH_GAMES"])
COT_HOLDOUT     = int(os.environ["LP_COT_HOLDOUT"])
VALUE_TEMP      = float(os.environ["LP_VALUE_TEMPERATURE"])
IMPROVEMENT_MIX = float(os.environ["LP_IMPROVEMENT_MIX"])
UNIFORM_FLOOR   = float(os.environ["LP_UNIFORM_FLOOR"])

# --------------------------------------------------------------------------- #
# Verdict thresholds (the decision rule, one place; surfaced in the report).
# The CoT interface thresholds live in :mod:`cot_guard` (shared, task #323).
# --------------------------------------------------------------------------- #
GAME_BLUNDER_WIN_PP = 0.02       # >= 2pp game blunder reduction (treatment<control)
MATCH_GUARD         = -0.05      # match-score delta must be >= this

# late imports after env is pinned (import chess only once env/paths are set)
import chess  # noqa: E402
import chess.engine  # noqa: E402

from chess_trainer import campaign_resume, checkpoints, chess_core  # noqa: E402
from chess_trainer import cot_guard as cot_guard_mod  # noqa: E402
from chess_trainer.cot_guard import (  # noqa: E402
    COT_GROUNDED_GUARD_PP,
    COT_LEGAL_GUARD_PP,
    COT_REGRET_GUARD,
)
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import legal_policy as lp  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer import frozen_eval  # noqa: E402
from chess_trainer import verdict_tables    # noqa: E402
from chess_trainer.config import Config  # noqa: E402
from chess_trainer.pointer_file import write_json_atomic  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402
from chess_trainer.tinker_io import (  # noqa: E402
    await_future,
    encode,
    make_sampling_params,
    ResilientSamplingClient,
)

PARENT_LORA_RANK = 128


# --------------------------------------------------------------------------- #
# small strict-JSON helpers (atomic; NaN never leaks into the pack/report)
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json_strict(path: str, obj: dict) -> None:
    """Atomic strict JSON (``allow_nan=False``) via a fsync'd tmp + rename."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _iter_jsonl(path: str):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _count_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def _update_campaign(**fields) -> dict:
    doc = campaign_resume.load_state(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    doc.setdefault("run_id", RUN_ID)
    campaign_resume.save_state(CAMPAIGN_PATH, doc)
    return doc


def _signature(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _pack_signature_payload() -> dict:
    return {
        "schema": 1,
        "parent_id": PARENT_ID,
        "parent_state": PARENT_STATE,
        "parent_sampler": PARENT_SAMPLER,
        "hard_key": HARD_KEY,
        "final_positions": FINAL_POSITIONS,
        "holdout_fraction": HOLDOUT_FRACTION,
        "max_candidates": MAX_CANDIDATES,
        "score_depth": SCORE_DEPTH,
        "seed": SEED,
        "value_temperature_cp": VALUE_TEMP,
        "improvement_mix": IMPROVEMENT_MIX,
        "uniform_floor": UNIFORM_FLOOR,
    }


def _pack_signature() -> str:
    return _signature(_pack_signature_payload())


def _schedule_signature_payload() -> dict:
    return {
        "schema": 1,
        "pack_signature": _pack_signature(),
        "rehearsal_key": REHEARSAL_KEY,
        "commentary_key": COMMENTARY_KEY,
        "rows": SCHEDULE_ROWS,
        "commentary_fraction": COMMENTARY_FRAC,
        "target_share_overall": TARGET_SHARE,
        "logical_batch": LOGICAL_BATCH,
        "train_checkpoint_every": TRAIN_CKPT_EVERY,
        "seed": SEED,
        "cot_holdout": COT_HOLDOUT,
    }


def _schedule_signature() -> str:
    return _signature(_schedule_signature_payload())


def _campaign_signature_payload() -> dict:
    cfg = Config()
    return {
        "schema": 1,
        "pack": _pack_signature_payload(),
        "schedule": _schedule_signature_payload(),
        "parent_lora_rank": PARENT_LORA_RANK,
        "sft_learning_rate": cfg.sft_learning_rate,
        "bench_games": BENCH_GAMES,
        "commentary_weight": _commentary_weight(),
    }


def _campaign_signature() -> str:
    return _signature(_campaign_signature_payload())


def _commentary_weight() -> float:
    """Commentary loss weight both arm trainers will use (task-323 recipe)."""
    return float(os.environ.get(
        "LEGAL_POLICY_COMMENTARY_WEIGHT",
        str(cot_guard_mod.CONTINUATION_DEFAULTS["commentary_weight"]),
    ))


def _check_launch_allowed() -> bool:
    campaign = campaign_resume.load_state(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        if campaign.get("signature") != _campaign_signature():
            raise SystemExit(
                "Refusing to resume legal-policy campaign with changed inputs: "
                f"state signature={campaign.get('signature')!r}, "
                f"current={_campaign_signature()!r}."
            )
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


def _verify_parent() -> None:
    """Fail loudly unless the frozen parent registry entry matches EXACTLY."""
    entry = checkpoints.get_checkpoint(PARENT_ID)
    if not entry:
        raise SystemExit(
            f"Frozen parent {PARENT_ID!r} is not in the registry; refusing to "
            "run against an unknown parent."
        )
    if entry.get("sampler_path") != PARENT_SAMPLER:
        raise SystemExit(
            f"Frozen parent {PARENT_ID!r} sampler mismatch:\n"
            f"  registry: {entry.get('sampler_path')}\n"
            f"  expected: {PARENT_SAMPLER}"
        )
    prodmix = ((entry.get("metrics") or {}).get("prodmix") or {}).get("corpus_report") or {}
    expected_cot = (prodmix.get("cot") or {}).get("cot_key")
    if prodmix.get("general_offset") != 35_760_000 or expected_cot != COMMENTARY_KEY:
        raise SystemExit(
            "Frozen parent lineage mismatch: expected general offset 35,760,000 "
            f"and CoT slice {COMMENTARY_KEY!r}, got offset "
            f"{prodmix.get('general_offset')!r}, cot {expected_cot!r}."
        )
    print(f"Frozen parent verified: {PARENT_ID} -> state {PARENT_STATE}")
    print(f"                        sampler {PARENT_SAMPLER}")


# --------------------------------------------------------------------------- #
# input datasets (pulled via the dataset registry, exact keys)
# --------------------------------------------------------------------------- #
def _pull_inputs() -> None:
    for key, path in (
        (HARD_KEY, HARD_PATH),
        (REHEARSAL_KEY, REHEARSAL_PATH),
        (COMMENTARY_KEY, COMMENTARY_PATH),
    ):
        meta = path.replace(".jsonl", ".jsonl.meta.json")
        if not os.path.exists(path):
            dataset_registry.pull(key, path, meta)
        if not os.path.exists(path):
            raise SystemExit(
                f"Dataset {key!r} could not be pulled from the registry into "
                f"{path}; refusing to build the target pack blind."
            )
        entry = dataset_registry.get_entry(key)
        actual = _count_rows(path)
        expected = int((entry or {}).get("rows", -1))
        if not entry or actual != expected:
            raise SystemExit(
                f"Dataset {key!r} local/registry mismatch: local={actual}, "
                f"registry={expected}. Refusing stale input."
            )
        print(f"input {key}: {actual:,} rows -> {path}")


# --------------------------------------------------------------------------- #
# Phase 1: deterministic full-action target pack
# --------------------------------------------------------------------------- #
def _phase_balanced_candidates() -> list[dict]:
    """Deterministically pick <= MAX_CANDIDATES phase-balanced hard states.

    task-286 rows are FEN-unique own-blunder positions. We label each by phase
    (opening/middlegame/endgame from the FEN alone) and round-robin the phases
    so no bucket starves before Stockfish scoring, ordered by a fixed hash so
    the chunked scorer is restart-stable.
    """
    by_phase: dict[str, list[dict]] = {"opening": [], "middlegame": [], "endgame": []}
    for row in _iter_jsonl(HARD_PATH):
        fen = row["fen"]
        board = chess.Board(fen)
        if board.is_game_over() or board.legal_moves.count() < 2:
            continue
        by_phase[lp.phase_bucket(board)].append({"fen": fen})
    for phase, rows in by_phase.items():
        rows.sort(key=lambda r: lp.stable_key(SEED, r["fen"]))
    phases = [p for p in ("opening", "middlegame", "endgame") if by_phase[p]]
    out: list[dict] = []
    cursor = {p: 0 for p in phases}
    while len(out) < MAX_CANDIDATES:
        advanced = False
        for p in phases:
            i = cursor[p]
            if i >= len(by_phase[p]):
                continue
            out.append(by_phase[p][i])
            cursor[p] += 1
            advanced = True
            if len(out) == MAX_CANDIDATES:
                break
        if not advanced:
            break
    print(f"[1/6] Candidates: {len(out):,} phase-balanced hard states "
          + ", ".join(f"{p}={cursor[p]}" for p in phases))
    return out


def _score_position(sampling_client, tokenizer, engine, fen: str) -> dict | None:
    """Score EVERY legal move: parent completion logprob + Stockfish after-move
    value (mover's view, fixed depth). Returns a full-coverage pack row or
    None if coverage / normalization is incomplete (the caller fails hard)."""
    from tinker import types  # local import: only needed while scoring

    board = chess.Board(fen)
    candidates = chess_core.legal_moves_sorted(board)
    if len(candidates) < 2:
        return None

    prompt = chess_core.render_prompt(board)
    prompt_ids = encode(tokenizer, prompt)
    futures = []
    for uci in candidates:
        completion = chess_core.render_completion(chess.Move.from_uci(uci))
        ids = prompt_ids + encode(tokenizer, completion)
        futures.append(
            (len(prompt_ids), sampling_client.compute_logprobs(types.ModelInput.from_ints(ids)))
        )
    parent_log_scores: list[float] = []
    for start, fut in futures:
        lps = await_future(fut, "compute_logprobs(legal-set scores)")[start:]
        if any(v is None for v in lps):
            raise RuntimeError(
                "compute_logprobs returned None inside the completion span; "
                "cannot score full legal action coverage."
            )
        parent_log_scores.append(float(sum(lps)))

    # One fixed-depth full-root MultiPV search labels the complete legal action
    # set. Every action is valued in the same root search, and full coverage is
    # explicit rather than inferred from N independent child searches.
    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=SCORE_DEPTH),
        multipv=len(candidates),
        game=object(),
    )
    values_by_uci: dict[str, float] = {}
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        values_by_uci[pv[0].uci()] = float(
            info["score"].pov(board.turn).score(mate_score=sf.MATE_VALUE_CP)
        )
    missing = sorted(set(candidates) - set(values_by_uci))
    if missing:
        raise RuntimeError(
            f"Stockfish full-action coverage incomplete for {fen}: "
            f"{len(values_by_uci)}/{len(candidates)}, missing {missing}"
        )
    after_vals = [values_by_uci[uci] for uci in candidates]
    best_val = max(after_vals)
    cp_regrets = [float(best_val - v) for v in after_vals]

    parent_probs, target = lp.improved_target(
        parent_log_scores,
        after_vals,
        value_temperature_cp=VALUE_TEMP,
        improvement_mix=IMPROVEMENT_MIX,
        uniform_floor=UNIFORM_FLOOR,
    )

    # Full coverage + normalization guards (the task's hard-fail contract).
    n = len(candidates)
    if not (len(parent_probs) == len(target) == len(cp_regrets) == n):
        raise AssertionError(f"incomplete action coverage for {fen}")
    if not math.isclose(sum(target), 1.0, abs_tol=1e-9):
        raise AssertionError(f"target not normalized for {fen}")
    if not math.isclose(sum(parent_probs), 1.0, abs_tol=1e-6):
        raise AssertionError(f"parent probs not normalized for {fen}")

    parent_top = max(range(n), key=parent_probs.__getitem__)
    phase = lp.phase_bucket(board)
    severity = lp.severity_bucket(cp_regrets[parent_top])
    actions = [
        {
            "uci": uci,
            "completion": chess_core.render_completion(chess.Move.from_uci(uci)),
            "parent_log_score": parent_log_scores[i],
            "parent_prob": parent_probs[i],
            "target_prob": target[i],
            "after_value_cp": after_vals[i],
            "cp_regret": cp_regrets[i],
        }
        for i, uci in enumerate(candidates)
    ]
    return {
        "fen": fen,
        "prompt": prompt,
        "phase": phase,
        "parent_top_severity": severity,
        "stratum": f"{phase}|{severity}",
        "n_legal": n,
        "actions": actions,
    }


def engine_eval(engine, board: chess.Board) -> int:
    """Terminal-safe Stockfish evaluation at the fixed pack depth."""
    if board.is_checkmate():
        return -sf.MATE_VALUE_CP  # side to move is mated
    if board.is_game_over():
        return 0
    return sf.evaluate_cp(engine, board, depth=SCORE_DEPTH)


def _chunk_path(i: int) -> str:
    return os.path.join(
        CHUNK_DIR, f"pack_{_pack_signature()[:12]}_chunk_{i:03d}.jsonl"
    )


def _valid_chunk(path: str, expected_fens: list[str]) -> bool:
    try:
        rows = list(_iter_jsonl(path))
    except (OSError, json.JSONDecodeError):
        return False
    return [r.get("fen") for r in rows] == expected_fens


def _score_all_candidates(candidates: list[dict], rs: RunStatus) -> list[dict]:
    """Restart-safe chunked scoring; each chunk is a persisted label cache."""
    os.makedirs(CHUNK_DIR, exist_ok=True)
    n_chunks = math.ceil(len(candidates) / CHUNK)
    scored: list[dict] = []
    for i in range(n_chunks):
        path = _chunk_path(i)
        expected = [
            r["fen"] for r in candidates[i * CHUNK : min((i + 1) * CHUNK, len(candidates))]
        ]
        if os.path.exists(path) and not _valid_chunk(path, expected):
            print(f"  invalid cached chunk removed: {path}")
            os.remove(path)
    need_client = any(not os.path.exists(_chunk_path(i)) for i in range(n_chunks))

    sampling_client = tokenizer = None
    engine_cm = None
    if need_client:
        sampling_client = ResilientSamplingClient(model_path=PARENT_SAMPLER)
        tokenizer = sampling_client.get_tokenizer()
        engine_cm = sf.open_engine()
        engine = engine_cm.__enter__()
    try:
        for i in range(n_chunks):
            path = _chunk_path(i)
            if os.path.exists(path):
                rows = list(_iter_jsonl(path))
                scored.extend(rows)
                print(f"  chunk {i + 1}/{n_chunks}: {len(rows)} cached rows restored")
                continue
            lo, hi = i * CHUNK, min((i + 1) * CHUNK, len(candidates))
            rows = []
            for cand in candidates[lo:hi]:
                row = _score_position(sampling_client, tokenizer, engine, cand["fen"])
                if row is not None:
                    rows.append(row)
            tmp = f"{path}.tmp"
            with open(tmp, "w") as f:
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            scored.extend(rows)
            print(f"  chunk {i + 1}/{n_chunks}: scored {len(rows)} positions "
                  f"[{lo}:{hi}] -> {path}", flush=True)
            rs.update(phase="build_pack",
                      metrics={"chunks_done": i + 1, "positions_scored": len(scored)})
    finally:
        if engine_cm is not None:
            engine_cm.__exit__(None, None, None)
    return scored


def _build_pack(rs: RunStatus) -> dict:
    """Build (or restore) the deterministic stratified target pack + register."""
    if os.path.exists(PACK_PATH) and os.path.exists(PACK_META_PATH):
        meta = _read_json(PACK_META_PATH)
        if (
            meta
            and meta.get("signature") == _pack_signature()
            and meta.get("params") == _pack_signature_payload()
            and _count_rows(PACK_PATH) == FINAL_POSITIONS
            and _validate_pack(list(_iter_jsonl(PACK_PATH)))
        ):
            print(f"[1/6] Target pack already built ({FINAL_POSITIONS} rows); "
                  "skipping.")
            return meta
        print("[1/6] Existing target pack does not match the frozen signature; rebuilding.")

    candidates = _phase_balanced_candidates()
    scored = _score_all_candidates(candidates, rs)
    if len(scored) < FINAL_POSITIONS:
        raise SystemExit(
            f"Only {len(scored)} scored positions < {FINAL_POSITIONS} needed; "
            "raise LP_MAX_CANDIDATES and re-arm (sealed chunks are kept)."
        )

    pack = lp.stratified_split(
        scored,
        total=FINAL_POSITIONS,
        holdout_fraction=HOLDOUT_FRACTION,
        seed=SEED,
    )
    if not _validate_pack(pack):
        raise AssertionError("newly built target pack failed structural validation")
    # position-disjoint sanity: no FEN appears in both splits.
    train_fens = {r["fen"] for r in pack if r["split"] == "train"}
    hold_fens = {r["fen"] for r in pack if r["split"] == "holdout"}
    if train_fens & hold_fens:
        raise AssertionError("train/holdout share a FEN -- split not disjoint")

    tmp = f"{PACK_PATH}.tmp"
    with open(tmp, "w") as f:
        for row in pack:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, PACK_PATH)

    meta = {
        "signature": _pack_signature(),
        "params": _pack_signature_payload(),
        "key": _pack_key(),
        "final_positions": FINAL_POSITIONS,
        "holdout_fraction": HOLDOUT_FRACTION,
        "seed": SEED,
        "score_depth": SCORE_DEPTH,
        "value_temperature_cp": VALUE_TEMP,
        "improvement_mix": IMPROVEMENT_MIX,
        "uniform_floor": UNIFORM_FLOOR,
        "hard_key": HARD_KEY,
        "parent_id": PARENT_ID,
        "parent_state": PARENT_STATE,
        "parent_sampler": PARENT_SAMPLER,
        "parent_lineage": {
            "general_offset": 35_760_000,
            "commentary_key": COMMENTARY_KEY,
            "lora_rank": PARENT_LORA_RANK,
        },
        "rows": len(pack),
        "candidates_scored": len(scored),
        "max_candidates": MAX_CANDIDATES,
        "strata": lp.count_by(pack, "stratum"),
        "phases": lp.count_by(pack, "phase"),
        "severities": lp.count_by(pack, "parent_top_severity"),
        "splits": lp.count_by(pack, "split"),
        "exhausted": True,
    }
    with open(PACK_META_PATH, "w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    dataset_registry.push(
        _pack_key(), PACK_PATH, PACK_META_PATH,
        rows=len(pack), exhausted=True, params=meta,
    )
    print(f"[1/6] Target pack: {len(pack)} positions | strata={meta['strata']} "
          f"| splits={meta['splits']} [{_pack_key()}]")
    _update_campaign(pack_meta=meta)
    return meta


def _pack_key() -> str:
    return (f"legal_policy_pack_{PARENT_ID.replace('-', '_')}"
            f"_n{FINAL_POSITIONS}_h{int(HOLDOUT_FRACTION * 100)}"
            f"_d{SCORE_DEPTH}_s{SEED}_cfg{_pack_signature()[:12]}")


def _load_pack() -> list[dict]:
    rows = list(_iter_jsonl(PACK_PATH))
    if not _validate_pack(rows):
        raise RuntimeError("target pack failed structural validation")
    return rows


def _validate_pack(rows: list[dict]) -> bool:
    if len(rows) != FINAL_POSITIONS:
        return False
    seen: set[str] = set()
    try:
        for row in rows:
            fen = row["fen"]
            if fen in seen or row.get("split") not in {"train", "holdout"}:
                return False
            seen.add(fen)
            board = chess.Board(fen)
            legal = chess_core.legal_moves_sorted(board)
            actions = row["actions"]
            if row.get("n_legal") != len(legal) or [a["uci"] for a in actions] != legal:
                return False
            if not math.isclose(sum(float(a["parent_prob"]) for a in actions), 1.0, abs_tol=1e-6):
                return False
            if not math.isclose(sum(float(a["target_prob"]) for a in actions), 1.0, abs_tol=1e-9):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


# --------------------------------------------------------------------------- #
# ranking / CoT / bench metric helpers (shared by baseline + post-training)
# --------------------------------------------------------------------------- #
def _holdout_rows(pack: list[dict]) -> list[dict]:
    return [r for r in pack if r["split"] == "holdout"]


def _parent_ranking_baseline(pack: list[dict]) -> dict:
    """Parent ranking metrics on the frozen holdout, from STORED parent probs
    (no fresh compute -- the pack already froze parent's legal distribution)."""
    rows = _holdout_rows(pack)
    return lp.ranking_metrics(rows, lambda r: [a["parent_prob"] for a in r["actions"]])


def _checkpoint_ranking(sampler_path: str, pack: list[dict], rs: RunStatus) -> dict:
    """Score a checkpoint's COMPLETE legal set on the frozen holdout and
    compare to the parent (top-choice agreement, expected cp regret, blunder /
    severe probability, ranking change vs parent)."""
    from tinker import types

    rows = _holdout_rows(pack)
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    probs_by_fen: dict[str, list[float]] = {}
    for idx, row in enumerate(rows):
        prompt_ids = encode(tokenizer, row["prompt"])
        futures = []
        for a in row["actions"]:
            ids = prompt_ids + encode(tokenizer, a["completion"])
            futures.append(
                (len(prompt_ids),
                 sampling_client.compute_logprobs(types.ModelInput.from_ints(ids)))
            )
        scores = []
        for start, fut in futures:
            lps = await_future(fut, "compute_logprobs(ranking)")[start:]
            if any(v is None for v in lps):
                raise RuntimeError("compute_logprobs None in completion span")
            scores.append(float(sum(lps)))
        probs_by_fen[row["fen"]] = lp.stable_softmax(scores)
        if (idx + 1) % 20 == 0:
            rs.update(metrics={"ranking_scored": idx + 1})
    return lp.ranking_metrics(
        rows,
        lambda r: probs_by_fen[r["fen"]],
        parent_probability_fn=lambda r: [a["parent_prob"] for a in r["actions"]],
    )


def _cot_holdout_positions() -> list[dict]:
    """Deterministically STREAM a fixed CoT interface holdout from the 100k
    commentary rows (never loads them all): reservoir-sample by a fixed key,
    label each with cached Stockfish move values for regret grading."""
    keyed: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for row in _iter_jsonl(COMMENTARY_PATH):
        fen = row.get("fen")
        if not fen or fen in seen:
            continue
        try:
            board = chess.Board(fen)
        except ValueError:
            continue
        if board.is_game_over():
            continue
        seen.add(fen)
        key = lp.stable_key(SEED + 7, fen)
        keyed.append((key, row))
        # bounded heap-ish: keep only the smallest COT_HOLDOUT keys streaming
        if len(keyed) > COT_HOLDOUT * 8:
            keyed.sort(key=lambda kv: kv[0])
            keyed = keyed[:COT_HOLDOUT * 4]
    keyed.sort(key=lambda kv: kv[0])
    chosen = [row for _, row in keyed[:COT_HOLDOUT]]
    if not chosen:
        raise SystemExit("no CoT holdout positions could be sampled")
    return chosen


def _cot_pack(rs: RunStatus) -> list[dict]:
    """Build (cache) the frozen_eval-style CoT pack: each row carries
    ``fen`` + ``moves`` (uci -> cp value, mover's view) so
    :func:`frozen_eval.evaluate_pack` can grade regret/blunder/groundedness."""
    cot_pack_path = (
        f"{ART}/legal_policy_cot_pack_{_schedule_signature()[:12]}.jsonl"
    )
    if os.path.exists(cot_pack_path) and _count_rows(cot_pack_path) == COT_HOLDOUT:
        return list(_iter_jsonl(cot_pack_path))
    positions = _cot_holdout_positions()
    rows: list[dict] = []
    with sf.open_engine() as engine:
        for i, pos in enumerate(positions):
            board = chess.Board(pos["fen"])
            if board.is_game_over():
                continue
            infos = engine.analyse(
                board,
                chess.engine.Limit(depth=SCORE_DEPTH),
                multipv=board.legal_moves.count(),
                game=object(),
            )
            moves = {
                info["pv"][0].uci(): int(
                    info["score"].pov(board.turn).score(mate_score=sf.MATE_VALUE_CP)
                )
                for info in infos
                if info.get("pv")
            }
            expected = set(chess_core.legal_moves_sorted(board))
            if set(moves) != expected:
                raise RuntimeError(
                    f"CoT holdout Stockfish coverage incomplete for {pos['fen']}"
                )
            rows.append({"fen": pos["fen"], "moves": moves})
            if (i + 1) % 20 == 0:
                rs.update(phase="cot_pack", metrics={"cot_labeled": i + 1})
    tmp = f"{cot_pack_path}.tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    os.replace(tmp, cot_pack_path)
    print(f"  CoT holdout pack: {len(rows)} positions labeled -> {cot_pack_path}")
    return rows


def _cot_metrics(sampler_path: str, cot_pack: list[dict]) -> dict:
    """Greedy CoT interface metrics via frozen_eval.evaluate_pack (legal /
    format / cp regret / blunder / severe / reason chars / grounded claims)."""
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    from chess_trainer.tinker_io import batch_sample_moves

    def sample_fn(prompts, n, temperature):
        params = make_sampling_params(temperature=temperature, cot=True)
        groups = batch_sample_moves(sampling_client, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    metrics = frozen_eval.evaluate_pack(sample_fn, cot_pack, sampled_n=1)
    metrics["greedy_format_rate"] = metrics.get("greedy_format_ok_rate")
    # frozen_eval may return NaN when a bucket is empty; sanitize for strict JSON.
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in metrics.items()}


def _bench_records(sampler_path: str, ckpt_name: str, rs: RunStatus,
                   step_offset: int, label: str) -> tuple[dict, list[dict]]:
    """A FRESH 50-game always-score bench via ``wide_bench._bench_policy``,
    keeping the per-game cache so :func:`legal_policy.game_clustered_metrics`
    can report game-clustered 95% CIs. Returns (clustered_metrics, records)."""
    from chess_trainer import wide_bench
    from chess_trainer.config import CONFIG
    from chess_trainer.evaluate import argmax_legal_policy, ArgmaxLegalStats

    os.makedirs(BENCH_DIR, exist_ok=True)
    game_cache = os.path.join(
        BENCH_DIR,
        f"{_campaign_signature()[:12]}.{ckpt_name}.always_score.games.jsonl",
    )

    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    stats = ArgmaxLegalStats()
    policy = argmax_legal_policy(sampling_client, tokenizer, CONFIG, stats=stats)
    with sf.open_engine() as engine:
        wide_bench._bench_policy(
            policy, engine, BENCH_GAMES, 0, CONFIG.completion_max_plies,
            rs, step_offset, label,
            game_cache=game_cache, ckpt=sampler_path, argmax_stats=stats,
        )
    records = campaign_resume.load_bench_games(game_cache, sampler_path)[:BENCH_GAMES]
    if len(records) < BENCH_GAMES:
        raise SystemExit(
            f"always-score bench for {ckpt_name} produced {len(records)} < "
            f"{BENCH_GAMES} game records; refusing to report a short bench."
        )
    clustered = lp.game_clustered_metrics(records, seed=SEED)
    clustered["divergence_rate"] = (
        None if not math.isfinite(stats.divergence_rate) else round(stats.divergence_rate, 4)
    )
    return clustered, records


# --------------------------------------------------------------------------- #
# Phase 3: one deterministic logical schedule (identical for both arms)
# --------------------------------------------------------------------------- #
def _build_schedule(pack: list[dict]) -> dict:
    """One logical order/budget shared by both arms.

    * exactly ``COMMENTARY_FRAC`` commentary CoT rows (identical in both arms);
    * remaining ordinary terse rows from the frozen parent's static rehearsal;
    * fixed treatment slots chosen ONLY among terse rows (overall target share
      ``TARGET_SHARE``), each carrying one train-pack row target.

    Control writes the reference everywhere; treatment writes the same rows but
    with a ``target`` attached at the fixed treatment slots. Same length, same
    order, same references -- the arms differ in exactly the target slots.
    """
    meta_path = f"{ART}/legal_policy_schedule.meta.json"
    existing_meta = _read_json(meta_path)
    if (
        os.path.exists(SCHEDULE_CTL)
        and os.path.exists(SCHEDULE_TRT)
        and existing_meta
        and existing_meta.get("signature") == _schedule_signature()
        and existing_meta.get("params") == _schedule_signature_payload()
        and _count_rows(SCHEDULE_CTL) == SCHEDULE_ROWS
        and _count_rows(SCHEDULE_TRT) == SCHEDULE_ROWS
        and _validate_schedules()
    ):
        print(f"[3/6] Schedules already built ({SCHEDULE_ROWS} rows each); "
              "skipping.")
        return existing_meta
    if os.path.exists(SCHEDULE_CTL) or os.path.exists(SCHEDULE_TRT) or existing_meta:
        print("[3/6] Existing schedules do not match the frozen signature; rebuilding.")

    n_commentary = round(SCHEDULE_ROWS * COMMENTARY_FRAC)
    n_terse = SCHEDULE_ROWS - n_commentary

    # Commentary CoT references (deterministic stream, fixed order by key).
    commentary = _take_commentary(n_commentary)
    if len(commentary) < n_commentary:
        raise SystemExit(
            f"commentary slice has {len(commentary)} usable rows < "
            f"{n_commentary} needed for the schedule.")

    # Terse rehearsal references from the frozen parent's static rehearsal.
    rehearsal = _take_rehearsal(n_terse)
    if len(rehearsal) < n_terse:
        raise SystemExit(
            f"rehearsal slice has {len(rehearsal)} rows < {n_terse} needed; "
            "the frozen parent's static rehearsal is too small for the budget.")

    # Train-pack targets (treatment only) fill the fixed treatment slots.
    train_targets = [
        _target_row(r) for r in pack if r["split"] == "train"
    ]
    train_targets.sort(key=lambda t: lp.stable_key(SEED + 3, t["fen"]))
    # TARGET_SHARE is a share of the complete logical schedule; replacements
    # remain confined to terse slots.
    n_targets = round(SCHEDULE_ROWS * TARGET_SHARE)
    if n_targets > n_terse:
        raise ValueError(
            f"overall target share {TARGET_SHARE} needs {n_targets} slots but "
            f"only {n_terse} terse slots exist"
        )
    if not train_targets:
        raise ValueError("target pack has no training positions")

    # Deterministic logical order: interleave commentary rows uniformly through
    # the terse rows by a fixed hash; treatment slots are the FIRST n_targets
    # terse rows in that same fixed order.
    terse_rows = [{"kind": "terse", "reference": r} for r in rehearsal]
    # Spread target groups uniformly through terse rehearsal.  This remains
    # deterministic while preventing one optimizer step from accidentally
    # expanding four logical rows into hundreds of physical action datums.
    treat_slots = {
        min(n_terse - 1, (i * n_terse) // n_targets) for i in range(n_targets)
    }
    if len(treat_slots) != n_targets:
        raise AssertionError("even target-slot placement produced duplicates")
    ti = 0
    for pos in sorted(treat_slots):
        terse_rows[pos]["target"] = train_targets[ti % len(train_targets)]
        ti += 1

    comment_rows = [{"kind": "commentary", "reference": r} for r in commentary]

    # Weave commentary rows into the sequence at fixed, evenly spaced offsets.
    schedule: list[dict] = list(terse_rows)
    if comment_rows:
        step = max(1, len(schedule) // len(comment_rows))
        for j, crow in enumerate(comment_rows):
            insert_at = min(len(schedule), j * step + j)
            schedule.insert(insert_at, crow)
    # Truncate/verify to the exact budget.
    schedule = schedule[:SCHEDULE_ROWS]
    if len(schedule) != SCHEDULE_ROWS:
        raise AssertionError(f"schedule length {len(schedule)} != {SCHEDULE_ROWS}")

    _write_schedule(SCHEDULE_CTL, schedule, treatment=False)
    _write_schedule(SCHEDULE_TRT, schedule, treatment=True)
    if not _validate_schedules():
        raise AssertionError("newly built schedules failed structural validation")

    target_slots = sum(1 for r in schedule if r.get("target") is not None)
    meta = {
        "signature": _schedule_signature(),
        "params": _schedule_signature_payload(),
        "rows": SCHEDULE_ROWS,
        "commentary_rows": sum(1 for r in schedule if r["kind"] == "commentary"),
        "terse_rows": sum(1 for r in schedule if r["kind"] == "terse"),
        "commentary_fraction": COMMENTARY_FRAC,
        "target_slots": target_slots,
        "target_share_of_terse": round(target_slots / max(1, n_terse), 4),
        "target_share_overall": round(target_slots / SCHEDULE_ROWS, 4),
        "requested_target_share_overall": TARGET_SHARE,
        "logical_batch": LOGICAL_BATCH,
        "seed": SEED,
        "rehearsal_key": REHEARSAL_KEY,
        "commentary_key": COMMENTARY_KEY,
        "pack_key": _pack_key(),
    }
    _write_json_strict(meta_path, meta)
    print(f"[3/6] Schedule: {SCHEDULE_ROWS} rows | commentary="
          f"{meta['commentary_rows']} terse={meta['terse_rows']} "
          f"target_slots={target_slots} "
          f"(overall {meta['target_share_overall']*100:.1f}%)")
    _update_campaign(schedule_meta=meta)
    return meta


def _target_row(pack_row: dict) -> dict:
    """A schedule-embeddable target for a train pack row (prompt + weighted
    per-action completions consumed by legal_policy_train._logical_datums)."""
    return {
        "fen": pack_row["fen"],
        "prompt": pack_row["prompt"],
        "actions": [
            {"completion": a["completion"], "target_prob": a["target_prob"]}
            for a in pack_row["actions"]
        ],
    }


def _reference_of(row: dict) -> dict:
    r = row["reference"]
    return {"prompt": r["prompt"], "completion": r["completion"]}


def _write_schedule(path: str, schedule: list[dict], *, treatment: bool) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for row in schedule:
            out = {"kind": row["kind"], "reference": _reference_of(row)}
            if treatment and row.get("target") is not None:
                out["target"] = row["target"]
            f.write(json.dumps(out, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _validate_schedules() -> bool:
    try:
        ctl = list(_iter_jsonl(SCHEDULE_CTL))
        trt = list(_iter_jsonl(SCHEDULE_TRT))
    except (OSError, json.JSONDecodeError):
        return False
    if len(ctl) != SCHEDULE_ROWS or len(trt) != SCHEDULE_ROWS:
        return False
    if [r.get("reference") for r in ctl] != [r.get("reference") for r in trt]:
        return False
    if any("target" in r for r in ctl):
        return False
    if sum(r.get("kind") == "commentary" for r in ctl) != round(
        SCHEDULE_ROWS * COMMENTARY_FRAC
    ):
        return False
    if sum("target" in r for r in trt) != round(SCHEDULE_ROWS * TARGET_SHARE):
        return False
    holdout_fens = {row["fen"] for row in _cot_holdout_positions()}
    for row in trt:
        target = row.get("target")
        if target and target.get("fen") in holdout_fens:
            return False
    return True


def _take_commentary(n: int) -> list[dict]:
    """First ``n`` commentary CoT rows in a fixed hash order, streamed."""
    # The untouched-interface pack is a true holdout: no FEN selected there may
    # appear in the same-checkpoint commentary rehearsal schedule.
    holdout_fens = {row["fen"] for row in _cot_holdout_positions()}
    keyed: list[tuple[str, dict]] = []
    for row in _iter_jsonl(COMMENTARY_PATH):
        if not (row.get("prompt") and row.get("completion")):
            continue
        if row.get("fen") in holdout_fens:
            continue
        keyed.append((lp.stable_key(SEED + 11, row.get("fen", "") + row["prompt"]), row))
        if len(keyed) > n * 8:
            keyed.sort(key=lambda kv: kv[0])
            keyed = keyed[: n * 4]
    keyed.sort(key=lambda kv: kv[0])
    return [{"prompt": r["prompt"], "completion": r["completion"]}
            for _, r in keyed[:n]]


def _take_rehearsal(n: int) -> list[dict]:
    """First ``n`` frozen-parent static rehearsal terse rows, fixed order."""
    rows = list(_iter_jsonl(REHEARSAL_PATH))
    rows.sort(key=lambda r: lp.stable_key(SEED + 13, r["fen"]))
    out = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
    if len(out) >= n:
        return out[:n]
    # Static rehearsal is small (n1000); tile deterministically to fill the
    # ordinary-row budget (the frozen parent replays the same anchors).
    tiled: list[dict] = []
    i = 0
    while len(tiled) < n and out:
        tiled.append(out[i % len(out)])
        i += 1
    return tiled


# --------------------------------------------------------------------------- #
# Phase 4: train control then treatment serially (isolated prefixes)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, schedule_path: str, step_offset: int,
               total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/legal_policy_{arm}_status.json"
    print(f"[4/6] Training arm {arm} (schedule {schedule_path}, batch "
          f"{LOGICAL_BATCH}, prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":                 prefix,
        "LEGAL_POLICY_ARM":            arm,
        "LEGAL_POLICY_SCHEDULE_PATH":  schedule_path,
        "LEGAL_POLICY_PARENT_STATE":   PARENT_STATE,
        "LEGAL_POLICY_TRAIN_STATUS":   status_path,
        "LEGAL_POLICY_LOGICAL_BATCH":  str(LOGICAL_BATCH),
        "LEGAL_POLICY_COMMENTARY_WEIGHT": str(_commentary_weight()),
        "LEGAL_POLICY_CHECKPOINT_EVERY": str(TRAIN_CKPT_EVERY),
        "RUN_ID":                      RUN_ID,
        "RUN_TOTAL_STEPS":             str(total_steps),
        "RUN_STEP_OFFSET":             str(step_offset),
        "LORA_RANK":                    str(PARENT_LORA_RANK),
    })
    env.pop("SFT_DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.legal_policy_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked done "
            "with a checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 6: verdict
# --------------------------------------------------------------------------- #
def _verdict(baseline: dict, ctl: dict, trt: dict, diff: dict) -> tuple[str, dict]:
    """Exact categories:
      * improved shipped policy
      * merely sharpened existing beliefs
      * failed to beat matched continued training
    """
    cr, tr = ctl["ranking"], trt["ranking"]

    def d(key):
        return round(tr[key] - cr[key], 6)

    regret_delta = d("expected_cp_regret")     # want < 0 (treatment better)
    blunder_delta = d("blunder_probability")   # want < 0
    ranking_better = regret_delta < 0 and blunder_delta <= 0

    game_blunder = diff["blunder_rate"]["delta"]   # treatment - control; want <= -0.02
    game_blunder_ok = game_blunder <= -GAME_BLUNDER_WIN_PP
    match_delta = diff["match_score"]["delta"]
    match_ok = match_delta >= MATCH_GUARD

    # Preserve the untouched interface relative to matched continued training,
    # not merely relative to the frozen parent.
    cot_guard, cot_ok = _cot_guard(ctl["cot"], trt["cot"])

    positive = ranking_better and game_blunder_ok and match_ok and cot_ok

    # Distinguish "sharpened beliefs" (ranking sharper vs parent but no real
    # game/interface win) from an outright fail vs matched control.
    sharpened = (
        (tr.get("ranking_change", {}) or {}).get("mean_kl_from_parent", 0.0) > 0
        and regret_delta <= 0
        and not positive
    )

    if positive:
        category = "improved shipped policy"
    elif sharpened:
        category = "merely sharpened existing beliefs"
    else:
        category = "failed to beat matched continued training"

    detail = {
        "category": category,
        "ranking_expected_cp_regret_delta": regret_delta,
        "ranking_blunder_probability_delta": blunder_delta,
        "ranking_better": ranking_better,
        "game_blunder_rate_delta": round(game_blunder, 6),
        "game_blunder_reduction_ok": game_blunder_ok,
        "match_score_delta": round(match_delta, 6),
        "match_guard_ok": match_ok,
        "cot_interface_guard": cot_guard,
        "cot_guard_ok": cot_ok,
        "decision_rule": {
            "positive_requires": (
                "treatment-vs-control ranking regret AND blunder-probability "
                f"improvement; >= {GAME_BLUNDER_WIN_PP*100:.0f}pp game blunder "
                f"reduction; match delta >= {MATCH_GUARD}; CoT interface guard "
                f"(legal/format no >{COT_LEGAL_GUARD_PP*100:.0f}pp drop, regret "
                f"no >{COT_REGRET_GUARD:.0f}cp worse, groundedness no "
                f">{COT_GROUNDED_GUARD_PP*100:.0f}pp drop when defined)"
            ),
            "clustered_uncertainty": "game-clustered bootstrap CIs (games are "
                                     "the resampling unit)",
        },
    }
    return category, detail


def _cot_guard(base_cot: dict, trt_cot: dict) -> tuple[dict, bool]:
    """Untouched-interface guard (shared implementation, :mod:`cot_guard`)."""
    return cot_guard_mod.cot_guard(base_cot, trt_cot)


def _write_verdict_md(results: dict) -> None:
    v = results["verdict"]
    cat = v["category"]
    ctl, trt = results["arms"]["control"], results["arms"]["treatment"]
    base = results["baseline"]
    diff = results["clustered_difference"]

    def ci(m):
        lo, hi = m["ci95"]
        return f"[{lo:.4f}, {hi:.4f}]"

    lines = [
        "# Legal-action policy improvement A/B verdict (task #297)",
        "",
        "## What this experiment asked",
        "",
        "The shipped terse engine does not decode a move token-by-token: it "
        "teacher-forces every legal UCI completion and plays the "
        "sequence-logprob argmax. So the thing that decides its move is a "
        "*ranking over the complete legal action set*. This campaign teaches "
        "that ranking toward a KL-regularized, Stockfish-improved soft target "
        "and asks, against an equal budget of ordinary continued training:",
        "",
        f"> **Verdict: {cat}.**",
        "",
        "## Frozen inputs (exact)",
        "",
        f"- Parent: `{PARENT_ID}`",
        f"  - state `{PARENT_STATE}`",
        f"  - sampler `{PARENT_SAMPLER}`",
        f"- Hard states: `{HARD_KEY}`; rehearsal: `{REHEARSAL_KEY}`; "
        f"commentary: `{COMMENTARY_KEY}`",
        f"- Target pack `{results['pack_meta']['key']}`: "
        f"{results['pack_meta']['final_positions']} positions, "
        f"{int(HOLDOUT_FRACTION*100)}% holdout, Stockfish depth {SCORE_DEPTH}, "
        f"seed {SEED}.",
        f"- Strata: `{results['pack_meta']['strata']}`",
        f"- Splits: `{results['pack_meta']['splits']}`",
        "",
        "## A/B exposure (identical logical schedule)",
        "",
        f"- {results['schedule_meta']['rows']} logical rows, batch "
        f"{LOGICAL_BATCH}, both arms from the SAME frozen parent state.",
        f"- Commentary CoT rows: {results['schedule_meta']['commentary_rows']} "
        f"({COMMENTARY_FRAC*100:.0f}%, identical in both arms).",
        f"- Treatment target slots (terse only): "
        f"{results['schedule_meta']['target_slots']} "
        f"(overall {results['schedule_meta']['target_share_overall']*100:.1f}%).",
        f"- Control `{ctl['checkpoint_id']}` (prefix `lpctl_`); "
        f"treatment `{trt['checkpoint_id']}` (prefix `lptrt_`).",
        "",
        "## Ranking on the frozen holdout (the shipped policy's own ranking)",
        "",
        "| metric | parent | control | treatment |",
        "|---|---:|---:|---:|",
        _row3("top-choice agreement", base["ranking"], ctl["ranking"], trt["ranking"],
              "top_choice_agreement"),
        _row3("expected cp regret", base["ranking"], ctl["ranking"], trt["ranking"],
              "expected_cp_regret", pct=False),
        _row3("blunder probability", base["ranking"], ctl["ranking"], trt["ranking"],
              "blunder_probability"),
        _row3("severe blunder probability", base["ranking"], ctl["ranking"],
              trt["ranking"], "severe_blunder_probability"),
        "",
        "## CoT commentary interface (untouched-guard)",
        "",
        "| metric | parent | treatment |",
        "|---|---:|---:|",
        _row2("greedy legal rate", base["cot"], trt["cot"], "greedy_legal_rate"),
        _row2("mean regret cp", base["cot"], trt["cot"], "mean_regret_cp", pct=False),
        _row2("grounded claim rate", base["cot"], trt["cot"], "grounded_claim_rate"),
        f"- Guard result: {'PASS' if v['cot_guard_ok'] else 'FAIL'} "
        f"({v['cot_interface_guard']}).",
        "",
        f"## Fresh {BENCH_GAMES}-game always-score bench (game-clustered 95% CIs)",
        "",
        f"- Control match score {ctl['bench']['match_score']:.3f} {ci(_ci_of(ctl['bench'],'match_score'))}; "
        f"blunder rate {ctl['bench']['blunder_rate']:.4f} {ci(_ci_of(ctl['bench'],'blunder_rate'))}.",
        f"- Treatment match score {trt['bench']['match_score']:.3f} {ci(_ci_of(trt['bench'],'match_score'))}; "
        f"blunder rate {trt['bench']['blunder_rate']:.4f} {ci(_ci_of(trt['bench'],'blunder_rate'))}.",
        f"- Treatment - control (clustered): match "
        f"{diff['match_score']['delta']:+.3f} {ci(diff['match_score'])}; "
        f"blunder rate {diff['blunder_rate']['delta']:+.4f} "
        f"{ci(diff['blunder_rate'])}.",
        "",
        "## Decision rule",
        "",
        f"A **positive** verdict (\"improved shipped policy\") requires all of: "
        f"treatment-vs-control ranking regret AND blunder-probability "
        f"improvement; a game blunder-rate reduction of at least "
        f"{GAME_BLUNDER_WIN_PP*100:.0f}pp; a match-score delta of at least "
        f"{MATCH_GUARD}; and an untouched CoT interface (legal/format no more "
        f"than {COT_LEGAL_GUARD_PP*100:.0f}pp drop, regret no more than "
        f"{COT_REGRET_GUARD:.0f}cp worse, groundedness no more than "
        f"{COT_GROUNDED_GUARD_PP*100:.0f}pp drop when defined). Uncertainty is "
        "game-clustered (a game, not a move, is the resampling unit). If the "
        "ranking merely sharpened vs the parent without a real game/interface "
        "win, the verdict is \"merely sharpened existing beliefs\"; otherwise "
        "\"failed to beat matched continued training\".",
        "",
        "The serving default is deliberately **unchanged** either way "
        "(promotion is a separate, explicit decision). No extension, RL, or "
        "promotion follows from this campaign.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")


def _ci_of(bench: dict, name: str) -> dict:
    return {"delta": bench[name], "ci95": bench[f"{name}_ci95"]}


def _row3(label, a, b, c, key, pct=True):
    def fmt(m):
        v = m.get(key)
        if v is None:
            return "--"
        return f"{v*100:.1f}%" if pct else f"{v:.1f}"
    return f"| {label} | {fmt(a)} | {fmt(b)} | {fmt(c)} |"


def _row2(label, a, b, key, pct=True):
    def fmt(m):
        v = m.get(key)
        if v is None:
            return "--"
        return f"{v*100:.1f}%" if pct else f"{v:.1f}"
    return f"| {label} | {fmt(a)} | {fmt(b)} |"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 72)
    print(f"LEGAL-ACTION POLICY A/B  parent={PARENT_ID}  pack={FINAL_POSITIONS} "
          f"holdout={HOLDOUT_FRACTION}  schedule={SCHEDULE_ROWS} "
          f"batch={LOGICAL_BATCH}  rank={PARENT_LORA_RANK} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 72)

    _verify_parent()
    default_before = checkpoints.get_default_id()
    _pull_inputs()
    _update_campaign(state="in_progress", signature=_campaign_signature(),
                     signature_params=_campaign_signature_payload(),
                     parent_id=PARENT_ID, parent_state=PARENT_STATE,
                     parent_sampler=PARENT_SAMPLER)

    # Steps per arm derive from the shared logical schedule; two arms serially.
    steps_per_arm = (SCHEDULE_ROWS + LOGICAL_BATCH - 1) // LOGICAL_BATCH
    total_steps = steps_per_arm * 2
    rs = RunStatus(RUN_ID, kind="sft", phase="build_pack", total_steps=total_steps)
    try:
        # ---- Phase 1: target pack ----
        pack_meta = _build_pack(rs)
        pack = _load_pack()

        # ---- Phase 3 (built now; identical for both arms): schedule ----
        rs.update(phase="schedule", force=True)
        schedule_meta = _build_schedule(pack)

        # ---- Phase 2: BEFORE-training baselines (run order is load-bearing) --
        rs.update(phase="baseline", force=True)
        baseline = campaign_resume.load_state(CAMPAIGN_PATH).get("baseline")
        if not baseline:
            print("[2/6] Parent ranking baseline (from stored probs) ...")
            base_ranking = _parent_ranking_baseline(pack)
            print("[2/6] Parent CoT holdout interface metrics ...")
            cot_pack = _cot_pack(rs)
            base_cot = _cot_metrics(PARENT_SAMPLER, cot_pack)
            print(f"[2/6] Fresh {BENCH_GAMES}-game always-score parent bench ...")
            base_bench, _ = _bench_records(
                PARENT_SAMPLER, "parent", rs, 0, "baseline_always_score")
            baseline = {"ranking": base_ranking, "cot": base_cot, "bench": base_bench}
            _update_campaign(baseline=baseline)
        else:
            print("[2/6] Parent baselines restored from campaign state.")

        # ---- Phase 4: train control then treatment serially ----
        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, schedule_path) in enumerate(
            (("control", "lpctl_", SCHEDULE_CTL),
             ("treatment", "lptrt_", SCHEDULE_TRT))
        ):
            st = _train_arm(arm, prefix, schedule_path,
                            idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": st["checkpoint_id"],
                             "sampler_path": st["sampler_path"]}

        # ---- Phase 5: after-training metrics (order: ranking, CoT, bench) ---
        rs.update(phase="post_ranking", force=True)
        cot_pack = _cot_pack(rs)
        campaign = campaign_resume.load_state(CAMPAIGN_PATH)
        post = campaign.get("post") or {}
        for arm in ("control", "treatment"):
            if arm in post:
                arms_out[arm].update(post[arm])
                print(f"[5/6] Arm {arm} post-metrics restored from state.")
                continue
            sampler = arms_out[arm]["sampler_path"]
            ckpt_name = arms_out[arm]["checkpoint_id"]
            print(f"[5/6] Arm {arm}: full-legal-set ranking on frozen holdout ...")
            ranking = _checkpoint_ranking(sampler, pack, rs)
            print(f"[5/6] Arm {arm}: CoT holdout interface metrics ...")
            cot = _cot_metrics(sampler, cot_pack)
            print(f"[5/6] Arm {arm}: fresh {BENCH_GAMES}-game always-score bench ...")
            bench, records = _bench_records(
                sampler, ckpt_name, rs, 0, f"{arm}_always_score")
            arms_out[arm].update({"ranking": ranking, "cot": cot, "bench": bench})
            post[arm] = {"ranking": ranking, "cot": cot, "bench": bench,
                         "_records": records}
            _update_campaign(post=post)

        # Clustered treatment-vs-control difference (game is the unit).
        diff = lp.game_clustered_difference(
            post["treatment"]["_records"], post["control"]["_records"], seed=SEED
        )

        # ---- Phase 6: verdict + strict-JSON results + markdown ----
        rs.update(phase="verdict", force=True)
        category, detail = _verdict(baseline, arms_out["control"],
                                    arms_out["treatment"], diff)

        # Hard gate (task #323): each trained arm's CoT interface vs the
        # PARENT. Computed before the report so a failing guard is always
        # recorded, then enforced after everything durable is written so a
        # failing run can never exit 0 / be reported as a pass.
        cot_gate = {}
        for arm in ("control", "treatment"):
            g, g_ok = cot_guard_mod.cot_guard(baseline["cot"], arms_out[arm]["cot"])
            cot_gate[arm] = {"guard": g, "ok": g_ok}

        results = {
            "task": 297,
            "parent": {"id": PARENT_ID, "state": PARENT_STATE,
                       "sampler": PARENT_SAMPLER},
            "inputs": {"hard_key": HARD_KEY, "rehearsal_key": REHEARSAL_KEY,
                       "commentary_key": COMMENTARY_KEY},
            "pack_meta": pack_meta,
            "schedule_meta": schedule_meta,
            "baseline": baseline,
            "arms": {
                arm: {k: v for k, v in arms_out[arm].items() if not k.startswith("_")}
                for arm in ("control", "treatment")
            },
            "clustered_difference": diff,
            "verdict": detail,
            "cot_guard_vs_parent": cot_gate,
            "commentary_weight": _commentary_weight(),
            "default_before": default_before,
            "default_after": checkpoints.get_default_id(),
            "default_unchanged": checkpoints.get_default_id() == default_before,
            "verdict_path": VERDICT_PATH,
        }
        if not results["default_unchanged"]:
            raise RuntimeError(
                f"serving default changed during experiment: {default_before!r} -> "
                f"{checkpoints.get_default_id()!r}"
            )
        _write_json_strict(RESULTS_PATH, results)
        _write_verdict_md(results)

        # Annotate both checkpoints by MERGING legal_policy metrics (annotate
        # REPLACES metrics, so we merge with what the trainer already wrote).
        for arm in ("control", "treatment"):
            ckpt_id = arms_out[arm]["checkpoint_id"]
            entry = checkpoints.get_checkpoint(ckpt_id) or {}
            merged = dict(entry.get("metrics") or {})
            lp_block = dict(merged.get("legal_policy") or {})
            lp_block.update({
                "arm": arm,
                "verdict": category,
                "ranking": arms_out[arm]["ranking"],
                "cot": arms_out[arm]["cot"],
                "always_score_bench": arms_out[arm]["bench"],
                "pack_key": _pack_key(),
                "parent_id": PARENT_ID,
            })
            merged["legal_policy"] = lp_block
            checkpoints.annotate_checkpoint(ckpt_id, metrics=merged)

        _update_campaign(state="done", verdict=category)

        # Enforce the hard gate LAST: all reports/annotations are durable by
        # now, but a run that broke the explanation interface must exit
        # non-zero (COT_GUARD_ENFORCE=0 opts out for destructive experiments).
        failing = [arm for arm in ("control", "treatment")
                   if not cot_gate[arm]["ok"]]
        if failing:
            for arm in failing:
                cot_guard_mod.enforce_cot_guard(
                    baseline["cot"], arms_out[arm]["cot"],
                    context=f"arm {arm} vs parent",
                )

        rs.finish(note=category)
        print(f"\nLEGAL_POLICY_COMPLETE  verdict: {category}\n"
              f"  results  -> {RESULTS_PATH}\n"
              f"  verdict  -> {VERDICT_PATH}\n"
              f"  default unchanged: {checkpoints.get_default_id()}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
