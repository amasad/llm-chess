"""agree_cot_run -- on-policy AGREEMENT-filtered CoT lane (task #541).

The commentary CoT slice (the only proven ~8% terse-strength regularizer) is
exhausted: 163k unique rows, already re-served up to the 4x repeat cap, and
every external trace source has failed its gate or run dry. This campaign
makes the supply renewable and on-policy:

  for positions from the engine's OWN games (self-rollouts plus
  production-recorded webapp/lichess games), take the shipped policy's
  always-score ARGMAX move, gate it against Stockfish (<= AGREE_MAX_CP_LOSS),
  sample a few CoT traces from the SAME checkpoint, and keep only traces
  whose concluding move AGREES exactly with that argmax move.

How this differs from the earlier self-distillation lane (mix_selfdistill):
that lane kept any trace within 15cp of Stockfish-best, so its slice could
pull terse argmax toward off-policy moves. Agreement filtering rationalizes
exactly what the policy already plays -- it ties the CoT interface to the
stronger terse one and yields explanations of the moves the engine actually
ships (the webapp explain feature routes by measured grounded-claim rate).
Traces that conclude a DIFFERENT near-best move are salvaged into a separate
"classic" pool -- the old self-distill recipe -- as an optional reference arm.

Campaign phases (restart-proof; every phase resumes from its artifacts):

  0. lineage    -- resolve the production parent (registry default) and its
                   sampler; generation + training both pin to it.
  1. recorded   -- pull production game records (webapp + lichess bot), replay
                   them, and pool the positions where OUR side is to move.
  2. pilot      -- ~AGREE_PILOT_POSITIONS positions through the full worker
                   path; write docs/research/AGREE_COT_PILOT.md with the
                   PRE-REGISTERED go/no-go checks below. NO-GO closes the lane
                   cleanly (exit 0) recording the economics.
  3. slice      -- sealed parallel chunks until the ~8% budget (AGREE_COT_ROWS
                   unique-FEN agreement rows); classic salvage pool alongside;
                   both mirrored via dataset_registry.
  4. corpora    -- one fresh terse pool at the ledger-resolved offset, shared
                   by every arm; per-arm 8% blend via cot_blend.blend_cot_slice
                   (agree slice vs commentary-repeat control vs optional
                   classic reference). Control's repeats are declared to the
                   consumption ledger -- re-serving consumed commentary rows is
                   the point of the baseline.
  5. train      -- arms serially from the shared parent state (SFT_RESUME=1,
                   SFT_MODES=terse,cot), one run at a time.
  6. bench      -- per arm: wide bench (sampled, primary axis) + shipped-argmax
                   wide bench (guard) via bench_lanes; CoT-interface pack bench
                   + cot_guard vs the parent; explain quality at the serving
                   temperature (explain_bench pattern).
  7. ladder     -- Elo ladders for every arm via elo_lanes (corroboration).
  8. verdict    -- pre-registered decision (below) through the shared guards
                   (verdict_tables.write, verdict_fallback.corroborate);
                   annotate arms; publish AGREE_COT_VERDICT.md + results json.

Pilot go/no-go checks (pre-registered; any failure = NO-GO):
  gate_pass_rate        >= 0.35  argmax within 15cp often enough to be worth
                                 rationalizing (else the policy's own moves
                                 are too weak and yield collapses)
  keep_rate_given_gate  >= 0.25  >=1 agreeing grounded trace per ~4 gated
                                 positions at K = samples x attempts
  yield_rows_per_pos    >= 0.10  overall economics: 12.8k rows within
                                 ~512 chunks worst case
  grounded (keeps)      >= 0.50  the commentary slice scores ~0.54; an
                                 ungrounded slice would poison the explain
                                 routing axis
  mean tokens/kept row  <= 130   blend token accounting stays in the proven
                                 intensity regime (structured row ~= 47 loss
                                 tokens; hard per-trace cap AGREE_MAX_TRACE_TOKENS)

Decision rule (pre-registered, control = the commentary-repeat arm):
  ADOPT the agreement slice as the default CoT fill iff ALL of
    1. CoT-interface guard passes vs the parent (cot_guard);
    2. sampled wide-bench match >= control - noise threshold;
    3. shipped-argmax wide-bench match >= control - noise threshold;
    4. explain grounded-claim rate at serving temperature
       >= max(explain_grounded_min floor, control - 0.05);
    5. ladder Elo >= control - AGREE_ELO_TIE_BAND.
  Parity is enough to adopt -- renewability breaks the tie (control re-serves
  a finite, exhausted slice). A WIN claim (beyond noise) additionally needs
  verdict_fallback.corroborate to uphold it. Otherwise the lane CLOSES and
  the verdict records the keep-rate economics. The classic arm never adopts;
  it only says whether agreement (vs any-good-move) is the active ingredient.

Out of scope, per the task: RL on the traces, position re-weighting, and any
serving/explain-routing change (routing stays measured-groundedness-based).

Launch (workspace root)::

    touch chess-trainer/artifacts/.arm-agree-cot
    # then restart the "Lane Runner" workflow (scripts/lane_launcher.sh);
    # it translates this legacy arm (or an in_progress campaign doc) into
    # a .arm-lane-agree-cot lane automatically

Notes: workers are SPAWNED (never forked -- the parent holds gRPC clients);
generation resumes chunk-by-chunk; arms resume from their status docs and the
registry; benches/ladders adopt finished lanes. Positions never inherit the
recorded games' fallback taint: the argmax move and its Stockfish gate are
recomputed fresh here, and rescue/fallback traces are excluded by format_ok.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import replace

NS = os.environ.setdefault("AGREE_NAMESPACE", "agree_cot")

_DEFAULTS = {
    "CKPT_PREFIX":              "agr_",
    # -- lineage -------------------------------------------------------------
    "RESUME_FROM_POINTER":      "commscale5_sft",
    "AGREE_PARENT_ID":          "",      # default: the registry default entry
    # -- generation ----------------------------------------------------------
    "AGREE_MAX_CP_LOSS":        "15",
    "AGREE_SAMPLES":            "4",
    "AGREE_ATTEMPTS":           "2",
    "AGREE_TEMPERATURE":        "0.8",
    "AGREE_POSITIONS_PER_CHUNK": "250",
    "AGREE_MAX_PLIES":          "60",    # rollout snapshot cap (recorded: all)
    "AGREE_TOP_K":              "5",
    "AGREE_MAX_TRACE_TOKENS":   "160",   # hard per-trace completion cap
    "AGREE_MAX_CHUNKS":         "600",
    "AGREE_PROCS":              "4",
    "AGREE_RECORDED_RUNS":      "webapp_games,lichess_bot",
    "AGREE_RECORDED_FRACTION":  "0.25",  # of each chunk, while the pool lasts
    "AGREE_RECORDED_PER_GAME":  "8",
    "AGREE_RECORDED_POOL_MAX":  "4000",
    "AGREE_SEED_BASE":          "41000",
    # -- pilot (pre-registered) ------------------------------------------------
    "AGREE_PILOT_POSITIONS":    "500",
    "AGREE_PILOT_MIN_GATE_PASS": "0.35",
    "AGREE_PILOT_MIN_KEEP":     "0.25",
    "AGREE_PILOT_MIN_YIELD":    "0.10",
    "AGREE_PILOT_MIN_GROUNDED": "0.50",
    "AGREE_PILOT_MAX_MEAN_TOKENS": "130",
    # -- corpus / arms ---------------------------------------------------------
    "AGREE_TOTAL_ROWS":         "160000",
    "AGREE_COT_ROWS":           "12800",  # the standard ~8% budget
    "AGREE_COT_FRACTION":       "0.08",
    "AGREE_GENERAL_OFFSET":     "60600000",  # historical floor; ledger decides
    "PUBLIC_MIN_DEPTH":         "20",
    "LORA_RANK":                "128",
    "SFT_BATCH_SIZE":           "128",
    "SFT_EPOCHS":               "1",
    "SFT_BENCH_EVERY":          "500",
    "SFT_CHECKPOINT_EVERY":     "250",
    # -- gates -----------------------------------------------------------------
    "WIDE_BENCH_GAMES":         "50",
    "AGREE_ARGMAX_GAMES":       "50",
    "AGREE_ELO_LEVELS":         "1320,1500,1700,1900",
    "AGREE_ELO_GAMES":          "40",
    "AGREE_ELO_TIE_BAND":       "60",
    "AGREE_EXPLAIN_DROP":       "0.05",
    "RUN_ID":                   "agree_cot",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

ART            = "chess-trainer/artifacts"
ARM_FILE       = f"{ART}/.arm-agree-cot"
CAMPAIGN_PATH  = f"{ART}/{NS}_campaign.json"
REPORT_PATH    = f"{ART}/{NS}_corpus_report.json"
PILOT_JSON     = f"{ART}/{NS}_pilot.json"
POOL_PATH      = f"{ART}/{NS}_recorded_pool.jsonl"
CHUNK_DIR      = f"{ART}/cache/{NS}_chunks"
AGREE_SLICE    = f"{ART}/{NS}_agree_slice.jsonl"
CLASSIC_SLICE  = f"{ART}/{NS}_classic_slice.jsonl"
TERSE_POOL     = f"{ART}/{NS}_terse_pool.jsonl"
RESULTS_PATH   = f"chess-trainer/docs/research/{NS}_results.json"
VERDICT_PATH   = f"chess-trainer/docs/research/{NS.upper()}_VERDICT.md"
PILOT_MD       = f"chess-trainer/docs/research/{NS.upper()}_PILOT.md"

RUN_ID         = os.environ["RUN_ID"]
RESUME_FROM    = os.environ["RESUME_FROM_POINTER"]
SEED_BASE      = int(os.environ["AGREE_SEED_BASE"])
MAX_CP_LOSS    = int(os.environ["AGREE_MAX_CP_LOSS"])
TOTAL          = int(os.environ["AGREE_TOTAL_ROWS"])
COT_ROWS       = int(os.environ["AGREE_COT_ROWS"])
COT_FRACTION   = float(os.environ["AGREE_COT_FRACTION"])
BATCH          = int(os.environ["SFT_BATCH_SIZE"])
PROCS          = int(os.environ["AGREE_PROCS"])
MAX_CHUNKS     = int(os.environ["AGREE_MAX_CHUNKS"])
WB_GAMES       = int(os.environ["WIDE_BENCH_GAMES"])
ARGMAX_GAMES   = int(os.environ["AGREE_ARGMAX_GAMES"])
ELO_TIE_BAND   = float(os.environ["AGREE_ELO_TIE_BAND"])
EXPLAIN_DROP   = float(os.environ["AGREE_EXPLAIN_DROP"])

_SRC_TAG       = RESUME_FROM[:-4] if RESUME_FROM.endswith("_sft") else RESUME_FROM
AGREE_KEY      = f"agreecot_{_SRC_TAG}_cp{MAX_CP_LOSS}_s{SEED_BASE}"
CLASSIC_KEY    = f"agreeclassic_{_SRC_TAG}_cp{MAX_CP_LOSS}_s{SEED_BASE}"
COMM_CTL_KEY   = f"agreecomm_ctl_{COT_ROWS}_s{SEED_BASE}"

CONTROL_ARM    = "comm"
REFERENCE_ARMS = {"classic"}   # measured, never adoptable

# late imports: checkpoints reads CKPT_PREFIX at import time
from chess_trainer import ab_stats                      # noqa: E402
from chess_trainer import bench_lanes                   # noqa: E402
from chess_trainer import checkpoints                   # noqa: E402
from chess_trainer import consumption_ledger            # noqa: E402
from chess_trainer import cot_blend                     # noqa: E402
from chess_trainer import cot_guard                     # noqa: E402
from chess_trainer import dataset_registry              # noqa: E402
from chess_trainer import elo_lanes                     # noqa: E402
from chess_trainer import engine_policy                 # noqa: E402
from chess_trainer import game_records                  # noqa: E402
from chess_trainer import verdict_fallback              # noqa: E402
from chess_trainer import verdict_tables                # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import stockfish_engine as sf        # noqa: E402
from chess_trainer.config import CONFIG, Config         # noqa: E402
from chess_trainer.cot_frontier_pipeline import _cp_loss, extract_reasoning  # noqa: E402
from chess_trainer.pointer_file import dumps_safe, write_json_atomic  # noqa: E402
from chess_trainer.run_status import RunStatus          # noqa: E402
from chess_trainer.tinker_io import ResilientSamplingClient  # noqa: E402


# --------------------------------------------------------------------------- #
# small shared helpers (same shapes as the sibling campaign launchers)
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
    write_json_atomic(path, obj)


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


def _tok_len(tokenizer, text: str) -> int:
    enc = tokenizer.encode(text)
    ids = getattr(enc, "ids", enc)
    return len(ids)


# --------------------------------------------------------------------------- #
# Phase 0: lineage -- the parent IS the shipped engine
# --------------------------------------------------------------------------- #
def _resolve_lineage() -> tuple[str, str, str]:
    """(parent_id, parent_sampler_path, parent_state_path), hard-guarded.

    The lane's premise is "the engine's own explanations", so the generation
    sampler, the cp-gated argmax and the training parent must all be the SAME
    checkpoint -- by default the registry default (what the webapp serves).
    """
    parent_id = os.environ["AGREE_PARENT_ID"].strip() or checkpoints.get_default_id()
    if not parent_id:
        raise SystemExit("no AGREE_PARENT_ID and no registry default checkpoint.")
    entry = checkpoints.get_checkpoint(parent_id)
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(f"parent {parent_id!r} not in registry or lacks sampler_path.")
    default_id = checkpoints.get_default_id()
    if parent_id != default_id and os.environ.get("AGREE_ALLOW_NONDEFAULT") != "1":
        raise SystemExit(
            f"parent {parent_id} is not the registry default ({default_id}); "
            "this lane rationalizes the SHIPPED policy's moves. Set "
            "AGREE_ALLOW_NONDEFAULT=1 only if you mean it.")
    state = checkpoints.require_state_checkpoint(
        checkpoints.load_pointer(RESUME_FROM), RESUME_FROM)
    print(f"[0/8] lineage: parent {parent_id} (default={parent_id == default_id})\n"
          f"      sampler {entry['sampler_path']}\n      state   {state}")
    return parent_id, entry["sampler_path"], state


# --------------------------------------------------------------------------- #
# Phase 1: recorded production positions (webapp + lichess)
# --------------------------------------------------------------------------- #
def _extract_recorded_positions(rows: list[dict], per_game: int, seed: int,
                                source: str) -> tuple[list[dict], dict]:
    """Replay finished-game rows; keep positions where OUR side is to move.

    Returns (positions, stats). Each position carries the full UCI prefix so
    the worker can rebuild a board WITH history (the prompt's "Moves so far"
    and the finishing guards both need the move stack). Malformed rows are
    counted, never fatal -- production logs contain what they contain.
    """
    import chess

    out: list[dict] = []
    stats = {"rows": len(rows), "games_used": 0, "bad_rows": 0}
    for idx, row in enumerate(rows):
        moves = row.get("moves")
        our = row.get("our_color")
        if not isinstance(moves, list) or not moves or our not in ("white", "black"):
            stats["bad_rows"] += 1
            continue
        board = chess.Board()
        cands: list[dict] = []
        ok = True
        for i, uci in enumerate(moves):
            ours = (board.turn == chess.WHITE) == (our == "white")
            if ours and not board.is_game_over():
                cands.append({"ucis": list(moves[:i]), "fen": board.fen(),
                              "ply": i, "source": source})
            try:
                board.push(chess.Move.from_uci(str(uci)))
            except (ValueError, AssertionError):
                ok = False
                break
        if not ok or not cands:
            stats["bad_rows"] += 0 if ok else 1
            if not cands:
                continue
        rng = random.Random(f"{seed}:{source}:{row.get('row_digest') or idx}")
        rng.shuffle(cands)
        out.extend(cands[:per_game])
        stats["games_used"] += 1
    return out, stats


def _build_recorded_pool() -> dict:
    meta_path = POOL_PATH.replace(".jsonl", ".meta.json")
    meta = _read_json(meta_path)
    if meta and os.path.exists(POOL_PATH):
        print(f"[1/8] recorded pool cached: {meta.get('positions'):,} positions.")
        return meta

    runs = [s.strip() for s in os.environ["AGREE_RECORDED_RUNS"].split(",") if s.strip()]
    per_game = int(os.environ["AGREE_RECORDED_PER_GAME"])
    all_pos: list[dict] = []
    by_source: dict[str, dict] = {}
    for run in runs:
        summary = game_records.pull(run)
        path = os.path.join(CONFIG.data_dir, "runs", f"{run}.bench.jsonl")
        rows = []
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("moves") and obj.get("our_color"):
                        rows.append(obj)
        pos, stats = _extract_recorded_positions(rows, per_game, SEED_BASE, run)
        stats["pull"] = {k: v for k, v in (summary or {}).items()
                         if isinstance(v, (int, str))}
        by_source[run] = stats
        all_pos.extend(pos)
        print(f"[1/8] {run}: {stats['games_used']} games -> "
              f"{len(pos)} candidate positions (bad rows {stats['bad_rows']})")

    seen: set[str] = set()
    uniq = []
    for p in all_pos:
        if p["fen"] in seen:
            continue
        seen.add(p["fen"])
        uniq.append(p)
    rng = random.Random(SEED_BASE)
    rng.shuffle(uniq)
    uniq = uniq[:int(os.environ["AGREE_RECORDED_POOL_MAX"])]

    tmp = POOL_PATH + ".tmp"
    with open(tmp, "w") as f:
        for p in uniq:
            f.write(dumps_safe(p) + "\n")
    os.replace(tmp, POOL_PATH)
    meta = {"positions": len(uniq), "by_source": by_source,
            "per_game": per_game, "runs": runs}
    _write_json(meta_path, meta)
    print(f"[1/8] recorded pool: {len(uniq):,} unique positions -> {POOL_PATH}")
    return meta


# --------------------------------------------------------------------------- #
# Phase 2+3: chunk worker (child process; own engine + sampling client)
# --------------------------------------------------------------------------- #
def _chunk_path(seed: int) -> str:
    return os.path.join(CHUNK_DIR, f"agree_chunk_seed{seed}.jsonl")


def _rollout_cfg(cfg: Config) -> Config:
    """TERSE rollouts -- the games the shipped engine actually plays.

    (mix_selfdistill rolled out under CoT prompts because it was harvesting
    for the CoT interface's own games; this lane's positions must come from
    the terse policy's distribution, recorded games included.)"""
    return replace(
        cfg,
        rl_cot=False,
        native_thinking=False,
        rl_prefix_min_plies=0,
        rl_prefix_max_plies=int(os.environ["AGREE_MAX_PLIES"]),
        rl_positions_per_game=6,
    )


def _recorded_shard(chunk_index: int, n_recorded: int) -> list[dict]:
    """Deterministic disjoint slice of the recorded pool for this chunk."""
    pool_path = os.environ.get("AGREE_RECORDED_POOL", POOL_PATH)
    if n_recorded <= 0 or not os.path.exists(pool_path):
        return []
    rows: list[dict] = []
    with open(pool_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    lo = chunk_index * n_recorded
    return rows[lo:lo + n_recorded]


def _gen_agree_chunk(seed: int) -> str:
    """Worker: one sealed chunk of agreement-filtered traces.

    Per position: Stockfish multipv -> shipped always-score argmax (opening
    variance pinned OFF for determinism) -> cp gate on the ARGMAX move ->
    up to AGREE_ATTEMPTS rounds of AGREE_SAMPLES CoT samples. Keep the best
    trace CONCLUDING EXACTLY the argmax move (tie-break: grounded-claim
    fraction, then fewer completion tokens). The best non-agreeing trace
    within the cp gate is salvaged into the classic pool. Seals
    ``<chunk>.classic.jsonl`` then ``<chunk>.jsonl`` then ``.stats.json``
    (aggregation and resume key on the stats sidecar).
    """
    import chess
    from chess_trainer import chess_core, rl_env
    from chess_trainer.cot_data_pipeline import CoTExample
    from chess_trainer.evaluate import constrained_terse_argmax
    from chess_trainer.frozen_eval import groundedness
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

    path = _chunk_path(seed)
    stats_path = path.replace(".jsonl", ".stats.json")
    if os.path.exists(stats_path) and os.path.exists(path):
        return path
    os.makedirs(CHUNK_DIR, exist_ok=True)

    sampler_path = os.environ["AGREE_SAMPLER_PATH_RESOLVED"]
    client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = client.get_tokenizer()
    cfg = _rollout_cfg(Config())

    knobs = {
        "n_positions": int(os.environ["AGREE_POSITIONS_PER_CHUNK"]),
        "samples": int(os.environ["AGREE_SAMPLES"]),
        "attempts": int(os.environ["AGREE_ATTEMPTS"]),
        "temperature": float(os.environ["AGREE_TEMPERATURE"]),
        "top_k": int(os.environ["AGREE_TOP_K"]),
        "depth": cfg.teacher_depth,
        "max_cp_loss": int(os.environ["AGREE_MAX_CP_LOSS"]),
        "max_trace_tokens": int(os.environ["AGREE_MAX_TRACE_TOKENS"]),
        "recorded_fraction": float(os.environ["AGREE_RECORDED_FRACTION"]),
    }
    stats = {
        "positions": 0, "recorded_positions": 0, "rollout_positions": 0,
        "unscored": 0, "argmax_none": 0, "stackless_positions": 0,
        "argmax_scored": 0, "argmax_is_sf_best": 0, "argmax_cp_loss_sum": 0,
        "gate_pass": 0, "gate_fail": 0,
        "agreement_kept": 0, "agreement_miss": 0,
        "salvage_kept": 0, "salvage_overlap": 0,
        "cand_illegal": 0, "cand_no_reason": 0, "cand_too_long": 0,
        "cand_offgate": 0, "cand_agree": 0, "cand_salvage": 0,
        "prompts_sent": 0, "samples_drawn": 0,
        "grounded_ok": 0, "grounded_total": 0,
        "salvage_grounded_ok": 0, "salvage_grounded_total": 0,
        "kept_completion_tokens": 0, "salvage_completion_tokens": 0,
        "source": "agreement-filter", "sampler": sampler_path, "seed": seed,
    }

    chunk_index = max(0, seed - int(os.environ["AGREE_SEED_BASE"]))
    n_rec = int(round(knobs["n_positions"] * knobs["recorded_fraction"]))
    shard = _recorded_shard(chunk_index, n_rec)

    tmp = f"{path}.tmp{os.getpid()}"
    classic_path = path.replace(".jsonl", ".classic.jsonl")
    classic_tmp = f"{classic_path}.tmp{os.getpid()}"
    t0 = time.time()

    with open(tmp, "w") as f, open(classic_tmp, "w") as fc, \
            sf.open_engine() as engine:
        # -- assemble boards: recorded shard + terse rollouts ----------------
        boards: dict[str, tuple[object, str]] = {}   # fen -> (board, origin)
        for row in shard:
            b = chess.Board()
            try:
                for u in row["ucis"]:
                    b.push(chess.Move.from_uci(u))
            except (ValueError, AssertionError, KeyError):
                continue
            boards.setdefault(b.fen(), (b, "recorded"))

        n_roll = knobs["n_positions"] - len(boards)
        half = n_roll // 2
        greedy_sampler = rl_env._make_default_move_sampler(
            client, tokenizer, cfg, temperature=0.0)
        positions = rl_env.generate_onpolicy_positions(
            client, tokenizer, engine, cfg, half, seed=seed,
            move_sampler=greedy_sampler,
        ) + rl_env.generate_onpolicy_positions(
            client, tokenizer, engine, cfg, n_roll - half, seed=seed + 500_000,
        )
        for p in positions:
            boards.setdefault(p.board.fen(), (p.board, "rollout"))

        stats["positions"] = len(boards)
        stats["recorded_positions"] = sum(
            1 for _b, o in boards.values() if o == "recorded")
        stats["rollout_positions"] = stats["positions"] - stats["recorded_positions"]

        # -- score, argmax, gate ---------------------------------------------
        pend: list[dict] = []
        for fen, (board, origin) in boards.items():
            if board.ply() > 0 and not board.move_stack:
                # a stackless mid-game board would render a lying prompt and
                # blind the draw guard (board-copy trap) -- refuse it.
                stats["stackless_positions"] += 1
                continue
            scored = sf.top_moves_with_pv(
                engine, board, k=knobs["top_k"], depth=knobs["depth"])
            if not scored:
                stats["unscored"] += 1
                continue
            amove = constrained_terse_argmax(
                client, board, tokenizer=tokenizer, opening_variance=False)
            if amove is None:
                stats["argmax_none"] += 1
                continue
            best_cp = scored[0].cp
            aloss = _cp_loss(engine, board, amove, scored, best_cp,
                             knobs["depth"])
            stats["argmax_scored"] += 1
            stats["argmax_cp_loss_sum"] += aloss
            if amove == scored[0].move:
                stats["argmax_is_sf_best"] += 1
            if aloss > knobs["max_cp_loss"] and amove != scored[0].move:
                stats["gate_fail"] += 1
                continue
            stats["gate_pass"] += 1
            pend.append({
                "board": board, "scored": scored, "best_cp": best_cp,
                "ply": board.ply(), "amove": amove, "origin": origin,
                "prompt": chess_core.render_prompt(board, cot=True),
                "agree": None, "salvage": None,
            })

        # -- sample traces; agreement-filter ----------------------------------
        sp = make_sampling_params(cfg, temperature=knobs["temperature"], cot=True)
        for _rnd in range(max(1, knobs["attempts"])):
            todo = [p for p in pend if p["agree"] is None]
            if not todo:
                break
            prompts = [p["prompt"] for p in todo]
            groups = batch_sample_moves(client, tokenizer, prompts,
                                        knobs["samples"], sp)
            stats["prompts_sent"] += len(prompts)
            stats["samples_drawn"] += len(prompts) * knobs["samples"]
            for p, group in zip(todo, groups):
                for s in group:
                    parsed = chess_core.parse_cot_move(s.text, p["board"])
                    # format_ok: the fallback-scanner rescue is not a trace
                    # that *concluded* in its move -- never training data.
                    if not (parsed.legal and parsed.move is not None
                            and parsed.format_ok):
                        stats["cand_illegal"] += 1
                        continue
                    reasoning = extract_reasoning(s.text)
                    if not reasoning:
                        stats["cand_no_reason"] += 1
                        continue
                    completion = chess_core.render_cot_completion(
                        reasoning, parsed.move)
                    ctoks = _tok_len(tokenizer, completion)
                    if ctoks > knobs["max_trace_tokens"]:
                        stats["cand_too_long"] += 1
                        continue
                    ok, tot = groundedness(reasoning, p["board"])
                    gfrac = (ok / tot) if tot else 0.0
                    if parsed.move == p["amove"]:
                        stats["cand_agree"] += 1
                        key = (gfrac, -ctoks)
                        if p["agree"] is None or key > p["agree"][0]:
                            p["agree"] = (key, completion, ctoks, ok, tot)
                    else:
                        loss_t = _cp_loss(engine, p["board"], parsed.move,
                                          p["scored"], p["best_cp"],
                                          knobs["depth"])
                        if (loss_t > knobs["max_cp_loss"]
                                and parsed.move != p["scored"][0].move):
                            stats["cand_offgate"] += 1
                            continue
                        stats["cand_salvage"] += 1
                        key = (gfrac, -loss_t)
                        if p["salvage"] is None or key > p["salvage"][0]:
                            p["salvage"] = (key, chess_core.render_cot_completion(
                                reasoning, parsed.move), ctoks, ok, tot,
                                parsed.move)

        # -- finalize ----------------------------------------------------------
        for p in pend:
            if p["agree"] is not None:
                (_k, completion, ctoks, g_ok, g_tot) = p["agree"]
                stats["agreement_kept"] += 1
                stats["grounded_ok"] += g_ok
                stats["grounded_total"] += g_tot
                stats["kept_completion_tokens"] += ctoks
                f.write(CoTExample(
                    prompt=p["prompt"],
                    completion=completion,
                    best_move=p["amove"].uci(),
                    fen=p["board"].fen(),
                    ply=p["ply"],
                ).to_json() + "\n")
            else:
                stats["agreement_miss"] += 1
            if p["salvage"] is not None:
                (_k, completion, ctoks, g_ok, g_tot, move) = p["salvage"]
                stats["salvage_kept"] += 1
                if p["agree"] is not None:
                    stats["salvage_overlap"] += 1
                stats["salvage_grounded_ok"] += g_ok
                stats["salvage_grounded_total"] += g_tot
                stats["salvage_completion_tokens"] += ctoks
                fc.write(CoTExample(
                    prompt=p["prompt"],
                    completion=completion,
                    best_move=move.uci(),
                    fen=p["board"].fen(),
                    ply=p["ply"],
                ).to_json() + "\n")

    os.replace(classic_tmp, classic_path)
    os.replace(tmp, path)          # seal: readers never see a partial chunk
    stats["seconds"] = round(time.time() - t0, 1)
    if stats["argmax_scored"]:
        stats["gate_pass_rate"] = round(
            stats["gate_pass"] / stats["argmax_scored"], 4)
    if stats["gate_pass"]:
        stats["keep_rate_given_gate"] = round(
            stats["agreement_kept"] / stats["gate_pass"], 4)
    if stats["grounded_total"]:
        stats["grounded_claim_rate"] = round(
            stats["grounded_ok"] / stats["grounded_total"], 4)
    _write_json(stats_path, stats)
    print(f"  agree chunk seed={seed}: kept {stats['agreement_kept']}"
          f"/{stats['positions']} (gate {stats.get('gate_pass_rate')}, "
          f"keep|gate {stats.get('keep_rate_given_gate')}, "
          f"grounded {stats.get('grounded_claim_rate')}, "
          f"salvage {stats['salvage_kept']}) in {stats['seconds']}s",
          flush=True)
    return path


def _aggregate_chunk_stats() -> dict:
    agg: dict = {"chunks": 0}
    keys = ("positions", "recorded_positions", "rollout_positions", "unscored",
            "argmax_none", "stackless_positions", "argmax_scored",
            "argmax_is_sf_best", "argmax_cp_loss_sum", "gate_pass",
            "gate_fail", "agreement_kept", "agreement_miss", "salvage_kept",
            "salvage_overlap", "cand_illegal", "cand_no_reason",
            "cand_too_long", "cand_offgate", "cand_agree", "cand_salvage",
            "prompts_sent", "samples_drawn", "grounded_ok", "grounded_total",
            "salvage_grounded_ok", "salvage_grounded_total",
            "kept_completion_tokens", "salvage_completion_tokens")
    for k in keys:
        agg[k] = 0
    if not os.path.isdir(CHUNK_DIR):
        return agg
    for name in os.listdir(CHUNK_DIR):
        if not name.endswith(".stats.json"):
            continue
        s = _read_json(os.path.join(CHUNK_DIR, name)) or {}
        agg["chunks"] += 1
        for k in keys:
            agg[k] += int(s.get(k, 0))
    return _derive_rates(agg)


def _derive_rates(agg: dict) -> dict:
    """Derived pilot/economics rates; safe on zero denominators."""
    scored = agg.get("argmax_scored", 0)
    gate = agg.get("gate_pass", 0)
    kept = agg.get("agreement_kept", 0)
    pos = agg.get("positions", 0)
    agg["gate_pass_rate"] = (agg["gate_pass"] / scored) if scored else None
    agg["keep_rate_given_gate"] = (kept / gate) if gate else None
    agg["yield_rows_per_position"] = (kept / pos) if pos else None
    agg["grounded_claim_rate"] = (
        agg["grounded_ok"] / agg["grounded_total"]
        if agg.get("grounded_total") else None)
    agg["mean_tokens_per_kept_row"] = (
        agg["kept_completion_tokens"] / kept if kept else None)
    agg["samples_per_kept_row"] = (
        agg["samples_drawn"] / kept if kept else None)
    agg["argmax_mean_cp_loss"] = (
        agg["argmax_cp_loss_sum"] / scored if scored else None)
    agg["argmax_best_rate"] = (
        agg["argmax_is_sf_best"] / scored if scored else None)
    agg["salvage_grounded_rate"] = (
        agg["salvage_grounded_ok"] / agg["salvage_grounded_total"]
        if agg.get("salvage_grounded_total") else None)
    return agg


# --------------------------------------------------------------------------- #
# Phase 2: pilot -- pre-registered go/no-go
# --------------------------------------------------------------------------- #
def _pilot_checks(agg: dict) -> list[dict]:
    """The PRE-REGISTERED abort criteria. Any failed check = NO-GO."""
    def _c(name, value, op, thr, why):
        ok = (value is not None
              and (value >= thr if op == ">=" else value <= thr))
        return {"check": name, "value": value, "op": op, "threshold": thr,
                "ok": bool(ok), "why": why}
    e = os.environ
    return [
        _c("gate_pass_rate", agg.get("gate_pass_rate"), ">=",
           float(e["AGREE_PILOT_MIN_GATE_PASS"]),
           "argmax within the cp gate often enough to be worth rationalizing"),
        _c("keep_rate_given_gate", agg.get("keep_rate_given_gate"), ">=",
           float(e["AGREE_PILOT_MIN_KEEP"]),
           "an agreeing grounded trace is findable at K samples"),
        _c("yield_rows_per_position", agg.get("yield_rows_per_position"), ">=",
           float(e["AGREE_PILOT_MIN_YIELD"]),
           "overall economics: budget reachable inside the chunk cap"),
        _c("grounded_claim_rate", agg.get("grounded_claim_rate"), ">=",
           float(e["AGREE_PILOT_MIN_GROUNDED"]),
           "keeps must not poison the explain/groundedness axis (commentary ~0.54)"),
        _c("mean_tokens_per_kept_row", agg.get("mean_tokens_per_kept_row"), "<=",
           float(e["AGREE_PILOT_MAX_MEAN_TOKENS"]),
           "token cost per row stays in the proven blend-intensity regime"),
    ]


def _pilot_go(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)


def _write_pilot_report(agg: dict, checks: list[dict], go: bool,
                        parent_id: str, stamp: dict) -> None:
    rows = [f"| {c['check']} | {_fmt(c['value'], 4)} "
            f"| {c['op']} {c['threshold']} | {'PASS' if c['ok'] else 'FAIL'} | {c['why']} |"
            for c in checks]
    text = f"""# Agreement-CoT pilot -- go/no-go ({'GO' if go else 'NO-GO'})

Task #541. {agg['positions']:,} on-policy positions ({agg['recorded_positions']:,}
recorded production, {agg['rollout_positions']:,} terse rollouts) through the full
agreement worker: Stockfish multipv (depth {Config().teacher_depth}, top
{os.environ['AGREE_TOP_K']}), shipped always-score argmax (opening variance
pinned OFF), cp gate <= {MAX_CP_LOSS}, {os.environ['AGREE_SAMPLES']}x
{os.environ['AGREE_ATTEMPTS']} CoT samples @ T={os.environ['AGREE_TEMPERATURE']}
from parent `{parent_id}`, per-trace completion cap
{os.environ['AGREE_MAX_TRACE_TOKENS']} tokens.

Thresholds were REGISTERED BEFORE the pilot ran (defaults in
`agree_cot_run.py`; the reference points: the any-good-move self-distill lane
accepted ~0.75 of positions and the commentary slice grounds ~0.54, and a
structured commentary row costs ~47 loss tokens).

## Checks

| check | value | threshold | verdict | why |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

**Decision: {'GO -- generation continues to the ' + f'{COT_ROWS:,}-row slice' if go else 'NO-GO -- lane closed at the pilot gate; economics recorded below'}.**

## Economics

| metric | value |
| --- | --- |
| positions drawn | {agg['positions']:,} |
| argmax gate pass / fail | {agg['gate_pass']:,} / {agg['gate_fail']:,} |
| argmax == SF best | {_fmt(agg.get('argmax_best_rate'))} |
| argmax mean cp loss (all scored) | {_fmt(agg.get('argmax_mean_cp_loss'), 1)} |
| agreement kept / missed | {agg['agreement_kept']:,} / {agg['agreement_miss']:,} |
| samples per kept row | {_fmt(agg.get('samples_per_kept_row'), 1)} |
| mean completion tokens per kept row | {_fmt(agg.get('mean_tokens_per_kept_row'), 1)} |
| salvage kept (classic pool) | {agg['salvage_kept']:,} (overlap with agree: {agg['salvage_overlap']:,}) |
| salvage grounded rate | {_fmt(agg.get('salvage_grounded_rate'))} |
| candidate rejects illegal/no-reason/too-long/off-gate | {agg['cand_illegal']:,} / {agg['cand_no_reason']:,} / {agg['cand_too_long']:,} / {agg['cand_offgate']:,} |

Generation argmax policy stamp: `{dumps_safe(stamp, sort_keys=True)}`

*(written by `chess_trainer.agree_cot_run`; aggregated from
`{CHUNK_DIR}/*.stats.json`)*
"""
    verdict_tables.write(PILOT_MD, text)
    _write_json(PILOT_JSON, {"aggregate": {k: v for k, v in agg.items()},
                             "checks": checks, "go": go,
                             "parent_id": parent_id, "policy_stamp": stamp})
    print(f"[2/8] pilot report -> {PILOT_MD} ({'GO' if go else 'NO-GO'})")


def _run_pilot(parent_id: str, stamp: dict, rs: RunStatus) -> bool:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("pilot", {}).get("decided"):
        go = bool(campaign["pilot"]["go"])
        print(f"[2/8] pilot already decided: {'GO' if go else 'NO-GO'} (cached).")
        return go

    target = int(os.environ["AGREE_PILOT_POSITIONS"])
    per_chunk = int(os.environ["AGREE_POSITIONS_PER_CHUNK"])
    from chess_trainer.procpool import spawn_pool

    agg = _aggregate_chunk_stats()
    next_seed = SEED_BASE + agg["chunks"]
    if agg["positions"] < target:
        need = (target - agg["positions"] + per_chunk - 1) // per_chunk
        print(f"[2/8] pilot: {need} chunk(s) of ~{per_chunk} positions "
              f"({PROCS} procs) ...")
        with spawn_pool(PROCS) as pool:
            seeds = list(range(next_seed, next_seed + need))
            for _ in pool.map(_gen_agree_chunk, seeds):
                pass
        agg = _aggregate_chunk_stats()

    checks = _pilot_checks(agg)
    go = _pilot_go(checks)
    _write_pilot_report(agg, checks, go, parent_id, stamp)
    _update_campaign(pilot={"decided": True, "go": go,
                            "checks": checks,
                            "positions": agg["positions"]})
    rs.update(phase=f"pilot_{'go' if go else 'no_go'}", force=True)
    return go


# --------------------------------------------------------------------------- #
# Phase 3: slice build (chunks -> globally deduped slices -> registry)
# --------------------------------------------------------------------------- #
def _merge_chunks(pattern_suffix: str, out_path: str, cap: int | None) -> tuple[int, list[int]]:
    """Merge sealed chunk files (sorted) with a global FEN dedupe."""
    seen: set[str] = set()
    rows: list[str] = []
    plies: list[int] = []
    if os.path.isdir(CHUNK_DIR):
        for name in sorted(os.listdir(CHUNK_DIR)):
            if not name.endswith(pattern_suffix):
                continue
            if pattern_suffix == ".jsonl" and name.endswith(".classic.jsonl"):
                continue
            with open(os.path.join(CHUNK_DIR, name)) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        fen = obj["fen"]
                    except (json.JSONDecodeError, KeyError):
                        continue
                    if fen in seen:
                        continue
                    seen.add(fen)
                    rows.append(line)
                    plies.append(int(obj.get("ply", 0)))
    if cap is not None:
        rows, plies = rows[:cap], plies[:cap]
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        if rows:
            f.write("\n".join(rows) + "\n")
    os.replace(tmp, out_path)
    return len(rows), plies


def _ply_coverage(plies: list[int]) -> dict:
    if not plies:
        return {}
    return {
        "min_ply": min(plies),
        "median_ply": statistics.median(plies),
        "max_ply": max(plies),
        "frac_ply_ge_20": round(sum(p >= 20 for p in plies) / len(plies), 4),
        "frac_ply_ge_30": round(sum(p >= 30 for p in plies) / len(plies), 4),
    }


def _slice_params() -> dict:
    return {"seed_base": SEED_BASE, "source_sampler": RESUME_FROM,
            "max_cp_loss": MAX_CP_LOSS,
            "samples": int(os.environ["AGREE_SAMPLES"]),
            "attempts": int(os.environ["AGREE_ATTEMPTS"]),
            "temperature": float(os.environ["AGREE_TEMPERATURE"]),
            "max_trace_tokens": int(os.environ["AGREE_MAX_TRACE_TOKENS"]),
            "filter": "conclusion == shipped always-score argmax"}


def _slice_plies(path: str) -> list[int]:
    plies: list[int] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                plies.append(int(json.loads(line).get("ply", 0)))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    return plies


def _finalize_agree_slice(stamp: dict) -> tuple[int, dict, dict]:
    """Meta + mirror for an already-merged slice (resume-safe choke point).

    A restart between sealing the slice and pushing it must not leave the
    slice local-only (a served-from-cache run never pushes -- learned the
    hard way on the endgame cache)."""
    n = _count_rows(AGREE_SLICE)
    agg = _aggregate_chunk_stats()
    meta_path = AGREE_SLICE.replace(".jsonl", ".meta.json")
    meta = _read_json(meta_path)
    if not meta:
        meta = {"rows": n, "seed_base": SEED_BASE,
                "ply_coverage": _ply_coverage(_slice_plies(AGREE_SLICE)),
                "generation_stats": {k: v for k, v in agg.items()},
                "policy_stamp": stamp}
        _write_json(meta_path, meta)
    dataset_registry.ensure_pushed(AGREE_KEY, AGREE_SLICE, meta_path,
                                   params=_slice_params())
    return n, meta.get("ply_coverage") or {}, agg


def _build_agree_slice(stamp: dict) -> tuple[int, dict, dict]:
    if os.path.exists(AGREE_SLICE) and _count_rows(AGREE_SLICE) >= COT_ROWS:
        print("[3/8] agreement slice already built; verifying meta + mirror.")
        return _finalize_agree_slice(stamp)

    from chess_trainer.procpool import spawn_pool

    t0 = time.time()
    print(f"[3/8] building agreement slice: {COT_ROWS:,} unique-FEN rows ...")
    have, plies = _merge_chunks(".jsonl", AGREE_SLICE, COT_ROWS)
    agg = _aggregate_chunk_stats()
    next_seed = SEED_BASE + agg["chunks"]
    with spawn_pool(PROCS) as pool:
        while have < COT_ROWS:
            if agg["chunks"] >= MAX_CHUNKS:
                raise SystemExit(
                    f"AGREE_MAX_CHUNKS exhausted: {agg['chunks']} chunks but "
                    f"only {have:,}/{COT_ROWS:,} rows (yield "
                    f"{agg.get('yield_rows_per_position')}). Investigate "
                    "before raising AGREE_MAX_CHUNKS and re-arming.")
            seeds = list(range(next_seed, next_seed + PROCS))
            next_seed += PROCS
            for _ in pool.map(_gen_agree_chunk, seeds):
                pass
            have, plies = _merge_chunks(".jsonl", AGREE_SLICE, COT_ROWS)
            agg = _aggregate_chunk_stats()
            rate = have / max(1e-9, (time.time() - t0) / 3600)
            eta_h = (COT_ROWS - have) / max(1.0, rate)
            print(f"  merged {have:,}/{COT_ROWS:,} unique rows "
                  f"({rate:,.0f}/h incl. cache; ~{eta_h:.1f}h left)", flush=True)

    cov = _ply_coverage(plies)
    meta_path = AGREE_SLICE.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {
        "rows": have, "seed_base": SEED_BASE, "ply_coverage": cov,
        "generation_stats": {k: v for k, v in agg.items()},
        "policy_stamp": stamp,
    })
    dataset_registry.push(AGREE_KEY, AGREE_SLICE, meta_path, rows=have,
                          exhausted=False, params=_slice_params())
    print(f"  agreement slice ready: {have:,} rows in "
          f"{(time.time() - t0) / 60:.1f} min -> {AGREE_SLICE}")
    print(f"  coverage={cov}")
    return have, cov, agg


def _classic_params() -> dict:
    return {"seed_base": SEED_BASE, "source_sampler": RESUME_FROM,
            "max_cp_loss": MAX_CP_LOSS,
            "filter": "legal near-best traces NOT concluding the argmax"}


def _build_classic_slice() -> int:
    """Merge the salvage pool; trim + push iff it can fill the budget."""
    if os.path.exists(CLASSIC_SLICE):
        n = _count_rows(CLASSIC_SLICE)
        meta_path = CLASSIC_SLICE.replace(".jsonl", ".meta.json")
        if not _read_json(meta_path):
            _write_json(meta_path, {
                "rows": n, "seed_base": SEED_BASE,
                "ply_coverage": _ply_coverage(_slice_plies(CLASSIC_SLICE)),
                "note": "non-agreeing near-best salvage traces "
                        "(classic self-distill recipe)"})
        dataset_registry.ensure_pushed(CLASSIC_KEY, CLASSIC_SLICE, meta_path,
                                       params=_classic_params())
        return n
    n, plies = _merge_chunks(".classic.jsonl", CLASSIC_SLICE + ".all", None)
    if n < COT_ROWS:
        print(f"[3/8] classic salvage pool has {n:,} < {COT_ROWS:,} rows; "
              "classic arm will be SKIPPED (recorded in the campaign doc).")
        os.replace(CLASSIC_SLICE + ".all", CLASSIC_SLICE + ".short")
        return n
    with open(CLASSIC_SLICE + ".all") as f:
        rows = [ln.rstrip("\n") for ln in f if ln.strip()]
    rng = random.Random(SEED_BASE)
    rng.shuffle(rows)
    rows = rows[:COT_ROWS]
    tmp = CLASSIC_SLICE + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, CLASSIC_SLICE)
    os.remove(CLASSIC_SLICE + ".all")
    meta_path = CLASSIC_SLICE.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {"rows": COT_ROWS, "seed_base": SEED_BASE,
                            "ply_coverage": _ply_coverage(plies),
                            "note": "non-agreeing near-best salvage traces "
                                    "(classic self-distill recipe)"})
    dataset_registry.push(CLASSIC_KEY, CLASSIC_SLICE, meta_path,
                          rows=COT_ROWS, exhausted=False,
                          params=_classic_params())
    print(f"[3/8] classic salvage slice: {COT_ROWS:,} rows -> {CLASSIC_SLICE}")
    return COT_ROWS


def _build_comm_subslice() -> str:
    """Deterministic 12.8k-row control sub-slice of the commentary slice."""
    out = f"{ART}/{NS}_comm_ctl.jsonl"
    meta = out.replace(".jsonl", ".meta.json")
    if os.path.exists(out) and _count_rows(out) == COT_ROWS:
        dataset_registry.ensure_pushed(COMM_CTL_KEY, out, meta, params={})
        return out
    if dataset_registry.pull(COMM_CTL_KEY, out, meta) and _count_rows(out) == COT_ROWS:
        print(f"[4/8] control sub-slice {COMM_CTL_KEY} pulled ({COT_ROWS:,} rows).")
        return out
    src = f"{ART}/{NS}_comm_full.jsonl"
    src_meta = src.replace(".jsonl", ".meta.json")
    if not (dataset_registry.pull(cot_blend.DEFAULT_COT_KEY, src, src_meta)
            and os.path.exists(src)):
        raise SystemExit(f"cannot pull {cot_blend.DEFAULT_COT_KEY} for the control arm.")
    with open(src) as f:
        rows = [ln.rstrip("\n") for ln in f if ln.strip()]
    rng = random.Random(SEED_BASE)
    rng.shuffle(rows)
    rows = rows[:COT_ROWS]
    if len(rows) < COT_ROWS:
        raise SystemExit(f"commentary slice too small for the control: "
                         f"{len(rows):,} < {COT_ROWS:,}.")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, out)
    _write_json(meta, {"rows": COT_ROWS, "seed": SEED_BASE,
                       "source_key": cot_blend.DEFAULT_COT_KEY,
                       "note": "commentary-REPEAT control (rows already "
                               "consumed by this lineage; repeats declared)"})
    dataset_registry.push(COMM_CTL_KEY, out, meta, rows=COT_ROWS,
                          exhausted=False,
                          params={"source_key": cot_blend.DEFAULT_COT_KEY,
                                  "seed": SEED_BASE})
    os.remove(src)
    return out


# --------------------------------------------------------------------------- #
# Phase 4: corpora -- one fresh terse pool, per-arm 8% blends
# --------------------------------------------------------------------------- #
def _arms(classic_ok: bool) -> list[tuple[str, str, str]]:
    arms = [("agree", "agr_", AGREE_KEY),
            ("comm", "agcm_", COMM_CTL_KEY)]
    if classic_ok:
        arms.append(("classic", "agcl_", CLASSIC_KEY))
    return arms


def _corpus_path(arm: str) -> str:
    return f"{ART}/{NS}_{arm}_dataset.jsonl"


_FADVISE_BYTES = 256 * 1024 * 1024


def _stream_lines(path: str):
    """Yield lines as bytes, releasing page cache behind the read cursor."""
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


def _general_cache_path(need_total: int) -> str:
    min_depth = int(os.environ["PUBLIC_MIN_DEPTH"])
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, min_depth)
    key = general._cache_key(source, min_depth)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"general cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind.")
    rows = _count_rows(cache_path)
    if rows < need_total:
        raise SystemExit(
            f"general cache has {rows:,} rows < needed {need_total:,}; the "
            "offset or the cache is wrong -- refusing.")
    return cache_path


def _build_terse_pool() -> int:
    """The SHARED fresh terse pool at the ledger-resolved offset."""
    report = _read_json(REPORT_PATH)
    requested = int(os.environ["AGREE_GENERAL_OFFSET"])
    corpora = [_corpus_path(a) for a, _, _ in _arms(True)]
    offset = consumption_ledger.campaign_offset(
        requested, rows=TOTAL, label=NS, corpora=corpora, report=report)

    if os.path.exists(TERSE_POOL) and _count_rows(TERSE_POOL) == TOTAL:
        print(f"[4/8] terse pool cached ({TOTAL:,} rows at offset {offset:,}).")
        return offset

    cache_path = _general_cache_path(offset + TOTAL)
    resample = general._realistic_counters_enabled(None)
    print(f"[4/8] terse pool: rows [{offset:,}, {offset + TOTAL:,}) of "
          f"{cache_path} (realistic counters: {resample}) ...")
    tmp = TERSE_POOL + ".tmp"
    i = kept = 0
    with open(tmp, "w") as out:
        for raw in _stream_lines(cache_path):
            if not raw.strip():
                continue
            if i >= offset:
                line = raw.decode("utf-8").rstrip("\n")
                if resample:
                    obj = json.loads(line)
                    line = general.realistic_counter_example(
                        general.Example(**obj)).to_json()
                out.write(line + "\n")
                kept += 1
                if kept >= TOTAL:
                    break
            i += 1
    if kept < TOTAL:
        raise SystemExit(f"terse pool came up short: {kept:,} < {TOTAL:,}.")
    os.replace(tmp, TERSE_POOL)
    return offset


def _build_corpora(arms: list[tuple[str, str, str]], offset: int,
                   gen_stats: dict, cov: dict) -> dict:
    report = _read_json(REPORT_PATH)
    if report and all(os.path.exists(_corpus_path(a)) and
                      _count_rows(_corpus_path(a)) == TOTAL
                      for a, _, _ in arms):
        print("[4/8] corpora already built; skipping.")
        return report

    blends: dict[str, dict] = {}
    for arm, _prefix, key in arms:
        corpus = _corpus_path(arm)
        if os.path.exists(corpus) and _count_rows(corpus) == TOTAL and \
                report and (report.get("blends") or {}).get(arm):
            blends[arm] = report["blends"][arm]
            continue
        shutil.copyfile(TERSE_POOL, corpus)
        # Declare the FULL pulled interval: the blend swaps ~8% back out, but
        # burning those rows (0.02% of supply) is cheaper than the next
        # campaign overlapping rows this one trained on. Overlapping doses
        # union to the max, so the per-arm re-declare is not triple-counted.
        consumption_ledger.declare(
            corpus,
            intervals=[{"lane": consumption_ledger.general_lane(),
                        "start": offset, "rows": TOTAL}],
            note=f"{NS} arm {arm}: shared fresh terse pool, 8% tail swapped "
                 f"for {key}")
        declared_repeats = os.environ.pop("CONSUMPTION_DECLARE_REPEATS", None)
        try:
            if arm == CONTROL_ARM:
                # Re-serving consumed commentary rows IS the control; declare it.
                os.environ["CONSUMPTION_DECLARE_REPEATS"] = str(COT_ROWS)
            blend = cot_blend.blend_cot_slice(
                corpus,
                cot_key=key,
                fraction=COT_FRACTION,
                shuffle_seed=SEED_BASE,
                slice_out=f"{ART}/{NS}_{arm}_blend_slice.jsonl",
                max_repeats=1,
            )
        finally:
            if declared_repeats is None:
                os.environ.pop("CONSUMPTION_DECLARE_REPEATS", None)
            else:
                os.environ["CONSUMPTION_DECLARE_REPEATS"] = declared_repeats
        if blend.get("total_rows") != TOTAL:
            raise SystemExit(f"arm {arm}: corpus is {blend.get('total_rows')} "
                             f"rows, expected {TOTAL:,}.")
        if blend.get("unique_cot_rows", blend.get("cot_rows")) != COT_ROWS:
            raise SystemExit(f"arm {arm}: blended "
                             f"{blend.get('unique_cot_rows')} unique CoT rows, "
                             f"expected exactly {COT_ROWS:,} (no fill/repeat).")
        blends[arm] = blend
        print(f"[4/8] arm {arm}: {TOTAL:,} rows, 8% = {COT_ROWS:,} x {key}")

    report = {
        "general_offset": offset,
        "general_rows": TOTAL,
        "arms": [a for a, _, _ in arms],
        "blends": blends,
        "generation_stats": {k: v for k, v in gen_stats.items()},
        "ply_coverage": cov,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(REPORT_PATH, report)
    return report


# --------------------------------------------------------------------------- #
# Phase 5: train arms serially from the shared parent state
# --------------------------------------------------------------------------- #
def _seed_pointers(arms: list[tuple[str, str, str]], src: str) -> None:
    for _arm, prefix, _key in arms:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[5/8] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[5/8] seeded {name} from {RESUME_FROM}: {src}")


def _train_arm(arm: str, prefix: str, steps: int, step_offset: int,
               total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/{NS}_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/8] arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    for e in checkpoints.list_checkpoints(include_archived=True):
        rec = (e.get("metrics") or {}).get(NS) or {}
        if rec.get("arm") == arm and e.get("sampler_path"):
            print(f"[5/8] arm {arm} already trained per registry ({e['id']}).")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[5/8] training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}) ...")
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
        "SFT_MODES":        "terse,cot",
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
            f"arm {arm} trainer finished but left no completed status doc "
            f"({status_path}); refusing to continue.")
    return status


# --------------------------------------------------------------------------- #
# Phase 6: benches (wide sampled + shipped-argmax + CoT interface + explain)
# --------------------------------------------------------------------------- #
def _bench_jobs(arms: list[tuple[str, str, str]],
                arms_out: dict) -> list[bench_lanes.BenchJob]:
    jobs = []
    for arm, _, _ in arms:
        out = arms_out[arm]
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench", games=WB_GAMES,
            label=f"{arm}:wide_bench", campaign=RUN_ID))
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"),),
            label=f"{arm}:wide_bench_argmax", campaign=RUN_ID))
    return jobs


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing
    import math

    from chess_trainer import frozen_eval
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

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
    checkpoints.merge_metrics(ckpt_id, {"cot_interface": metrics})
    return metrics


def _explain_quality(ckpt_id: str) -> dict:
    """Explain-quality at the SERVING temperature (explain_bench recipe)."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("explain_quality")
    if existing:
        print(f"  explain quality already annotated on {ckpt_id}; skipping.")
        return existing
    from chess_trainer import explain_bench, frozen_eval

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    rows = pack[:explain_bench.BENCH_POSITIONS]
    score = explain_bench.bench_checkpoint(entry, rows)
    checkpoints.merge_metrics(ckpt_id, {"explain_quality": score})
    return score


# --------------------------------------------------------------------------- #
# Phase 7: Elo ladders (all arms, concurrent lanes)
# --------------------------------------------------------------------------- #
def _run_ladders(arms: list[tuple[str, str, str]], arms_out: dict,
                 rs: RunStatus) -> dict:
    from chess_trainer.elo_ladder import _shipped_policy_label

    levels = os.environ["AGREE_ELO_LEVELS"]
    games = int(os.environ["AGREE_ELO_GAMES"])
    policy = _shipped_policy_label()
    jobs = []
    for arm, _, _ in arms:
        out = arms_out[arm]
        jobs.append(elo_lanes.EloJob(
            sampler_path=out["sampler_path"],
            run_id=f"elo_{NS}_{arm}_{out['checkpoint_id']}",
            levels=levels, games=games,
            checkpoint_id=out["checkpoint_id"],
            policy=policy, label=arm))
    print(f"[7/8] rating {len(jobs)} arm(s): {games} games x {levels}")
    landed = elo_lanes.run_ladders(jobs, rs=rs)
    ratings = {}
    for arm, _, _ in arms:
        ratings[arm] = verdict_fallback.registry_elo(arms_out[arm]["checkpoint_id"])
    return {"landed": {j.label: landed.get(j.run_id) for j in jobs},
            "ratings": ratings}


# --------------------------------------------------------------------------- #
# Phase 8: pre-registered decision + verdict
# --------------------------------------------------------------------------- #
def _metric(arms_out: dict, arm: str, *path) -> float:
    cur = arms_out.get(arm) or {}
    for p in path:
        cur = (cur or {}).get(p) if isinstance(cur, dict) else None
    return float("nan") if cur is None else float(cur)


def _noise_threshold(games: int) -> float:
    return ab_stats.cross_arm_threshold(games)


def _decide(arms_out: dict, thr: float, ratings: dict,
            explain_floor: float) -> tuple[str, list[str], dict]:
    """The pre-registered adopt-or-close rule (module docstring).

    Returns (decision, notes, guard detail) with decision in
    {"adopt_agree", "close"}. Parity with the commentary-repeat control on
    every axis is enough to adopt (renewability breaks the tie); any guard
    failure closes the lane.
    """
    notes: list[str] = []
    guards: dict[str, bool | None] = {}
    a, c = "agree", CONTROL_ARM

    smp_a = _metric(arms_out, a, "wide_bench", "sampled", "match_score")
    smp_c = _metric(arms_out, c, "wide_bench", "sampled", "match_score")
    agx_a = _metric(arms_out, a, "wide_bench_argmax", "greedy", "match_score")
    agx_c = _metric(arms_out, c, "wide_bench_argmax", "greedy", "match_score")
    grd_a = _metric(arms_out, a, "explain_quality", "grounded_claim_rate")
    grd_c = _metric(arms_out, c, "explain_quality", "grounded_claim_rate")

    guards["cot_guard"] = bool(arms_out[a].get("cot_guard_ok"))
    if not guards["cot_guard"]:
        notes.append(f"agree FAILS the CoT-interface guard vs the parent: "
                     f"{arms_out[a].get('cot_guard')}")

    ok = smp_a == smp_a and smp_c == smp_c and smp_a >= smp_c - thr
    guards["sampled_match"] = bool(ok)
    notes.append(f"sampled match: agree {smp_a:.3f} vs {c} {smp_c:.3f} "
                 f"(band ±{thr:.3f}) -> {'OK' if ok else 'FAIL'}")

    ok = agx_a == agx_a and agx_c == agx_c and agx_a >= agx_c - thr
    guards["argmax_match"] = bool(ok)
    notes.append(f"shipped-argmax match: agree {agx_a:.3f} vs {c} {agx_c:.3f} "
                 f"(band ±{thr:.3f}) -> {'OK' if ok else 'FAIL'}")

    floor = max(explain_floor, (grd_c - EXPLAIN_DROP) if grd_c == grd_c else explain_floor)
    ok = grd_a == grd_a and grd_a >= floor
    guards["explain_grounded"] = bool(ok)
    notes.append(f"explain grounded @ serving temp: agree "
                 f"{grd_a if grd_a == grd_a else None} vs floor {floor:.3f} "
                 f"(control {grd_c if grd_c == grd_c else None}, routing min "
                 f"{explain_floor:.2f}) -> {'OK' if ok else 'FAIL'}")

    # registry_elo returns the full rating block (dict with elo + CI) when the
    # ladder annotated one; rating_point is the shared extractor every verdict
    # consumer uses (a bare isinstance() check here once mis-read a rated arm
    # as "unrated" and failed the guard closed).
    elo_a = verdict_fallback.rating_point(ratings.get(a))
    elo_c = verdict_fallback.rating_point(ratings.get(c))
    ok = elo_a is not None and elo_c is not None and elo_a >= elo_c - ELO_TIE_BAND
    guards["elo_ladder"] = bool(ok)
    notes.append(f"ladder: agree {_fmt_rating(ratings.get(a))} vs {c} "
                 f"{_fmt_rating(ratings.get(c))} "
                 f"(tie band {ELO_TIE_BAND:.0f}) -> {'OK' if ok else 'FAIL'}")

    decision = "adopt_agree" if all(guards.values()) else "close"

    # A WIN claim (stronger than adopt-on-parity) needs corroboration.
    if decision == "adopt_agree" and smp_a - smp_c > thr:
        axis = [(arm, _metric(arms_out, arm, "wide_bench", "sampled",
                              "match_score"))
                for arm in arms_out]
        winner, corro, cnotes = verdict_fallback.corroborate(
            a, thr, axis_points=axis, control=c, ratings=ratings, label=NS)
        notes.extend(cnotes if isinstance(cnotes, list) else [str(cnotes)])
        notes.append(
            f"sampled-match WIN claim ({smp_a - smp_c:+.3f} > {thr:.3f}) "
            + ("CORROBORATED" if winner else
               "NOT corroborated -- adoption stands on the parity rule; "
               "the verdict records parity, not a win"))
    return decision, notes, guards


def _fmt(v, nd=3):
    if v is None:
        return "--"
    if isinstance(v, float):
        if v != v:
            return "--"
        return f"{v:.{nd}f}"
    return str(v)


def _fmt_rating(v) -> str:
    """Rating cell text: a full rating block quotes its display string."""
    if isinstance(v, dict):
        disp = v.get("display")
        if disp:
            return str(disp)
    point = verdict_fallback.rating_point(v)
    return "--" if point is None else f"{point:.0f}"


def _write_verdict(arms: list[tuple[str, str, str]], arms_out: dict,
                   parent_id: str, parent_iface: dict, decision: str,
                   notes: list[str], guards: dict, ratings: dict, thr: float,
                   report: dict, pilot: dict, explain_floor: float) -> str:
    gen = report.get("generation_stats") or {}
    rows = []
    for arm, _, key in arms:
        o = arms_out[arm]
        rows.append(
            f"| {arm} | {key} | {o['checkpoint_id']} "
            f"| {_fmt(_metric(arms_out, arm, 'wide_bench', 'sampled', 'match_score'))} "
            f"| {_fmt(_metric(arms_out, arm, 'wide_bench_argmax', 'greedy', 'match_score'))} "
            f"| {'PASS' if o.get('cot_guard_ok') else 'FAIL'} "
            f"| {_fmt(_metric(arms_out, arm, 'explain_quality', 'grounded_claim_rate'))} "
            f"| {_fmt_rating(ratings.get(arm))} |")
    guard_rows = [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in guards.items()]
    outcome = ("ADOPT -- the agreement slice becomes the default CoT fill "
               "for future corpus builds (set `cot_blend.DEFAULT_COT_KEY = "
               f"\"{AGREE_KEY}\"`; regeneration recipe in this module)."
               if decision == "adopt_agree" else
               "CLOSE -- the lane records its economics below; the commentary "
               "slice (with declared repeats) stays the default CoT fill.")
    text = f"""# Agreement-filtered on-policy CoT -- verdict ({'ADOPTED' if decision == 'adopt_agree' else 'LANE CLOSED'})

Task #541. Fixed-budget A/B from parent `{parent_id}` ({RESUME_FROM}):
{TOTAL:,} rows/arm, ~8% CoT budget = {COT_ROWS:,} rows, arms differing ONLY
in the blend fill. Control re-serves the exhausted commentary slice with
declared repeats; the agreement arm serves FRESH traces that conclude exactly
the shipped policy's argmax move (cp gate <= {MAX_CP_LOSS} on the argmax).

**Decision rule (pre-registered in `agree_cot_run.py` before any arm ran):**
adopt iff CoT guard passes AND sampled + shipped-argmax match are within the
±{thr:.3f} noise band of control (or better) AND explain groundedness at the
serving temperature clears max(routing floor {explain_floor:.2f},
control − {EXPLAIN_DROP:.2f}) AND ladder Elo is within {ELO_TIE_BAND:.0f} of
control. Parity adopts (the control's supply is finite and spent; agreement
supply is renewable). A beyond-noise WIN claim additionally needs
`verdict_fallback.corroborate`.

## Outcome

**{outcome}**

## Arms

| arm | slice | checkpoint | sampled match | argmax match | CoT guard | grounded@serve | Elo |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

Parent CoT interface reference: greedy legal {_fmt(parent_iface.get('greedy_legal_rate'))},
grounded {_fmt(parent_iface.get('grounded_claim_rate'))} (guard thresholds in `cot_guard`).

## Guards (agree vs control)

| guard | verdict |
| --- | --- |
{chr(10).join(guard_rows)}

## Decision notes

{chr(10).join('- ' + n for n in notes)}

## Generation economics (whole run, from chunk stats)

| metric | value |
| --- | --- |
| positions drawn | {gen.get('positions', 0):,} |
| argmax gate pass rate | {_fmt(gen.get('gate_pass_rate'))} |
| agreement keep rate (given gate) | {_fmt(gen.get('keep_rate_given_gate'))} |
| yield (rows/position) | {_fmt(gen.get('yield_rows_per_position'))} |
| samples per kept row | {_fmt(gen.get('samples_per_kept_row'), 1)} |
| mean completion tokens/kept row | {_fmt(gen.get('mean_tokens_per_kept_row'), 1)} |
| grounded claim rate (keeps) | {_fmt(gen.get('grounded_claim_rate'))} |
| salvage rows (classic pool) | {gen.get('salvage_kept', 0):,} |
| recorded-production positions used | {gen.get('recorded_positions', 0):,} |

Pilot: {PILOT_MD} (decided {'GO' if (pilot or {}).get('go') else 'NO-GO'} at
{(pilot or {}).get('positions', 0):,} positions).

*(published by `chess_trainer.agree_cot_run` through `verdict_tables.write`)*
"""
    verdict_tables.write(VERDICT_PATH, text)
    return outcome


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"AGREEMENT-FILTERED ON-POLICY COT  ({NS})  budget={TOTAL:,}/arm  "
          f"blend={COT_ROWS:,} rows  gate<={MAX_CP_LOSS}cp  from {RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size}")
    print("=" * 70)
    _update_campaign(state="in_progress", total_rows=TOTAL, budget_rows=COT_ROWS)

    steps_per_arm = (TOTAL + BATCH - 1) // BATCH
    rs = RunStatus(RUN_ID, kind="sft", phase="lineage",
                   total_steps=steps_per_arm * 2,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        parent_id, parent_sampler, src_state = _resolve_lineage()
        os.environ["AGREE_SAMPLER_PATH_RESOLVED"] = parent_sampler
        os.environ.setdefault("AGREE_RECORDED_POOL", POOL_PATH)
        stamp = engine_policy.bench_policy_stamp(
            replace(engine_policy.shipped_config(), opening_variance=False),
            label=f"{NS} generation argmax",
            notes=("opening variance pinned OFF for deterministic gating "
                   "(generation, not serving)",))
        _update_campaign(parent_id=parent_id, policy_stamp=stamp)

        rs.update(phase="recorded_pool", force=True)
        _build_recorded_pool()

        go = _run_pilot(parent_id, stamp, rs)
        if not go:
            _update_campaign(state="done", recommendation="NO-GO at pilot; "
                             "lane closed (economics in the pilot report)")
            rs.finish(note="pilot NO-GO; lane closed cleanly")
            print(f"\nPilot NO-GO -- lane closed. Report: {PILOT_MD}")
            return

        rs.update(phase="slice", force=True)
        _rows, cov, gen_stats = _build_agree_slice(stamp)
        classic_rows = _build_classic_slice()
        classic_ok = classic_rows >= COT_ROWS
        arms = _arms(classic_ok)
        _update_campaign(classic_arm=classic_ok, classic_rows=classic_rows,
                         arms=[a for a, _, _ in arms])
        total_steps = steps_per_arm * len(arms)
        rs.update(total_steps=total_steps, force=True)

        _build_comm_subslice()
        _seed_pointers(arms, src_state)
        rs.update(phase="corpora", force=True)
        offset = _build_terse_pool()
        report = _build_corpora(arms, offset, gen_stats, cov)

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, _key) in enumerate(arms):
            status = _train_arm(arm, prefix, steps_per_arm,
                                idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"]}

        rs.update(phase="bench", force=True)
        bench_lanes.run_benches(_bench_jobs(arms, arms_out), rs=rs)
        for arm, _, _ in arms:
            out = arms_out[arm]
            entry = checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
            m = entry.get("metrics") or {}
            for key in ("wide_bench", "wide_bench_argmax"):
                if not m.get(key):
                    raise SystemExit(f"arm {arm}: bench lane left no "
                                     f"metrics.{key} on {out['checkpoint_id']}")
                out[key] = m[key]

        parent_entry = checkpoints.get_checkpoint(parent_id)
        parent_iface = _cot_interface_bench(parent_id, parent_entry["sampler_path"])
        for arm, _, _ in arms:
            out = arms_out[arm]
            print(f"\nbenching interfaces for arm {arm} ({out['checkpoint_id']}) ...")
            out["cot_interface"] = _cot_interface_bench(
                out["checkpoint_id"], out["sampler_path"])
            guard, ok = cot_guard.cot_guard(parent_iface, out["cot_interface"])
            out["cot_guard"], out["cot_guard_ok"] = guard, ok
            out["explain_quality"] = _explain_quality(out["checkpoint_id"])

        rs.update(phase="ladder", force=True)
        ladder = _run_ladders(arms, arms_out, rs)
        ratings = ladder["ratings"]

        thr = _noise_threshold(WB_GAMES)
        explain_floor = checkpoints.explain_grounded_min()
        decision, notes, guards = _decide(arms_out, thr, ratings, explain_floor)
        pilot = (_read_json(CAMPAIGN_PATH) or {}).get("pilot") or {}
        outcome = _write_verdict(arms, arms_out, parent_id, parent_iface,
                                 decision, notes, guards, ratings, thr,
                                 report, pilot, explain_floor)

        for arm, _, key in arms:
            out = arms_out[arm]
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"Agreement-CoT A/B arm {arm} (slice={key}, "
                       f"{COT_ROWS:,}-row budget, {TOTAL // 1000}k rows, "
                       f"from {RESUME_FROM}) sampled match "
                       f"{_fmt(_metric(arms_out, arm, 'wide_bench', 'sampled', 'match_score'))}"),
                metrics={NS: {"arm": arm, "slice_key": key,
                              "budget_rows": COT_ROWS,
                              "cot_guard": out.get("cot_guard"),
                              "cot_guard_ok": out.get("cot_guard_ok"),
                              "decision": decision}},
                merge=True,
            )

        slim = {}
        for arm2, o in arms_out.items():
            slim[arm2] = {k: v for k, v in o.items() if k != "cot_interface"}
            iface = o.get("cot_interface") or {}
            slim[arm2]["cot_interface"] = {k: v for k, v in iface.items()
                                           if k != "per_position"}
            eq = slim[arm2].get("explain_quality") or {}
            slim[arm2]["explain_quality"] = {k: v for k, v in eq.items()
                                             if k != "transcripts"}
        _write_json(RESULTS_PATH, {
            "parent_id": parent_id,
            "corpus_report": {k: v for k, v in report.items()
                              if k != "blends"},
            "arms": slim,
            "ratings": ratings,
            "noise_threshold": thr,
            "decision": decision,
            "decision_notes": notes,
            "guards": guards,
        })
        _update_campaign(state="done", decision=decision,
                         recommendation=outcome)
        rs.finish(note=f"{NS} complete: {decision}")
        print(f"\nCampaign complete: {decision}\n{outcome}")
        if decision == "adopt_agree":
            print(f"NEXT: set cot_blend.DEFAULT_COT_KEY = \"{AGREE_KEY}\" "
                  "(one-line follow-up commit) so future corpus builds fill "
                  "from the agreement slice by default.")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
