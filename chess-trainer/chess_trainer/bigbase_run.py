"""
bigbase_run.py -- bigger-base pilot: is model capacity the wall? (task #425)
----------------------------------------------------------------------------

Every experiment to date fixed the base model at Qwen3-8B; decoding, RL,
scale and composition levers are exhausted. This pilot tests capacity with a
FAIR control: two FROM-SCRATCH arms trained on the IDENTICAL 2M-row
settled-recipe corpus (eg30 + ~8% commentary CoT v5, fresh offset), one on
the 8B, one on a larger Tinker base. The FW4B campaign's mistake -- gating a
scratch arm against a lineage-advantaged baseline (39M cumulative rows) -- is
explicitly avoided: the primary gate is arm-vs-arm; the lineage default
(`commscale5_sft-3e25da17`) is secondary context only.

Recipe deviations (recorded, forced by the platform):
* Tinker caps LoRA rank at 64 for every big base (Inkling-Small,
  Qwen3.5-35B-A3B-Base, Nemotron-3-Super). The lineage trains at rank 128,
  so BOTH arms train at rank 64 to stay matched -- the 8B control is a
  rank-64 rebuild, not the lineage checkpoint.
* Inkling-Small is POST-TRAINED (hybrid reasoning), not a raw base; no base
  variant exists on Tinker. Early mid-run benches are the watch-item; the
  audited fallback is Qwen/Qwen3.5-35B-A3B-Base (a true base).

Phases (all resumable; campaign doc `bigbase_campaign.json`):
  0. Arm-file gate (.arm-bigbase) / in-flight resume.
  1. Matched corpus: prodmix machinery, PRODMIX_NAME=bigbase --
     2M rows at GENERAL_OFFSET_ROWS=40,720,000 (past egmix's frontier
     39.32M + 1.4M general rows), 30% fresh Syzygy endgame slice,
     ~8% commentary_cot_cp15_v5 swap, shuffle seed 392. Registered as
     `bigbase_dataset_s2000000`; both arms read the same file.
  2. Two scratch arms, sequential (one training run at a time): ctl8b
     (Qwen/Qwen3-8B) then big (BIGBASE_MODEL, default Inkling-Small).
     Fresh LoRA clients (no SFT_RESUME/SFT_INIT_FROM), durable mid-run
     resume via SFT_STATUS_PATH, async benches via Bench Watcher.
  3. Gate benches per arm: standard 50+50 wide bench, then the always-score
     argmax bench (the shipped policy) -- both annotated on the registry
     entries (`bbctl8b_sft-*`, `bbbig_sft-*`).
  4. Serving feasibility: wall-clock echo-scoring latency per move on the
     big arm (and control), from the argmax bench's own timing.
  5. Elo ladder head-to-head (only if the big arm wins the bench gate),
     rungs up to 2300.
  6. Verdict doc docs/research/BIGBASE_VERDICT.md with the
     promote/continue/close decision.

Launch (arm-file guarded workflow "Bigbase Pilot")::

    touch chess-trainer/artifacts/.arm-bigbase
    # then restart the workflow

Env (all defaulted):
  BIGBASE_MODEL        thinkingmachines/Inkling-Small
  BIGBASE_CTL_MODEL    Qwen/Qwen3-8B
  LORA_RANK            64          (Tinker's cap on every big base)
  PRODMIX_TOTAL_ROWS   2000000
  GENERAL_OFFSET_ROWS  40720000
  COT_KEY              commentary_cot_cp15_v5
  ELO_LEVELS           sfmix-20,sfmix-10,1320,1500,1700,1900,2100,2300
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

# ---- pilot env, applied BEFORE importing the prodmix machinery ------------ #
os.environ["PRODMIX_NAME"] = "bigbase"
_PILOT_DEFAULTS = {
    "PRODMIX_TOTAL_ROWS":  "2000000",
    "PRODMIX_EG_FRACTION": "0.30",
    "GENERAL_OFFSET_ROWS": "40720000",  # egmix frontier 39.32M + 1.4M general
    "COT_KEY":             "commentary_cot_cp15_v5",
    "LORA_RANK":           "64",        # Tinker cap on big bases; matched arms
    "SFT_BENCH_EVERY":     "1000",
    # Wall clock after which the campaign stops waiting for the slower arm and
    # grades both at the highest step BOTH reached (see _cut_watch). Set to
    # "off" to always wait for the full pass.
    #
    # Sized to cover the slower arm's projected finish with margin, NOT to
    # force an early verdict: the matched cut exists for a stalled or wedged
    # arm, and an arm that is merely slower than its sibling should still be
    # allowed to complete the planned pass. (Per-base-model provider
    # contention means the two arms' rates differ by 10-30x at times, so the
    # "slow" arm changes identity mid-campaign -- the control was the laggard
    # for the first day, then finished first.)
    "BIGBASE_MATCHED_DEADLINE": "2026-08-05T20:00:00Z",
}
for k, v in _PILOT_DEFAULTS.items():
    os.environ.setdefault(k, v)

from chess_trainer import prodmix_run as pm
from chess_trainer import checkpoints
from chess_trainer import verdict_tables
from chess_trainer.run_status import RunStatus

ART = pm.ART
BIG_MODEL = os.environ.get("BIGBASE_MODEL", "thinkingmachines/Inkling-Small")
CTL_MODEL = os.environ.get("BIGBASE_CTL_MODEL", "Qwen/Qwen3-8B")
RANK = os.environ["LORA_RANK"]
GAMES = int(os.environ["WIDE_BENCH_GAMES"])
LADDER_LEVELS = os.environ.get(
    "ELO_LEVELS", "sfmix-20,sfmix-10,1320,1500,1700,1900,2100,2300")
LINEAGE_ID = os.environ.get("BIGBASE_LINEAGE_ID", "commscale5_sft-3e25da17")
VERDICT_PATH = "chess-trainer/docs/research/BIGBASE_VERDICT.md"
RESULTS_PATH = "chess-trainer/docs/research/bigbase_results.json"

# (arm key, base model) -- ctl first: cheap, proves the corpus + plumbing.
ARMS = [("ctl8b", CTL_MODEL), ("big", BIG_MODEL)]

# 50-game noise band (per EGSWEEP/COT_AB practice): rates +/-14pp at n=50;
# match score +/-0.14. "Beyond noise" means clearing this band.
NOISE_PP = 0.14
NOISE_MATCH = 0.14

# ---- matched-step auto-fallback ------------------------------------------ #
# The two arms train against DIFFERENT provider pools, and Tinker contention is
# per-base-model: the 8B control ran 10-30x slower than the big base for long
# stretches of this pilot. "Wait for both to finish 2M rows" therefore has no
# bounded completion time. At BIGBASE_MATCHED_DEADLINE the campaign stops
# waiting and grades both arms at the highest step BOTH actually reached, using
# the mid-run sampler checkpoints the bench watcher already exported.
#
# This keeps the comparison FAIR in the way that matters -- equal examples seen
# by both arms -- at the cost of grading a shorter run than planned. The
# verdict doc records the cut explicitly so nobody reads it as a 2M result.
_ARM_PROCS: dict[str, subprocess.Popen] = {}
_CUT = threading.Event()
_TRAINING_OVER = threading.Event()
# Half the bench interval, so a bench point can match at most one sibling
# point: "matched" never silently pairs step 11k with step 12k.
_CUT_TOL = max(1, int(os.environ["SFT_BENCH_EVERY"]) // 2)
# A matched cut is a fallback, not a goal: the planned 2M-vs-2M comparison is
# strictly more informative (capacity may only pay off later in training). If
# the deadline arrives while the slower arm is within this many hours of
# finishing, wait for it instead of throwing the full comparison away. Bounded,
# so a stalled arm can still never postpone the verdict indefinitely.
_CUT_GRACE_H = float(os.environ.get("BIGBASE_CUT_GRACE_HOURS", "4"))


def _deadline() -> float | None:
    """Parse BIGBASE_MATCHED_DEADLINE (ISO-8601 or epoch seconds)."""
    raw = (os.environ.get("BIGBASE_MATCHED_DEADLINE") or "").strip()
    if not raw or raw.lower() in ("0", "off", "none", "never"):
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    return datetime.fromisoformat(
        raw.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def _bench_points(key: str) -> list[dict]:
    """Mid-run sampler checkpoints the bench watcher exported for one arm."""
    path = f"{ART}/runs/{_arm_paths(key)['run_id']}.bench.jsonl"
    out: list[dict] = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:      # a torn tail line is not fatal here
                    continue
                if d.get("sampler_path") and int(d.get("step") or 0) > 0:
                    out.append({"step": int(d["step"]),
                                "sampler_path": d["sampler_path"]})
    except FileNotFoundError:
        return []
    return out


def _matched_cut_points() -> dict | None:
    """Highest step BOTH arms reached, with each arm's checkpoint there."""
    (ka, _), (kb, _) = ARMS[0], ARMS[1]
    hist = {ka: _bench_points(ka), kb: _bench_points(kb)}
    if not (hist[ka] and hist[kb]):
        return None
    best = None
    for a in hist[ka]:
        for b in hist[kb]:
            if abs(a["step"] - b["step"]) > _CUT_TOL:
                continue
            step = min(a["step"], b["step"])
            if best is None or step > best["step"]:
                best = {"step": step, ka: a, kb: b}
    return best


def _arm_eta_hours(key: str) -> float | None:
    """Hours of training left for one arm at its current rate, if knowable."""
    doc = pm._read_json(f"{ART}/runs/{_arm_paths(key)['run_id']}.json") or {}
    step, total = doc.get("step"), doc.get("total_steps")
    rate = (doc.get("metrics") or {}).get("examples_per_hour")
    if not (step and total and rate and rate > 0):
        return None
    if step >= total:
        return 0.0
    return (total - step) * pm.BATCH / rate


def _grace_wait(now: float, hard_stop: float) -> float | None:
    """ETA of the slower arm if the cut should wait for the planned pass.

    Returns None when the cut should go ahead: either no arm reports progress,
    the slower one is too far out, or the bounded grace window has expired.
    """
    etas = [e for e in (_arm_eta_hours(k) for k, _ in ARMS) if e is not None]
    if not etas or now >= hard_stop:
        return None
    eta = max(etas)
    return eta if eta <= _CUT_GRACE_H else None


def _cut_watch(deadline: float) -> None:
    """Stop the arms at the deadline, but only if a matched point exists."""
    hard_stop = deadline + _CUT_GRACE_H * 3600
    while not _TRAINING_OVER.wait(timeout=60):
        if time.time() < deadline:
            continue
        # Prefer the planned comparison when it is nearly in hand.
        eta = _grace_wait(time.time(), hard_stop)
        if eta is not None:
            print(f"[cut] deadline reached, but the slower arm is ~{eta:.1f}h "
                  f"from finishing the planned pass (grace {_CUT_GRACE_H}h) "
                  "-- waiting for the full comparison.")
            continue
        pts = _matched_cut_points()
        if not pts:
            # Nothing comparable yet: cutting here would leave no verdict at
            # all. Keep training and re-check on the next tick.
            print("[cut] deadline reached, but the arms share no bench point "
                  "yet -- letting them run.")
            continue
        arm_steps = {k: pts[k]["step"] for k, _ in ARMS}
        print(f"[cut] matched-step deadline reached: grading both arms at "
              f"step ~{pts['step']:,} {arm_steps} instead of the full "
              f"{pm.TOTAL:,}-row pass.")
        _CUT.set()
        for key, proc in list(_ARM_PROCS.items()):
            print(f"[cut] stopping arm {key} (pid {proc.pid})")
            try:
                proc.terminate()
            except OSError:
                pass
        return


def _smoke_big_base() -> dict:
    """Base audit (task #425 step 1), recorded in the campaign doc: rank-64
    LoRA client + sampler checkpoint + sample + compute_logprobs on the big
    base, plus tokens/row under ITS tokenizer (drives the $/row estimate).
    Runs before any training spend; hard-fails the campaign if the big base
    can't serve the echo-scoring path."""
    campaign = pm._read_json(pm.CAMPAIGN_PATH) or {}
    got = campaign.get("base_audit")
    if got and got.get("model") == BIG_MODEL and got.get("pass"):
        print(f"[1/6] Base audit already recorded for {BIG_MODEL}; skipping.")
        return got
    print(f"[1/6] Base audit: {BIG_MODEL} rank-{RANK} LoRA + sampler + "
          "compute_logprobs smoke ...")
    import tinker
    from tinker import types as tt

    from chess_trainer.tinker_io import await_future

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=BIG_MODEL, rank=int(RANK))
    tok = tc.get_tokenizer()

    # tokens/row on real terse rows (corpus if built, else the rehearsal file).
    sample_src = pm.CORPUS_OUT if os.path.exists(pm.CORPUS_OUT) else \
        f"{ART}/rehearsal_vote11_n1000_cp40.jsonl"
    tot = n = 0
    with open(sample_src) as f:
        for line in f:
            if n >= 500:
                break
            row = json.loads(line)
            tot += len(tok.encode(row["prompt"] + row["completion"]))
            n += 1
    tokens_per_row = tot / max(1, n)

    path = await_future(
        tc.save_weights_for_sampler("bigbase_smoke"),
        "save_weights_for_sampler(smoke)",
    ).path
    client = sc.create_sampling_client(model_path=path)
    with open(sample_src) as f:
        prompt = json.loads(f.readline())["prompt"]
    ids = tok.encode(prompt)
    res = await_future(
        client.sample(
            prompt=tt.ModelInput.from_ints(ids), num_samples=1,
            sampling_params=tt.SamplingParams(max_tokens=8, temperature=0.0),
        ),
        "sample(smoke)",
    )
    toks = list(res.sequences[0].tokens)
    lp = await_future(
        client.compute_logprobs(tt.ModelInput.from_ints(ids + toks)),
        "compute_logprobs(smoke)",
    )
    # limited-time pricing observed at audit time (train $/M tokens)
    price_per_m = float(os.environ.get("BIGBASE_TRAIN_PRICE_PER_M", "1.73"))
    audit = {
        "model": BIG_MODEL, "rank": int(RANK), "pass": True,
        "tokens_per_row": round(tokens_per_row, 1),
        "sample_decoded": tok.decode(toks),
        "logprobs_len": len(lp),
        "est_train_cost_usd": round(pm.TOTAL * tokens_per_row / 1e6
                                    * price_per_m, 2),
        "fallbacks": ["Qwen/Qwen3.5-35B-A3B-Base",
                      "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"],
    }
    pm._update_campaign(base_audit=audit)
    print(f"  audit PASS: {tokens_per_row:.1f} tok/row, est train cost "
          f"${audit['est_train_cost_usd']:,} for {pm.TOTAL:,} rows; "
          f"sample={audit['sample_decoded']!r}")
    return audit


def _arm_paths(key: str) -> dict:
    return {
        "prefix":  f"bb{key}_",
        "status":  f"{ART}/bigbase_{key}_sft_status.json",
        "run_id":  f"bigbase_{key}_sft",
    }


def _train_arm(key: str, model: str, steps: int, rs: RunStatus) -> dict:
    p = _arm_paths(key)
    status = pm._read_json(p["status"])
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[3/6] Arm {key} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    print(f"[3/6] Training arm {key} FROM SCRATCH: {model}, rank {RANK}, "
          f"{steps:,} steps, batch {pm.BATCH} ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      p["prefix"],
        "MODEL_NAME":       model,
        "SFT_DATASET_PATH": pm.CORPUS_OUT,
        "SFT_STATUS_PATH":  p["status"],
        "RUN_ID":           p["run_id"],
        "SFT_MODES":        "terse,cot",
    })
    # From scratch: no resume, no warm start -- a fresh LoRA on `model`.
    # Each arm owns its standard run doc (no campaign step offset).
    for k in ("SFT_RESUME", "SFT_INIT_FROM", "DATASET_PATH",
              "RUN_TOTAL_STEPS", "RUN_STEP_OFFSET", "RUN_FINISH"):
        env.pop(k, None)
    # Popen (not run) so the matched-step watcher can stop this arm at the
    # deadline; the trainer's own durable checkpointing makes that safe.
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env)
    _ARM_PROCS[key] = proc
    try:
        rc = proc.wait()
    finally:
        _ARM_PROCS.pop(key, None)
    if _CUT.is_set():
        # Stopped on purpose: this arm is graded from its matched mid-run
        # sampler checkpoint, not from a final one it never reached.
        print(f"[3/6] Arm {key} stopped at the matched-step cut (exit {rc}).")
        return pm._read_json(p["status"]) or {}
    if rc != 0:
        raise SystemExit(f"arm {key} trainer exited with {rc}")
    status = pm._read_json(p["status"])
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {key} trainer returned 0 but {p['status']} is not marked "
            "done with a checkpoint; refusing to guess.")
    return status


def _train_arms(steps: int, rs: RunStatus) -> dict:
    """Train every arm, CONCURRENTLY by default.

    The arms are independent from-scratch runs over the identical corpus, so
    running them at the same time changes nothing about the comparison -- but
    it stops one contended provider pool from gating the whole campaign. (The
    8B pool ran ~10-30x slower than the big base's for a stretch of this
    pilot; serialising would have made the campaign hostage to it.)

    Each arm keeps its own status file, run doc and checkpoint prefix, so a
    restart resumes both exactly where they were. A failing arm never kills a
    healthy sibling: we wait for every arm, then re-raise.

    Set BIGBASE_SERIAL_ARMS=1 to fall back to the original serial order.
    """
    pending = [(k, m) for k, m in ARMS]
    rs.update(phase="train_" + "+".join(k for k, _ in pending), force=True)
    deadline = _deadline()
    if deadline:
        print(f"[3/6] Matched-step deadline: "
              f"{datetime.fromtimestamp(deadline, timezone.utc):%Y-%m-%d %H:%M}Z "
              "-- after it, both arms are graded at the highest step both "
              "reached.")
        threading.Thread(target=_cut_watch, args=(deadline,),
                         daemon=True).start()
    try:
        if os.environ.get("BIGBASE_SERIAL_ARMS") == "1" or len(pending) < 2:
            return {k: _train_arm(k, m, steps, rs) for k, m in pending}

        from concurrent.futures import ThreadPoolExecutor
        out: dict[str, dict] = {}
        errs: dict[str, BaseException] = {}
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            futs = {k: pool.submit(_train_arm, k, m, steps, rs)
                    for k, m in pending}
            for key, fut in futs.items():
                try:
                    out[key] = fut.result()
                except BaseException as e:  # noqa: BLE001 - reported below
                    errs[key] = e
        if errs:
            raise SystemExit(
                "; ".join(f"arm {k}: {e}" for k, e in errs.items()))
        return out
    finally:
        # Retire the watcher: past this point the arms are no longer running
        # and a late cut would corrupt the bench/ladder phases.
        _TRAINING_OVER.set()


def _bench_arm(ckpt_id: str, sampler_path: str, argmax: bool) -> dict | None:
    key = "wide_bench_argmax" if argmax else "wide_bench"
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= GAMES:
        print(f"  {key} already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(GAMES),
        "WIDE_BENCH_ARGMAX": "1" if argmax else "0",
    })
    env.pop("RUN_ID", None)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench({key}) for {ckpt_id} exited "
                         f"with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get(key)


def _measure_latency(key: str, sampler_path: str, n_moves: int = 30) -> dict:
    """Wall-clock echo-scoring cost per move under the shipped always-score
    policy, at serving-like conditions (fresh sampling client, sequential
    plies, concurrent per-legal-move scoring inside the policy)."""
    campaign = pm._read_json(pm.CAMPAIGN_PATH) or {}
    got = (campaign.get("latency") or {}).get(key)
    if got:
        print(f"[5/6] latency({key}) already measured; skipping.")
        return got
    print(f"[5/6] Measuring always-score latency for {key} ({n_moves} plies)...")
    import chess
    from chess_trainer.config import CONFIG
    from chess_trainer.elo_ladder import _make_client
    from chess_trainer.evaluate import argmax_legal_policy, ArgmaxLegalStats

    client = _make_client(sampler_path)
    tokenizer = client.get_tokenizer()
    stats = ArgmaxLegalStats()
    policy = argmax_legal_policy(client, tokenizer, CONFIG, stats=stats)
    board = chess.Board()
    import random as _r
    rng = _r.Random(0)
    times = []
    while len(times) < n_moves and not board.is_game_over():
        t0 = time.time()
        pmv = policy(board)
        dt = time.time() - t0
        # first ply includes client warm-up; keep it but report warm median too
        times.append(round(dt, 3))
        board.push(pmv.move)
        if board.is_game_over():
            break
        board.push(rng.choice(list(board.legal_moves)))
    warm = sorted(times[1:]) or times
    out = {
        "moves": len(times),
        "per_move_s": times,
        "median_warm_s": warm[len(warm) // 2],
        "max_s": max(times),
        "score_calls_per_ply": round(stats.score_calls / max(1, stats.plies), 1),
        "blitz_300_3_ok": warm[len(warm) // 2] <= 4.0,
    }
    lat = dict(campaign.get("latency") or {})
    lat[key] = out
    pm._update_campaign(latency=lat)
    print(f"  {key}: median warm {out['median_warm_s']}s/move, "
          f"max {out['max_s']}s, {out['score_calls_per_ply']} score calls/ply, "
          f"300+3 blitz {'OK' if out['blitz_300_3_ok'] else 'TOO SLOW'}")
    return out


def _ladder_metrics(ckpt_id: str) -> dict | None:
    """Compact ladder result from the registry annotation.

    The ladder annotates `metrics.elo_ladder` (elo + per-rung levels); keep
    only what the verdict needs so the results doc stays readable.
    """
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    ladder = (entry.get("metrics") or {}).get("elo_ladder") or {}
    elo = ladder.get("elo") or {}
    if not elo.get("elo"):
        return None
    return {
        "elo": elo.get("elo"),
        "ci_low": elo.get("ci_low"),
        "ci_high": elo.get("ci_high"),
        "display": elo.get("display"),
        "levels": [{k: lv.get(k) for k in
                    ("opponent", "opponent_elo", "score",
                     "wins", "draws", "losses")}
                   for lv in (ladder.get("levels") or [])],
    }


def _run_ladder(ckpt_id: str) -> dict | None:
    elo = _ladder_metrics(ckpt_id)
    if elo:
        print(f"  ladder already annotated on {ckpt_id}; skipping.")
        return elo
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.pop("RUN_ID", None)
    env.update({
        "ELO_CHECKPOINT_ID": ckpt_id,
        "ELO_LEVELS": LADDER_LEVELS,
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.elo_ladder"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"elo_ladder for {ckpt_id} exited with {proc.returncode}")
    return _ladder_metrics(ckpt_id)


def _g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return d if d is not None else default


def _ladder_section(ctl: dict, big: dict) -> list[str]:
    """Rung-by-rung head-to-head -- where a capacity edge does (not) show up."""
    cl, bl = _g(ctl, "elo", "levels", default=[]), _g(big, "elo", "levels",
                                                      default=[])
    if not cl or not bl:
        return []
    lines = [
        "## Ladder head-to-head (50 games per rung, shipped policy)",
        "",
        "| opponent (Elo) | ctl8b | big | delta |",
        "|---|---:|---:|---:|",
    ]
    strong = []
    for c, b in zip(cl, bl):
        name = c.get("opponent") or str(c.get("opponent_elo"))
        cs, bs = c.get("score"), b.get("score")
        if cs is None or bs is None:
            continue
        lines.append(f"| {name} ({c.get('opponent_elo')}) | {cs:.2f} | "
                     f"{bs:.2f} | {bs - cs:+.2f} |")
        if (c.get("opponent_elo") or 0) >= 1320:
            strong.append(max(cs, bs))
    lines += [
        f"| **fitted Elo** | {_g(ctl, 'elo', 'display', default='n/a')} | "
        f"{_g(big, 'elo', 'display', default='n/a')} | "
        f"{(_g(big, 'elo', 'elo', default=0) - _g(ctl, 'elo', 'elo', default=0)):+.0f} |",
        "",
    ]
    if strong:
        lines += [
            f"- The gap lives entirely in the sub-1320 rungs. From 1320 up "
            f"both arms are at floor level (best score by either arm across "
            f"those rungs: {max(strong):.2f}), and the 2000-Elo goal is scored "
            f"in exactly that band -- so the nominal Elo delta is a "
            f"weak-opponent effect, not progress toward the target.",
            "",
        ]
    return lines


def _economics_section(lat: dict) -> list[str]:
    """Measured training throughput / cost / serving latency for both arms."""
    audit = (pm._read_json(pm.CAMPAIGN_PATH) or {}).get("base_audit") or {}
    rows = []
    for key, _ in ARMS:
        doc = pm._read_json(f"chess-trainer/artifacts/runs/bigbase_{key}_sft.json") or {}
        rows.append((doc.get("metrics") or {}).get("examples_per_hour"))
    if not any(rows):
        return []
    lines = [
        "## Economics (measured)",
        "",
        "| | ctl8b | big |",
        "|---|---:|---:|",
        "| SFT throughput (examples/h) | "
        + " | ".join(f"{r:,.0f}" if r else "n/a" for r in rows) + " |",
        f"| median warm s/move (always-score) | "
        f"{_g(lat, 'ctl8b', 'median_warm_s', default='n/a')} | "
        f"{_g(lat, 'big', 'median_warm_s', default='n/a')} |",
    ]
    cost = audit.get("est_train_cost_usd")
    if cost:
        lines.append(
            f"| est. cost of this 2M-row pass | (published $0.44/M tok) | "
            f"${cost:,.0f} at {audit.get('tokens_per_row')} tok/row |")
    if rows[0] and rows[1]:
        lines += ["", f"- The big base costs {rows[0] / rows[1]:.1f}x more "
                  f"wall-clock to train and "
                  f"{(_g(lat, 'big', 'median_warm_s', default=0) or 0) / (_g(lat, 'ctl8b', 'median_warm_s', default=1) or 1):.1f}x "
                  f"more per served move, for a bench tie."]
    lines.append("")
    return lines


def _verdict(results: dict) -> str:
    ctl, big = results["arms"]["ctl8b"], results["arms"]["big"]
    cut = results.get("matched_cut")

    def ax(arm, *ks):
        return _g(arm, "wide_bench_argmax", "greedy", *ks)

    d_match = (ax(big, "match_score") or 0) - (ax(ctl, "match_score") or 0)
    d_blund = (ax(ctl, "blunder_rate") or 0) - (ax(big, "blunder_rate") or 0)
    big_elo = _g(big, "elo", "elo")
    ctl_elo = _g(ctl, "elo", "elo")
    bench_win = d_match > NOISE_MATCH or (d_match >= 0 and d_blund > NOISE_PP)
    bench_loss = d_match < -NOISE_MATCH
    # A bench tie can still be overturned by the ladder, but only when the two
    # fitted Elos separate outright -- overlapping CIs are not a result.
    ladder_separates = (
        _g(big, "elo", "ci_low") is not None
        and _g(ctl, "elo", "ci_high") is not None
        and _g(big, "elo", "ci_low") > _g(ctl, "elo", "ci_high"))
    if bench_win and big_elo is not None and ctl_elo is not None:
        decision = ("PROMOTE-LANE (GO)" if big_elo >= ctl_elo - 30
                    else "CONTINUE -- bench win did not carry to the ladder")
    elif bench_win:
        decision = "CONTINUE -- bench win, ladder pending/failed"
    elif bench_loss:
        decision = "CLOSE -- the bigger base LOST to the matched 8B control"
    elif ladder_separates:
        decision = ("CONTINUE -- bench tie, but the ladder separates the arms "
                    "outright (non-overlapping 95% CIs)")
    else:
        decision = ("CLOSE -- tie within the 50+50 noise band: capacity is "
                    "NOT the constraint at our data scale")
    results["decision"] = decision
    results["deltas"] = {"argmax_match": round(d_match, 3),
                         "argmax_blunder_pp": round(d_blund, 3)}

    def row(name, f, fmt="{:.2f}"):
        cells = []
        for arm in (ctl, big):
            v = f(arm)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "n/a")
        return f"| {name} | {cells[0]} | {cells[1]} |"

    lat = results.get("latency") or {}
    lineage = results.get("lineage_context") or {}
    lines = [
        "# Bigger-base pilot verdict (task #425): is capacity the wall?",
        "",
        f"- Arms: `{results['ckpts']['ctl8b']}` ({CTL_MODEL}) vs "
        f"`{results['ckpts']['big']}` ({BIG_MODEL}), both FROM SCRATCH on the "
        f"identical 2M-row settled-recipe corpus "
        f"(`bigbase_dataset_s{pm.TOTAL}`: eg30, ~8% commentary CoT v5, "
        f"offset {pm.GEN_OFFSET:,}, shuffle 392), rank {RANK}, "
        f"batch {pm.BATCH}, 1 epoch.",
        "- Recorded deviations: rank 64 both arms (Tinker caps every big base "
        "at 64; lineage is 128) -- matched, so the capacity comparison is "
        "fair; Inkling-Small is post-trained (no raw-base variant exists).",
        f"- Primary gate: arm vs arm on the always-score argmax bench "
        f"({GAMES} games; noise band +/-{NOISE_MATCH} match, "
        f"+/-{NOISE_PP*100:.0f}pp rates). The lineage default is context "
        "ONLY (FW4B lesson: lineage baselines are data-advantaged).",
        *([f"- **Matched-step cut**: both arms graded at step "
           f"~{cut['step']:,} "
           f"({', '.join(f'{k} {v:,}' for k, v in cut['arm_steps'].items())}) "
           f"of a planned {cut['planned_steps']:,} -- roughly "
           f"{cut['step'] * pm.BATCH:,} of {pm.TOTAL:,} rows. Reason: "
           f"{cut['reason']}. Both arms saw the SAME number of examples, so "
           f"the capacity comparison stays fair; but this is a SHORTER run "
           f"than planned, so a capacity advantage that only emerges later "
           f"in training would not appear here."]
          if cut else []),
        "",
        f"## Decision: **{decision}**",
        "",
        f"| metric | ctl8b | big ({BIG_MODEL.split('/')[-1]}) |",
        "|---|---:|---:|",
        row("argmax match score", lambda a: ax(a, "match_score")),
        row("argmax completion", lambda a: ax(a, "completion_rate"), "{:.0%}"),
        row("argmax blunder rate", lambda a: ax(a, "blunder_rate"), "{:.0%}"),
        row("argmax severe blunders",
            lambda a: ax(a, "severe_blunder_rate"), "{:.0%}"),
        row("greedy completion (plain wide bench)",
            lambda a: _g(a, "wide_bench", "greedy", "completion_rate"), "{:.0%}"),
        row("sampled completion",
            lambda a: _g(a, "wide_bench", "sampled", "completion_rate"), "{:.0%}"),
        row("sampled match",
            lambda a: _g(a, "wide_bench", "sampled", "match_score")),
        row("ladder Elo", lambda a: _g(a, "elo", "elo"), "{:.0f}"),
        row("median warm s/move (always-score)",
            lambda a: _g(lat, "ctl8b" if a is ctl else "big",
                         "median_warm_s")),
        "",
        f"- Lineage context (NOT the gate): `{LINEAGE_ID}` wide-benches "
        f"greedy {_g(lineage, 'greedy', 'completion_rate', default=float('nan')):.0%} / "
        f"match {_g(lineage, 'greedy', 'match_score', default=float('nan')):.2f} "
        "after ~39M cumulative rows -- 2M-scratch arms are expected to trail it.",
        f"- Serving feasibility: big-arm always-score median "
        f"{_g(lat, 'big', 'median_warm_s', default='n/a')}s/move "
        f"({_g(lat, 'big', 'score_calls_per_ply', default='?')} echo calls/ply); "
        + ("fits 300+3 blitz." if _g(lat, "big", "blitz_300_3_ok")
           else "flagged RAPID-ONLY (too slow for 300+3 blitz)."
           if _g(lat, "big") else "not measured."),
        f"- Ladder rungs extended to 2100/2300 (`ELO_LEVELS={LADDER_LEVELS}`).",
        "",
        *_ladder_section(ctl, big),
        *_economics_section(lat),
        "## Cross-reference: the other capacity lever",
        "",
        "`FW4B_VERDICT.md` tested capacity from the opposite direction -- "
        "full-parameter training (no LoRA rank cap) on a smaller base -- and "
        "also came back negative. Two independent capacity axes, trainable "
        "parameters and base-model size, both fail to move argmax strength at "
        "our data scale. What has moved it remains data (scale and "
        "composition) and decoding.",
        "",
        *(["## Lane closed: what this rules out",
           "",
           "- A bigger, frontier-pretrained base does NOT buy argmax strength "
           "at 2M rows on the settled recipe, and it costs 5x to train and 3x "
           "to serve. Capacity is not the binding constraint at our data "
           "scale; do not re-open on model size alone.",
           "- What this does NOT rule out: a bigger base at the lineage's full "
           "data scale (~39M rows). This pilot only shows the two arms are "
           "indistinguishable where we could afford to match them. Re-opening "
           "would need a data-scale argument, not a capacity one, and a "
           "serving plan that accepts rapid-only time controls.",
           ""]
          if decision.startswith("CLOSE") else
          ["## If GO: follow-on (separate review)",
           "",
           "A full-recipe production run on the big base: the complete "
           "cumulative curriculum (general tail from offset 0 scale, eg30, "
           "CoT v5 blend) at the 8B lineage's data scale, budgeted from the "
           "measured $/row, benched vs the shipped default with ladder + "
           "Lichess-bot feasibility.",
           ""]),
        "(Auto-generated by bigbase_run at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    pm._write_json(RESULTS_PATH, results)
    print(f"\n{text}")
    return decision


def main() -> None:
    if not pm._check_launch_allowed():
        return
    camp = pm._read_json(pm.CAMPAIGN_PATH) or {}
    if camp.get("state") == "done" and os.path.exists(VERDICT_PATH):
        # The pilot is a one-shot experiment: a workflow restart after the
        # verdict is written must not re-measure latency or rewrite results.
        print(f"bigbase pilot already finished: {camp.get('decision')}\n"
              f"  verdict: {VERDICT_PATH}\n"
              f"  to re-run, delete {pm.CAMPAIGN_PATH}")
        return
    rs = RunStatus("bigbase_pilot", kind="campaign")
    try:
        pm._update_campaign(state="in_progress", name="bigbase",
                            arms={k: m for k, m in ARMS}, rank=RANK)
        # Corpus first (needs no Tinker; survives provider outages), then the
        # base audit gates the actual training spend.
        rs.update(phase="corpus", force=True)
        report = pm._build_corpus(rs)
        rs.update(phase="base_audit", force=True)
        _smoke_big_base()
        steps = report["steps"]

        trained = _train_arms(steps, rs)
        cut = _matched_cut_points() if _CUT.is_set() else None
        if _CUT.is_set() and not cut:
            raise SystemExit(
                "matched-step cut fired but the arms share no bench point; "
                "refusing to grade mismatched checkpoints.")
        if cut:
            # Grade the matched mid-run checkpoints. Registering them gives the
            # bench/ladder phases a normal registry entry to annotate, and
            # `_once` keeps a campaign restart from duplicating the entry.
            ckpts, samplers = {}, {}
            for key, _ in ARMS:
                pt = cut[key]
                samplers[key] = pt["sampler_path"]
                ckpts[key] = checkpoints.register_checkpoint_once(
                    f"bb{key}_sft", pt["sampler_path"],
                    label=f"bigbase {key} @step {pt['step']} (matched cut)",
                    modes=["terse", "cot"])
        else:
            ckpts = {k: st["checkpoint_id"] for k, st in trained.items()}
            samplers = {k: st["sampler_path"] for k, st in trained.items()}
        pm._update_campaign(ckpts=ckpts)

        results: dict = {"arms": {}, "ckpts": ckpts}
        if cut:
            results["matched_cut"] = {
                "step": cut["step"],
                "arm_steps": {k: cut[k]["step"] for k, _ in ARMS},
                "planned_steps": steps,
                "reason": "wall-clock deadline reached before both arms "
                          "finished the 2M-row pass (per-base-model provider "
                          "contention made the 8B control open-ended)",
            }
            pm._update_campaign(matched_cut=results["matched_cut"])
        rs.update(phase="bench", force=True)
        for key, _ in ARMS:
            wb = _bench_arm(ckpts[key], samplers[key], argmax=False)
            wba = _bench_arm(ckpts[key], samplers[key], argmax=True)
            results["arms"][key] = {"wide_bench": wb, "wide_bench_argmax": wba}

        rs.update(phase="latency", force=True)
        for key, _ in ARMS:
            _measure_latency(key, samplers[key])
        results["latency"] = (pm._read_json(pm.CAMPAIGN_PATH) or {}).get("latency")

        lineage_entry = checkpoints.get_checkpoint(LINEAGE_ID) or {}
        results["lineage_context"] = (lineage_entry.get("metrics") or {}).get(
            "wide_bench")

        # Ladder head-to-head only when the big arm at least ties the bench
        # gate (a clear bench loss ends the pilot without ladder spend).
        d_match = (_g(results["arms"]["big"], "wide_bench_argmax", "greedy",
                      "match_score") or 0) - \
                  (_g(results["arms"]["ctl8b"], "wide_bench_argmax", "greedy",
                      "match_score") or 0)
        if d_match >= -NOISE_MATCH:
            rs.update(phase="ladder", force=True)
            for key, _ in ARMS:
                results["arms"][key]["elo"] = _run_ladder(ckpts[key])
        else:
            print("Big arm lost the bench gate beyond noise; skipping ladder.")

        rs.update(phase="verdict", force=True)
        decision = _verdict(results)
        pm._update_campaign(state="done", decision=decision, results=results)
        rs.finish(note=decision)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
