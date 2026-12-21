"""
river_comm_scale -- pure human-commentary CoT scale curve on a River big base
-----------------------------------------------------------------------------

Task: does *human* grounded CoT data break the ~13k-row decay pattern that
killed every prior pure-CoT scale-up (River 35B grounded-CoT peaked at ~12.8k
rows then decayed; gpt traces never beat terse)?  We now hold 162,687 grounded
human-commentary rows (``commentary_cot_cp15_v5``) -- an order of magnitude
more than any pure-CoT run has used as its primary diet.

Design (one pass == the whole curve)
------------------------------------
Each scale arm is **one epoch over the first N rows of a seeded shuffle** of
v5.  With a fixed order and a single epoch, the training state after
``ceil(N/batch)`` steps of the full-corpus run is *identical* to a separate
run on the N-row slice -- so we train once over all 162,687 rows and snapshot
inference checkpoints at the row boundaries::

    s12k  =  12,273 rows   (the historical A/B slice size; prior decay point)
    s38k  =  38,400 rows
    s100k = 102,400 rows
    s162k = 162,687 rows   (the full corpus)

The shuffled prefix slices are registered + mirrored
(``commentary_cot_cp15_v5_shufsub{N}_seed{S}``) so any snapshot is exactly
reproducible as a standalone run.

Dose-effect guard: training loss never shows collapse, so a greedy-legality
bench (20 positions, custom CoT prompt) runs every ``RCS_BENCH_EVERY`` steps;
two consecutive benches >= ``RCS_STOP_DROP`` below the best stop the run
(prior lesson) -- boundary snapshots already taken still get evaluated.

Evaluation (per snapshot + untrained-base baselines)
----------------------------------------------------
* **Frozen CoT eval** -- ``frozen_eval.evaluate_pack`` on the r1z2 pack
  (greedy legal, format-ok, regret, blunder rate, groundedness), plus a
  native-``<think>``-prompt variant for the untrained base (the task's
  "native thinking vs custom CoT" comparison; prior evidence was
  Qwen3-8B-specific).
* **Game bench** -- 20 greedy + 20 sampled games vs SF skill 0 (completion,
  match score, forfeit ply, blunder rates), same shape as river_base_audit.

Trace format is the custom CoT template for every trained arm (constant
across the curve; the corpus is already in that format).

Run via the arm-file guarded workflow "River Comm Scale"::

    echo all > chess-trainer/artifacts/.arm-river-comm-scale   # or a stage
    # stages: baseline | slices | train | eval | report | all
    # then restart the workflow

Every stage is resumable: finished work is keyed in
``artifacts/river_comm_scale_results.json`` (train also keeps a step-level
resume sidecar; game benches keep per-game caches).

Environment variables
---------------------
RCS_BASE_MODEL     River base (default nvidia/GLM-5.2-NVFP4 -- the audit's
                   economics pick: 75% CoT-legal, ~109 tok/move, 1/9 Kimi cost)
RCS_LR             learning rate (default 2e-4, the recipe standard)
RCS_BENCH_EVERY    steps between in-run legality benches (default 100)
RCS_STOP_DROP      early-stop threshold below best (default 0.15)
RCS_SHUFFLE_SEED   corpus shuffle seed (default 20260731)
RCS_GAMES          games per bench half (default 20)
RCS_MAX_PLIES      ply cap per bench game (default 60)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys

from chess_trainer.config import CONFIG

_ART = CONFIG.data_dir
_ARM_FILE = os.path.join(_ART, ".arm-river-comm-scale")
_RESULTS_FILE = os.path.join(_ART, "river_comm_scale_results.json")
_CORPUS_FILE = os.path.join(_ART, "river_comm_scale_corpus.jsonl")

RUN_ID = "river-comm-scale"
SOURCE_KEY = "commentary_cot_cp15_v5"
SOURCE_ROWS = 162687

SCALES = [
    ("s12k", 12273),
    ("s38k", 38400),
    ("s100k", 102400),
    ("s162k", SOURCE_ROWS),
]

STAGES = ["baseline", "slices", "train", "eval", "report"]


def _env_int(k, d):
    return int(os.environ.get(k, str(d)))


def _env_float(k, d):
    return float(os.environ.get(k, str(d)))


BASE_MODEL_DEFAULT = "nvidia/GLM-5.2-NVFP4"


def _load_results() -> dict:
    if not os.path.exists(_RESULTS_FILE):
        return {}
    with open(_RESULTS_FILE) as f:
        return json.load(f)


def _save_results(data: dict) -> None:
    tmp = _RESULTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=_json_safe)
    os.replace(tmp, _RESULTS_FILE)


def _json_safe(o):
    return str(o)


def _sanitize(x):
    """NaN -> None so the doc + any JS reader never chokes."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize(v) for v in x]
    return x


def _cot_config():
    from dataclasses import replace

    return replace(CONFIG, rl_cot=True, native_thinking=False, dense_cot=False)


# ---------------------------------------------------------------------------
# corpus: pull v5, seeded shuffle, register prefix slices
# ---------------------------------------------------------------------------
def ensure_corpus(rs) -> str:
    """Materialize the seeded-shuffle order of v5 at _CORPUS_FILE."""
    from chess_trainer import dataset_registry

    if os.path.exists(_CORPUS_FILE):
        n = sum(1 for _ in open(_CORPUS_FILE))
        if n == SOURCE_ROWS:
            return _CORPUS_FILE
        print(f"[comm-scale] corpus file has {n} rows (want {SOURCE_ROWS}); rebuilding")
        os.remove(_CORPUS_FILE)

    rs.update(phase="build_corpus", force=True)
    src = os.path.join(_ART, f"{SOURCE_KEY}.jsonl")
    meta = src.replace(".jsonl", ".meta.json")
    if not os.path.exists(src):
        if not dataset_registry.pull(SOURCE_KEY, src, meta):
            raise RuntimeError(f"[comm-scale] cannot pull {SOURCE_KEY} from object storage")
    lines = [l for l in open(src) if l.strip()]
    if len(lines) != SOURCE_ROWS:
        raise RuntimeError(
            f"[comm-scale] {SOURCE_KEY} has {len(lines)} rows, expected {SOURCE_ROWS}"
        )
    import random

    seed = _env_int("RCS_SHUFFLE_SEED", 20260731)
    random.Random(seed).shuffle(lines)
    tmp = _CORPUS_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(lines)
    os.replace(tmp, _CORPUS_FILE)
    print(f"[comm-scale] corpus ready: {len(lines)} rows, shuffle seed {seed}")
    return _CORPUS_FILE


def stage_slices(rs, results: dict) -> None:
    """Register + mirror the shuffled prefix slices (reproducibility contract)."""
    from chess_trainer import dataset_registry

    ensure_corpus(rs)
    seed = _env_int("RCS_SHUFFLE_SEED", 20260731)
    done = results.setdefault("slices", {})
    lines = [l for l in open(_CORPUS_FILE) if l.strip()]
    for name, rows in SCALES:
        if rows == SOURCE_ROWS:
            continue  # the full corpus is already registered as v5
        key = f"{SOURCE_KEY}_shufsub{rows}_seed{seed}"
        if done.get(name) == key:
            continue
        path = os.path.join(_ART, f"{key}.jsonl")
        meta = path.replace(".jsonl", ".meta.json")
        with open(path + ".tmp", "w") as f:
            f.writelines(lines[:rows])
        os.replace(path + ".tmp", path)
        dataset_registry.push(
            key, path, meta, rows=rows, exhausted=True,
            params={"source_key": SOURCE_KEY, "shuffle_seed": seed,
                    "order": f"first {rows} rows of the seeded shuffle",
                    "campaign": RUN_ID},
        )
        done[name] = key
        _save_results(results)
        print(f"[comm-scale] registered slice {key}")


# ---------------------------------------------------------------------------
# frozen pack eval (custom CoT + native-thinking variants)
# ---------------------------------------------------------------------------
def _ensure_pack():
    from chess_trainer import frozen_eval

    path = frozen_eval.build_pack()
    return frozen_eval.load_pack(path)


def _batch_sample_fn(checkpoint: str | None, cfg, *, native: bool = False):
    from chess_trainer import river_io

    sc = river_io.RiverSamplingClient(checkpoint=checkpoint)
    tokenizer = sc.get_tokenizer()

    def sample_fn(prompts, n, temperature):
        params = river_io.make_sampling_params(
            cfg, temperature=temperature, cot=not native, native=native
        )
        groups = river_io.batch_sample_moves(sc, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    return sample_fn, tokenizer


def eval_pack_cot(checkpoint: str | None) -> dict:
    from chess_trainer import frozen_eval

    os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")
    cfg = _cot_config()
    pack = _ensure_pack()
    sample_fn, _ = _batch_sample_fn(checkpoint, cfg)
    return _sanitize(frozen_eval.evaluate_pack(sample_fn, pack, cfg))


def eval_pack_native(checkpoint: str | None) -> dict:
    """frozen_eval.evaluate_pack's metrics under the base's *native* ``<think>``
    prompt (chat template) -- same cached labels, native prompt + parser."""
    import chess

    from chess_trainer import chess_core, frozen_eval

    cfg = _cot_config()
    pack = _ensure_pack()
    sample_fn, tokenizer = _batch_sample_fn(checkpoint, cfg, native=True)

    def render(board):
        try:
            return chess_core.render_native_prompt(board, tokenizer)
        except TypeError:
            # Some chat templates (non-Qwen bases) reject enable_thinking.
            return tokenizer.apply_chat_template(
                [{"role": "user",
                  "content": chess_core.render_native_user_content(board)}],
                tokenize=False, add_generation_prompt=True,
            )

    prompts = [render(chess.Board(r["fen"])) for r in pack]
    greedy_texts = [g[0] for g in sample_fn(prompts, 1, 0.0)]
    sampled_groups = sample_fn(prompts, 4, cfg.rl_temperature)

    regrets: list[int] = []
    greedy_legal = format_ok = blunders = severe = 0
    reason_chars: list[int] = []
    g_ok = g_total = 0
    for row, text in zip(pack, greedy_texts):
        board = chess.Board(row["fen"])
        moves = row["moves"]
        best_cp = max(moves.values())
        parsed = chess_core.parse_native_move(text, board)
        format_ok += bool(parsed.format_ok)
        trace = text.split("</think>")[0]
        reason_chars.append(len(trace.strip()))
        ok, tot = frozen_eval.groundedness(trace, board)
        g_ok += ok
        g_total += tot
        if parsed.legal and parsed.move is not None:
            greedy_legal += 1
            regret = best_cp - moves[parsed.move.uci()]
            regrets.append(regret)
            blunders += regret >= frozen_eval.BLUNDER_CP
            severe += regret >= frozen_eval.SEVERE_BLUNDER_CP

    sampled_legal = sampled_total = 0
    for row, texts in zip(pack, sampled_groups):
        board = chess.Board(row["fen"])
        for t in texts:
            sampled_total += 1
            p = chess_core.parse_native_move(t, board)
            sampled_legal += bool(p.legal and p.move is not None)

    n = len(pack)
    nl = max(1, greedy_legal)
    return _sanitize({
        "positions": n,
        "greedy_legal_rate": greedy_legal / n,
        "greedy_format_ok_rate": format_ok / n,
        "sampled_legal_rate": sampled_legal / max(1, sampled_total),
        "mean_regret_cp": statistics.fmean(regrets) if regrets else None,
        "median_regret_cp": statistics.median(regrets) if regrets else None,
        "blunder_rate": blunders / nl,
        "severe_blunder_rate": severe / nl,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "grounded_claim_rate": g_ok / g_total if g_total else None,
        "grounded_claims": g_total,
        "prompt_style": "native chat-template <think> prompt",
    })


def stage_baseline(rs, results: dict) -> None:
    """Zero-training reference: the untrained base on the frozen pack, under
    both the custom CoT prompt and its native thinking mode."""
    base = os.environ["RIVER_BASE_MODEL"]
    for key, fn in (("baseline_cot", eval_pack_cot), ("baseline_native", eval_pack_native)):
        if results.get(key, {}).get("base_model") == base:
            continue
        rs.update(phase=key, force=True)
        print(f"[comm-scale] {key}: untrained {base} on the frozen pack ...")
        ev = fn(None)
        ev["base_model"] = base
        results[key] = ev
        _save_results(results)
        print(f"[comm-scale] {key}: greedy legal {ev['greedy_legal_rate']:.0%}, "
              f"format-ok {ev['greedy_format_ok_rate']:.0%}, "
              f"regret {ev.get('mean_regret_cp')}, "
              f"grounded {ev.get('grounded_claim_rate')}")


# ---------------------------------------------------------------------------
# in-run legality bench (dose-effect guard)
# ---------------------------------------------------------------------------
def _legality_bench(checkpoint: str) -> float:
    from chess_trainer.experiments.river_sft_ablation import _eval_checkpoint

    ckpt = checkpoint if checkpoint.startswith("river://") else f"river://{checkpoint}"
    return _eval_checkpoint(ckpt, cot=True, n_positions=20)["greedy_legal_rate"]


# ---------------------------------------------------------------------------
# training: one pass, snapshots at the scale boundaries
# ---------------------------------------------------------------------------
def stage_train(rs, results: dict) -> None:
    from chess_trainer import checkpoints
    from chess_trainer.river_io import (
        _get_api_key,
        build_sft_datum_from_ids,
        encode,
        forward_backward,
        get_tokenizer,
        make_training_client,
        make_training_client_from_checkpoint,
        optim_step,
        save_inference_checkpoint,
        save_training_checkpoint,
    )

    if results.get("train", {}).get("finished"):
        return
    _get_api_key()
    dataset_path = ensure_corpus(rs)
    lr = _env_float("RCS_LR", 2e-4)
    bench_every = _env_int("RCS_BENCH_EVERY", 100)
    stop_drop = _env_float("RCS_STOP_DROP", 0.15)
    batch_size = CONFIG.sft_batch_size
    base = os.environ["RIVER_BASE_MODEL"]

    boundary_steps = {name: (rows + batch_size - 1) // batch_size
                      for name, rows in SCALES}
    print(f"[comm-scale] base={base} lr={lr:g} batch={batch_size} "
          f"snapshots at steps {boundary_steps}")

    rs.update(phase="tokenize", force=True)
    rows = [json.loads(l) for l in open(dataset_path) if l.strip()]
    tokenizer = get_tokenizer(base)
    encoded = [(encode(tokenizer, r["prompt"]), encode(tokenizer, r["completion"]))
               for r in rows]
    total_steps = (len(encoded) + batch_size - 1) // batch_size
    rs._total_steps = total_steps

    resume_path = os.path.join(_ART, "runs", f"{RUN_ID}.resume.json")
    resume = None
    if os.environ.get("RUN_RESUME", "1") != "0" and os.path.exists(resume_path):
        with open(resume_path) as f:
            resume = json.load(f)
        print(f"[comm-scale] resuming from step {resume['step']} ({resume['checkpoint']})")

    rs.update(phase="create_session", force=True)
    session = (make_training_client_from_checkpoint(resume["checkpoint"])
               if resume else make_training_client(CONFIG))

    step = resume["step"] if resume else 0
    best = dict(resume.get("best", {})) if resume else {}
    bench_history = list(resume.get("bench_history", [])) if resume else []
    snapshots = dict(resume.get("snapshots", {})) if resume else {}
    consecutive_bad = int(resume.get("consecutive_bad", 0)) if resume else 0
    stopped_early = False

    def _sidecar(train_path: str) -> None:
        os.makedirs(os.path.dirname(resume_path), exist_ok=True)
        tmp = resume_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"step": step, "checkpoint": train_path, "best": best,
                       "bench_history": bench_history, "snapshots": snapshots,
                       "consecutive_bad": consecutive_bad}, f)
        os.replace(tmp, resume_path)

    def _bench(tag: str) -> None:
        nonlocal best, consecutive_bad, stopped_early
        rs.update(phase="bench", force=True)
        train_path = save_training_checkpoint(session, f"rcs_{tag}")
        infer_path = save_inference_checkpoint(session, f"rcs_{tag}_infer")
        rate = _legality_bench(infer_path)
        row = {"step": step, "rows": min(step * batch_size, len(encoded)),
               "tag": tag, "greedy_legal_rate": rate, "infer_path": infer_path}
        bench_history.append(row)
        rs.record_bench(
            step, greedy={"legal_rate": rate}, suspect=False,
            suspect_note="in-run dose-effect bench; low legality is the stop "
                         "signal, not a harness fault",
        )
        print(f"[comm-scale] bench @{step} ({row['rows']} rows): greedy legal "
              f"{rate:.0%} (best {best.get('greedy_legal_rate', 0):.0%})")
        if not best or rate > best["greedy_legal_rate"]:
            best = row
            consecutive_bad = 0
        elif rate <= best["greedy_legal_rate"] - stop_drop:
            consecutive_bad += 1
            if consecutive_bad >= 2:
                stopped_early = True
        else:
            consecutive_bad = 0
        _sidecar(train_path)
        rs.update(phase="train", force=True)

    def _snapshot(name: str) -> None:
        rs.update(phase=f"snapshot:{name}", force=True)
        train_path = save_training_checkpoint(session, f"rcs_{name}")
        infer_path = save_inference_checkpoint(session, f"rcs_{name}_infer")
        rows_seen = min(step * batch_size, len(encoded))
        ckpt_id = checkpoints.register_checkpoint(
            checkpoints.SFT, infer_path,
            label=f"River comm-scale {name} ({rows_seen} commentary-CoT rows, "
                  f"step {step}, base {base})",
            # Pure-CoT lane: trained only on commentary-CoT rows, so it speaks
            # the reasoning prompt but not the terse play format.
            modes=["cot"],
        )
        snapshots[name] = {"step": step, "rows": rows_seen,
                           "infer_path": infer_path, "registry_id": ckpt_id}
        _sidecar(train_path)
        print(f"[comm-scale] snapshot {name} @step {step}: {infer_path}")

    rs.update(phase="train", force=True)
    step_to_snapshot = {v: k for k, v in boundary_steps.items()}
    for batch_start in range(step * batch_size, len(encoded), batch_size):
        batch = encoded[batch_start: batch_start + batch_size]
        data = [build_sft_datum_from_ids(p, c) for p, c in batch]
        # Guarded wrappers: wall clock + resolve-or-assert, so a dead channel
        # or failed server-side op stops the run instead of advancing status.
        fb = forward_backward(session, data, loss_fn="cross_entropy")
        optim_step(session, lr)
        step += 1
        metrics = fb.metrics
        loss = metrics.get("loss")
        n_tok = metrics.get("tokens")
        sm = {}
        if loss is not None:
            sm["loss"] = float(loss)
            if n_tok:
                sm["loss_per_token"] = float(loss) / float(n_tok)
        rs.update(step=step, phase="train", metrics=sm or None)
        if loss is not None and step % 25 == 0:
            print(f"[comm-scale] step {step}/{total_steps} loss={float(loss):.2f}")
        if step in step_to_snapshot and step_to_snapshot[step] not in snapshots:
            _snapshot(step_to_snapshot[step])
        if step % bench_every == 0:
            _bench(f"step{step}")
            if stopped_early:
                print(f"[comm-scale] STOP RULE HIT @step {step}: two consecutive "
                      f"benches >= {stop_drop:g} below best -- ending the pass; "
                      f"snapshots taken so far still get evaluated")
                break

    if not stopped_early and "s162k" not in snapshots:
        _snapshot("s162k")

    results["train"] = {
        "finished": True,
        "base_model": base,
        "lr": lr,
        "batch_size": batch_size,
        "shuffle_seed": _env_int("RCS_SHUFFLE_SEED", 20260731),
        "steps_trained": step,
        "total_steps_planned": total_steps,
        "stopped_early": stopped_early,
        "bench_history": bench_history,
        "best": best,
        "snapshots": snapshots,
    }
    _save_results(results)
    if os.path.exists(resume_path):
        os.remove(resume_path)


# ---------------------------------------------------------------------------
# evaluation: frozen pack + 20+20 game bench per snapshot
# ---------------------------------------------------------------------------
def _game_bench(checkpoint: str | None, label: str) -> dict:
    from chess_trainer import completion_benchmark as cb
    from chess_trainer import stockfish_engine as sf
    from chess_trainer.evaluate import sampled_batch_policy
    from chess_trainer.river_io import RiverSamplingClient

    os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")
    cfg = _cot_config()
    games = _env_int("RCS_GAMES", 20)
    max_plies = _env_int("RCS_MAX_PLIES", 60)
    sc = RiverSamplingClient(checkpoint=checkpoint)
    tokenizer = sc.get_tokenizer()
    cache_dir = os.path.join(_ART, "runs")
    os.makedirs(cache_dir, exist_ok=True)

    def _half(name: str, batch_policy=None):
        return cb.run_completion_benchmark(
            sc, tokenizer, engine, cfg, games, skill_level=0,
            max_plies=max_plies, batch_policy=batch_policy,
            game_cache=os.path.join(cache_dir, f"rcs_bench_{label}.{name}.jsonl"),
            ckpt=checkpoint or "BASE",
            owner_run=RUN_ID,
        )

    def _report(r) -> dict:
        return _sanitize({
            "completion_rate": r.completion_rate,
            "match_score": r.score,
            "avg_game_plies": r.avg_game_plies,
            "median_forfeit_ply": (statistics.median(r.forfeit_plies)
                                   if r.forfeit_plies else None),
            "blunder_rate": r.blunder_rate if r.scored_moves else None,
            "severe_blunder_rate": r.severe_blunder_rate if r.scored_moves else None,
            "scored_moves": r.scored_moves,
            "games": r.games,
        })

    with sf.open_engine() as engine:
        greedy = _half("greedy")
        sampled = _half("sampled", sampled_batch_policy(sc, tokenizer, cfg))
    return {"greedy": _report(greedy), "sampled": _report(sampled)}


def stage_eval(rs, results: dict) -> None:
    train = results.get("train")
    if not train:
        raise RuntimeError("[comm-scale] eval stage needs a finished train stage")
    arms = results.setdefault("arms", {})
    todo = dict(train["snapshots"])
    # Also evaluate the best in-run checkpoint if it isn't a boundary snapshot.
    best = train.get("best") or {}
    if best and best.get("infer_path") and \
            best["infer_path"] not in {s["infer_path"] for s in todo.values()}:
        todo["best"] = {"step": best["step"], "rows": best.get("rows"),
                        "infer_path": best["infer_path"]}
    for name, snap in sorted(todo.items(), key=lambda kv: kv[1]["step"]):
        arm = arms.setdefault(name, {"step": snap["step"], "rows": snap.get("rows"),
                                     "infer_path": snap["infer_path"]})
        if "pack" not in arm:
            rs.update(phase=f"eval:{name}:pack", force=True)
            print(f"[comm-scale] frozen pack eval: {name} ({snap['infer_path']})")
            arm["pack"] = eval_pack_cot(snap["infer_path"])
            _save_results(results)
        if "bench" not in arm:
            rs.update(phase=f"eval:{name}:games", force=True)
            print(f"[comm-scale] game bench: {name}")
            arm["bench"] = _game_bench(snap["infer_path"], name)
            _save_results(results)
        p, b = arm["pack"], arm["bench"]
        rs.record_bench(
            snap["step"], arm=name,
            greedy={"completion_rate": b["greedy"]["completion_rate"],
                    "match_score": b["greedy"]["match_score"],
                    "legal_rate": p["greedy_legal_rate"]},
            sampled={"completion_rate": b["sampled"]["completion_rate"],
                     "match_score": b["sampled"]["match_score"]},
            suspect=False,
            suspect_note="scale-curve arm; a low point IS the result",
        )
    # Base game bench under the custom CoT prompt, for the doc's zero row.
    if "base" not in arms:
        rs.update(phase="eval:base:games", force=True)
        arms["base"] = {"step": 0, "rows": 0, "infer_path": None,
                        "bench": _game_bench(None, "base")}
        _save_results(results)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
_DOC = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research", "RIVER_COMM_SCALE.md"))


def _fmt(v, spec=".0%"):
    if v is None:
        return "--"
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def stage_report(rs, results: dict) -> None:
    train = results.get("train", {})
    arms = results.get("arms", {})
    base_cot = results.get("baseline_cot", {})
    base_native = results.get("baseline_native", {})
    order = [n for n, _ in SCALES if n in arms]
    if "best" in arms:
        order.append("best")

    def pack_of(name):
        return arms.get(name, {}).get("pack", {})

    def bench_of(name):
        return arms.get(name, {}).get("bench", {})

    # Peak of the curve by greedy pack legality, tiebreak lower regret.
    curve = train.get("bench_history", [])
    peak = max(curve, key=lambda r: r["greedy_legal_rate"], default=None)

    lines = [
        "# River pure human-commentary CoT scale curve",
        "",
        f"- Base: `{train.get('base_model')}` (untrained; audit pick per "
        "river-base-audit economics), LoRA rank 32 (River cap), "
        f"LR {train.get('lr')}, batch {train.get('batch_size')}, one epoch, "
        f"shuffle seed {train.get('shuffle_seed')}.",
        f"- Corpus: `{SOURCE_KEY}` ({SOURCE_ROWS} grounded human-commentary CoT "
        "rows, cp<=15 gate). One training pass; scale arms are inference "
        "snapshots at row boundaries of the fixed shuffled order (identical "
        "to standalone one-epoch runs on the registered "
        f"`{SOURCE_KEY}_shufsub*` slices).",
        "- Trace format: custom CoT template (constant across the curve). "
        "The native-`<think>` arm is prompt-only on the untrained base -- see "
        "the comparison and rationale below.",
        f"- Question: does human grounded data keep improving the CoT "
        "interface past the ~13k-row peak-then-decay every prior pure-CoT "
        "scale-up hit?",
        "",
        "## Frozen CoT eval (r1z2 pack, 200 positions)",
        "",
        "| metric | base CoT | base native | " + " | ".join(order) + " |",
        "|---|" + "---:|" * (2 + len(order)),
    ]

    def pack_row(label, key, spec=".0%"):
        cells = [_fmt(base_cot.get(key), spec), _fmt(base_native.get(key), spec)]
        cells += [_fmt(pack_of(n).get(key), spec) for n in order]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    pack_row("greedy legal", "greedy_legal_rate")
    pack_row("format ok", "greedy_format_ok_rate")
    pack_row("sampled legal (n=4)", "sampled_legal_rate")
    pack_row("mean regret cp", "mean_regret_cp", ".0f")
    pack_row("blunder rate", "blunder_rate")
    pack_row("groundedness", "grounded_claim_rate")
    pack_row("avg reason chars", "avg_reason_chars", ".0f")

    lines += [
        "",
        "## Game bench (20+20 vs SF skill 0, CoT prompt)",
        "",
        "| metric | base | " + " | ".join(order) + " |",
        "|---|" + "---:|" * (1 + len(order)),
    ]

    def bench_row(label, half, key, spec=".0%"):
        cells = [_fmt(bench_of("base").get(half, {}).get(key), spec)]
        cells += [_fmt(bench_of(n).get(half, {}).get(key), spec) for n in order]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    bench_row("greedy completion", "greedy", "completion_rate")
    bench_row("greedy match", "greedy", "match_score", ".2f")
    bench_row("greedy blunder rate", "greedy", "blunder_rate")
    bench_row("sampled completion", "sampled", "completion_rate")
    bench_row("sampled match", "sampled", "match_score", ".2f")
    bench_row("sampled blunder rate", "sampled", "blunder_rate")
    bench_row("median forfeit ply (greedy)", "greedy", "median_forfeit_ply", ".0f")

    lines += ["", "## In-run legality curve (dose-effect bench, 20 positions)", ""]
    for r in curve:
        lines.append(f"- step {r['step']} (~{r['rows']} rows): "
                     f"{r['greedy_legal_rate']:.0%}")
    if train.get("stopped_early"):
        lines.append("- **early stop fired** (two consecutive benches >= "
                     f"{_env_float('RCS_STOP_DROP', 0.15):g} below best)")
    if peak:
        lines.append(f"- curve peak: step {peak['step']} (~{peak['rows']} rows) "
                     f"at {peak['greedy_legal_rate']:.0%}")

    lines += ["", "## Verdict", "", "(filled in by the analysis pass)", ""]
    os.makedirs(os.path.dirname(_DOC), exist_ok=True)
    with open(_DOC, "w") as f:
        f.write("\n".join(lines))
    print(f"[comm-scale] report written -> {_DOC}")


# ---------------------------------------------------------------------------
# launcher
# ---------------------------------------------------------------------------
def main() -> None:
    if not os.path.exists(_ARM_FILE):
        print("Disarmed launcher: refusing to start.\n"
              f"To launch:  echo '<stage-or-all>' > {_ARM_FILE}  then restart "
              f"this workflow. Stages: {STAGES} or 'all'.")
        sys.exit(0)
    stage = open(_ARM_FILE).read().strip() or "all"
    os.remove(_ARM_FILE)

    if os.environ.get("CHESS_PROVIDER", "").lower() != "river":
        print("ERROR: CHESS_PROVIDER must be 'river'.")
        sys.exit(1)
    os.environ["RIVER_BASE_MODEL"] = os.environ.get(
        "RCS_BASE_MODEL", BASE_MODEL_DEFAULT)
    os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")

    from chess_trainer.run_status import RunStatus

    todo = STAGES if stage == "all" else [stage]
    if not set(todo) <= set(STAGES):
        print(f"ERROR: unknown stage {stage!r}; choose from {STAGES} or 'all'.")
        sys.exit(1)

    results = _load_results()
    rs = RunStatus(
        run=RUN_ID, kind="sft", phase="init",
        note=f"Pure human-commentary CoT scale curve on "
             f"{os.environ['RIVER_BASE_MODEL']} (stages: {','.join(todo)})",
    )
    try:
        for s in todo:
            {"baseline": stage_baseline, "slices": stage_slices,
             "train": stage_train, "eval": stage_eval,
             "report": stage_report}[s](rs, results)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise
    rs.finish(note=f"stages complete: {','.join(todo)}")
    print("[comm-scale] done")


if __name__ == "__main__":
    main()
