"""
river_cot_scale -- scale grounded-CoT SFT on the River 35B base.
================================================================

The ablation (``river_sft_ablation.py``) established two facts that shape
this campaign:

1. **Grounded-CoT SFT is safe at the right dose** -- 106 steps @ 2e-4 held
   greedy legality at 75% (base: 70%).
2. **Overtraining is the killer** -- the speed100k run (1563 steps @ 2e-4)
   collapsed legality to 5%, and *training loss never showed it*.

So this scale-up trains on a much larger grounded-CoT dataset (default 50k
rows) but treats the in-run legality bench as the primary signal:

* every ``COT_SCALE_BENCH_EVERY`` steps (default 100) we save an inference
  checkpoint and measure greedy legality on the standard 20-position set
  with the CoT prompt;
* the **best-benching checkpoint wins**, not the final one;
* stop rule: if legality drops >= ``COT_SCALE_STOP_DROP`` points (default
  0.15) below the best for two consecutive benches, training stops early
  and the best checkpoint is kept (dose-effect guard).

Only the winning checkpoint is registered in the checkpoint registry
(label "River CoT scale"); ``default`` is never touched.

Resumable at two levels: dataset generation appends+dedupes chunks, and
the training loop keeps a resume sidecar per bench checkpoint, so a
workflow reboot mid-campaign loses at most one bench interval.

Run via the arm-file-guarded workflow "River CoT Scale":

    touch chess-trainer/artifacts/.arm-river-cot-scale
    # then restart the workflow

Environment variables
---------------------
COT_SCALE_ROWS         target grounded-CoT rows (default 50000)
COT_SCALE_LR           learning rate (default 2e-4)
COT_SCALE_BENCH_EVERY  steps between legality benches (default 100)
COT_SCALE_STOP_DROP    stop when bench falls this far below best twice (0.15)
COT_SCALE_POSITIONS    eval positions per bench (default 20)
COT_SFT_GAMES etc.     forwarded to cot_data_pipeline chunk generation
"""

from __future__ import annotations

import json
import os
import sys

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts"))
_ARM_FILE = os.path.join(_ART, ".arm-river-cot-scale")
_RESULTS_FILE = os.path.join(_ART, "river_cot_scale.json")
_DATASET = os.path.join(_ART, "river_cot_scale_dataset.jsonl")

RUN_ID = "river-cot-scale"
TRAIN_RUN_ID = "river_cot_scale"
BASE_GREEDY_REFERENCE = 0.70  # untrained base, same 20 positions, CoT-terse ref


def _env_int(k, d):
    return int(os.environ.get(k, str(d)))


def _env_float(k, d):
    return float(os.environ.get(k, str(d)))


# ---------------------------------------------------------------------------
# dataset (chunked, append+dedupe, resumable)
# ---------------------------------------------------------------------------
def ensure_dataset(rs) -> str:
    target = _env_int("COT_SCALE_ROWS", 50000)
    from chess_trainer import cot_data_pipeline
    from chess_trainer.config import CONFIG

    have = sum(1 for _ in open(_DATASET)) if os.path.exists(_DATASET) else 0
    seed = _env_int("COT_SCALE_SEED0", 1000)
    stalls = 0
    while have < target:
        rs.update(phase="build_dataset", force=True,
                  metrics={"dataset_rows": have, "dataset_target": target})
        print(f"[cot-scale] dataset {have}/{target} rows; chunk seed={seed} ...")
        added = cot_data_pipeline.build_cot_dataset(
            CONFIG, out_path=_DATASET, seed=seed, append=True
        )
        have += added
        seed += 1
        stalls = stalls + 1 if added == 0 else 0
        if stalls >= 5:
            raise RuntimeError("[cot-scale] CoT generation stalled (5 empty chunks)")
    print(f"[cot-scale] dataset ready: {have} rows")
    return _DATASET


# ---------------------------------------------------------------------------
# legality bench (greedy, CoT prompt, standard positions)
# ---------------------------------------------------------------------------
def bench_checkpoint(checkpoint: str) -> dict:
    from chess_trainer.experiments.river_sft_ablation import _eval_checkpoint

    n = _env_int("COT_SCALE_POSITIONS", 20)
    ckpt = checkpoint if checkpoint.startswith("river://") else f"river://{checkpoint}"
    return _eval_checkpoint(ckpt, cot=True, n_positions=n)


# ---------------------------------------------------------------------------
# training loop with in-run benching + best-checkpoint selection
# ---------------------------------------------------------------------------
def train(rs, dataset_path: str) -> dict:
    import random

    from chess_trainer.config import CONFIG
    from chess_trainer import checkpoints
    from chess_trainer.river_io import (
        _get_api_key,
        build_sft_datum_from_ids,
        encode,
        forward_backward,
        get_base_model,
        get_tokenizer,
        make_training_client,
        make_training_client_from_checkpoint,
        optim_step,
        save_inference_checkpoint,
        save_training_checkpoint,
    )

    _get_api_key()
    lr = _env_float("COT_SCALE_LR", 2e-4)
    bench_every = _env_int("COT_SCALE_BENCH_EVERY", 100)
    stop_drop = _env_float("COT_SCALE_STOP_DROP", 0.15)
    batch_size = CONFIG.sft_batch_size

    base_model = get_base_model()
    print(f"[cot-scale] base={base_model} lr={lr:g} batch={batch_size} "
          f"bench_every={bench_every} stop_drop={stop_drop:g}")

    rs.update(phase="load_dataset", force=True)
    rows = [json.loads(l) for l in open(dataset_path) if l.strip()]
    tokenizer = get_tokenizer(base_model)
    rs.update(phase="tokenize", force=True)
    encoded = [(encode(tokenizer, r["prompt"]), encode(tokenizer, r["completion"]))
               for r in rows]
    print(f"[cot-scale] tokenized {len(encoded)} rows")

    total_steps = (len(encoded) + batch_size - 1) // batch_size
    rs._total_steps = total_steps

    # Resume sidecar (bench-interval granularity)
    resume_path = os.path.join(_ART, "runs", f"{TRAIN_RUN_ID}.resume.json")
    resume = None
    if os.environ.get("RUN_RESUME", "1") != "0" and os.path.exists(resume_path):
        with open(resume_path) as f:
            resume = json.load(f)
        print(f"[cot-scale] resuming from step {resume['step']} ({resume['checkpoint']})")

    rs.update(phase="create_session", force=True)
    session = (make_training_client_from_checkpoint(resume["checkpoint"])
               if resume else make_training_client(CONFIG))

    shuffle_seed = _env_int("SFT_SHUFFLE_SEED", 20260718)
    random.Random(shuffle_seed).shuffle(encoded)

    step = resume["step"] if resume else 0
    best = dict(resume.get("best", {})) if resume else {}
    bench_history = list(resume.get("bench_history", [])) if resume else []
    consecutive_bad = int(resume.get("consecutive_bad", 0)) if resume else 0
    stopped_early = False

    rs.update(phase="train", force=True)

    def _bench_and_track(tag: str) -> None:
        nonlocal best, consecutive_bad, stopped_early
        rs.update(phase="bench", force=True)
        name = f"{TRAIN_RUN_ID}_{tag}"
        train_path = save_training_checkpoint(session, name)
        infer_path = save_inference_checkpoint(session, name + "_infer")
        ev = bench_checkpoint(infer_path)
        rate = ev["greedy_legal_rate"]
        row = {"step": step, "tag": tag, "greedy_legal_rate": rate,
               "infer_path": infer_path, "train_path": train_path}
        bench_history.append(row)
        rs.record_bench(
            step,
            greedy={"legal_rate": rate},
            suspect=False,
            suspect_note="in-run dose-effect bench; low legality is the stop signal, not a harness fault",
        )
        print(f"[cot-scale] bench @{step}: greedy legal {rate:.0%} "
              f"(best {best.get('greedy_legal_rate', 0):.0%}, base {BASE_GREEDY_REFERENCE:.0%})")
        if not best or rate > best["greedy_legal_rate"]:
            best = row
            consecutive_bad = 0
        elif best and rate <= best["greedy_legal_rate"] - stop_drop:
            consecutive_bad += 1
            print(f"[cot-scale] bench {consecutive_bad} consecutive drop(s) "
                  f">= {stop_drop:g} below best")
            if consecutive_bad >= 2:
                stopped_early = True
        else:
            consecutive_bad = 0
        # sidecar
        os.makedirs(os.path.dirname(resume_path), exist_ok=True)
        tmp = resume_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"step": step, "checkpoint": train_path, "best": best,
                       "bench_history": bench_history,
                       "consecutive_bad": consecutive_bad,
                       "shuffle_seed": shuffle_seed}, f)
        os.replace(tmp, resume_path)
        rs.update(phase="train", force=True)

    start_batch = step * batch_size
    for batch_start in range(start_batch, len(encoded), batch_size):
        batch = encoded[batch_start: batch_start + batch_size]
        data = [build_sft_datum_from_ids(p, c) for p, c in batch]
        # Guarded wrappers: wall clock + resolve-or-assert, so a dead channel
        # or failed server-side op stops the run instead of advancing status.
        fb = forward_backward(session, data, loss_fn="cross_entropy")
        optim_step(session, lr)
        step += 1
        metrics = fb.metrics
        loss = metrics.get("loss")
        sm = {"loss": float(loss)} if loss is not None else None
        rs.update(step=step, phase="train", metrics=sm)
        if loss is not None and step % 25 == 0:
            print(f"[cot-scale] step {step}/{total_steps} loss={float(loss):.2f}")
        if step % bench_every == 0:
            _bench_and_track(f"step{step}")
            if stopped_early:
                print("[cot-scale] STOP RULE HIT: two consecutive benches "
                      f">= {stop_drop:g} below best -- keeping best checkpoint")
                break

    if not stopped_early and (step % bench_every != 0 or not bench_history):
        _bench_and_track("final")

    # Register ONLY the winning checkpoint
    winner = best
    river_path = winner["infer_path"]
    if not river_path.startswith("river://"):
        river_path = f"river://{river_path}"
    ckpt_id = checkpoints.register_checkpoint(
        checkpoints.SFT,
        river_path,
        label=f"River CoT scale (best @step {winner['step']}, "
              f"{winner['greedy_legal_rate']:.0%} legal)",
        modes=["cot"],  # pure grounded-CoT SFT corpus
    )
    result = {
        "dataset_rows": len(rows),
        "lr": lr,
        "batch_size": batch_size,
        "bench_every": bench_every,
        "stop_drop": stop_drop,
        "steps_trained": step,
        "total_steps_planned": total_steps,
        "stopped_early": stopped_early,
        "bench_history": bench_history,
        "best": winner,
        "registry_id": ckpt_id,
        "base_reference": BASE_GREEDY_REFERENCE,
    }
    tmp = _RESULTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, _RESULTS_FILE)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    rs.finish(
        sampler_path=river_path,
        checkpoint_id=ckpt_id,
        note=f"best @step {winner['step']}: {winner['greedy_legal_rate']:.0%} legal"
             + (" (early stop)" if stopped_early else ""),
    )
    return result


def main() -> None:
    if not os.path.exists(_ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            f"To launch intentionally:\n  touch {_ARM_FILE}\n  restart this workflow."
        )
        sys.exit(0)
    os.remove(_ARM_FILE)

    if os.environ.get("CHESS_PROVIDER", "").lower() != "river":
        print("ERROR: CHESS_PROVIDER must be 'river'.")
        sys.exit(1)

    from chess_trainer.run_status import RunStatus

    rs = RunStatus(
        run=RUN_ID, kind="sft", phase="init",
        note="Grounded-CoT SFT scale-up on River 35B (bench-select vs dose effect)",
    )
    try:
        dataset = ensure_dataset(rs)
        result = train(rs, dataset)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise
    print(f"\n== River CoT scale complete ==")
    print(f"best checkpoint: step {result['best']['step']} "
          f"({result['best']['greedy_legal_rate']:.0%} greedy legal, "
          f"base {BASE_GREEDY_REFERENCE:.0%}); early stop: {result['stopped_early']}")


if __name__ == "__main__":
    main()
