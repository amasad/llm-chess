"""
river_sft_ablation -- why did SFT make the River 35B base WORSE?
================================================================

Apples-to-apples measurement (``river_ckpt_eval.py``, 2026-07-18) showed the
untrained 35B base at **70% greedy legal** while its own 100k-row rank-32
terse-SFT checkpoint (``speed100k_river_sft_final_infer``, LR 2e-4) sits at
**5% greedy / 55% best-of-8**.  Two candidate explanations:

* **LR damage** -- 2e-4 on a rank-32 adapter over a 35B MoE is too hot; the
  adapter overwrites good behavior with confident noise.
* **Format damage** -- 10-token terse targets train a reasoning model to
  suppress the very ``<think>`` circuits it was using to pick legal moves.

This chunkable campaign trains three small (default 20k terse / ~5k CoT rows)
rank-32 LoRA arms on the same base and evaluates greedy legality on the same
20-position benchmark used by ``river_ckpt_eval``:

=============  =======  ========================  ==========================
arm            LR       data / prompt format      what it isolates
=============  =======  ========================  ==========================
terse_hot      2e-4     terse (original recipe)   replicates the damage
terse_low      2e-5     terse (same rows)         LR hypothesis
cot_hot        2e-4     grounded CoT traces       format hypothesis
=============  =======  ========================  ==========================

Reading the grid: if ``terse_low`` recovers legality while ``terse_hot``
collapses, LR is the culprit.  If both terse arms collapse but ``cot_hot``
holds up, format is the culprit.  If everything collapses, the recipe is
broken more deeply (rank cap, tokenization, loss masking).

One arm per invocation (each is slow); per-arm resume via the results file
*and* river_io.run_sft's own step-level resume sidecar.  Run through the
arm-file-guarded workflow "River SFT Ablation":

    touch chess-trainer/artifacts/.arm-river-ablate   # arm
    # then restart the workflow

Environment variables
---------------------
RIVER_ABLATE_ARM        terse_hot | terse_low | cot_hot | all | report
                        (default: all)
RIVER_ABLATE_TERSE_ROWS terse dataset rows (default 20000)
RIVER_ABLATE_COT_ROWS   CoT dataset target rows (default 5000)
RIVER_ABLATE_POSITIONS  eval positions (default 20, same seed as ckpt eval)
RIVER_ABLATE_HOT_LR     "hot" learning rate (default 2e-4, the original)
RIVER_ABLATE_LOW_LR     "low" learning rate (default 2e-5)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts"))
_ARM_FILE = os.path.join(_ART, ".arm-river-ablate")
_RESULTS_FILE = os.path.join(_ART, "river_sft_ablation.json")
_TERSE_DATASET = os.path.join(_ART, "river_ablate_terse.jsonl")
_COT_DATASET = os.path.join(_ART, "river_ablate_cot.jsonl")

RUN_ID = "river-sft-ablation"
BASE_GREEDY_REFERENCE = 0.70   # river_ckpt_eval.json 'base' arm, 20 positions
SPEED100K_GREEDY_REFERENCE = 0.05

HOT_LR = float(os.environ.get("RIVER_ABLATE_HOT_LR", "2e-4"))
LOW_LR = float(os.environ.get("RIVER_ABLATE_LOW_LR", "2e-5"))

ARMS: dict[str, dict] = {
    "terse_hot": {
        "label": f"terse targets @ LR {HOT_LR:g} (original recipe, small scale)",
        "lr": HOT_LR,
        "cot": False,
    },
    "terse_low": {
        "label": f"terse targets @ LR {LOW_LR:g} (LR hypothesis)",
        "lr": LOW_LR,
        "cot": False,
    },
    "cot_hot": {
        "label": f"grounded CoT targets @ LR {HOT_LR:g} (format hypothesis)",
        "lr": HOT_LR,
        "cot": True,
    },
}
REPORT_ORDER = ["terse_hot", "terse_low", "cot_hot"]


# ---------------------------------------------------------------------------
# results file (atomic, per-arm resume)
# ---------------------------------------------------------------------------
def _load_results() -> dict:
    if os.path.exists(_RESULTS_FILE):
        try:
            with open(_RESULTS_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_result(arm: str, payload: dict) -> None:
    results = _load_results()
    results[arm] = payload
    os.makedirs(_ART, exist_ok=True)
    tmp = _RESULTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, _RESULTS_FILE)


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
def _ensure_terse_dataset() -> str:
    n = int(os.environ.get("RIVER_ABLATE_TERSE_ROWS", "20000"))
    if os.path.exists(_TERSE_DATASET):
        rows = sum(1 for _ in open(_TERSE_DATASET))
        if rows >= n:
            print(f"[ablate] terse dataset ready: {rows} rows")
            return _TERSE_DATASET
    from chess_trainer import public_data_pipeline
    print(f"[ablate] building terse dataset ({n} rows) ...")
    public_data_pipeline.build(_TERSE_DATASET, max_positions=n)
    return _TERSE_DATASET


def _ensure_cot_dataset() -> str:
    target = int(os.environ.get("RIVER_ABLATE_COT_ROWS", "5000"))
    from chess_trainer import cot_data_pipeline
    from chess_trainer.config import CONFIG
    have = sum(1 for _ in open(_COT_DATASET)) if os.path.exists(_COT_DATASET) else 0
    seed = 0
    while have < target:
        print(f"[ablate] CoT dataset {have}/{target} rows; generating chunk (seed={seed}) ...")
        added = cot_data_pipeline.build_cot_dataset(
            CONFIG, out_path=_COT_DATASET, seed=seed, append=True
        )
        have += added
        seed += 1
        if added == 0 and seed > 50:
            raise RuntimeError("[ablate] CoT generation stalled; aborting")
    print(f"[ablate] CoT dataset ready: {have} rows")
    return _COT_DATASET


# ---------------------------------------------------------------------------
# eval (same procedure as river_ckpt_eval: 20 positions, greedy, corrected params)
# ---------------------------------------------------------------------------
def _eval_checkpoint(checkpoint: str | None, cot: bool, n_positions: int) -> dict:
    from chess_trainer import rl_env
    from chess_trainer.chess_core import parse_move, render_prompt
    from chess_trainer.config import CONFIG
    from chess_trainer.river_io import (
        RiverSamplingClient,
        get_base_model,
        make_sampling_params,
        sample_moves,
    )

    if cot:
        # A spontaneous/taught <think> block cut by the </move> stop must keep
        # its content -- see river_native_eval's cot arm.
        os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")

    client = RiverSamplingClient(base_model=get_base_model(), checkpoint=checkpoint)
    tokenizer = client.get_tokenizer()
    params = make_sampling_params(config=CONFIG, temperature=0.0, cot=cot, native=False)
    positions = rl_env.sample_positions(CONFIG, n=n_positions)

    legal = 0
    samples: list[str] = []
    for pos in positions:
        prompt = render_prompt(pos.board, cot=cot)
        s = sample_moves(client, tokenizer, prompt, 1, params)[0]
        if len(samples) < 3:
            samples.append(s.text[:400])
        pm = parse_move(s.text, pos.board, cot=cot)
        if pm.legal and pm.move is not None:
            legal += 1
    return {
        "positions": len(positions),
        "greedy_legal_rate": legal / len(positions) if positions else float("nan"),
        "params": {"max_tokens": params.max_tokens, "stop": params.stop,
                   "temperature": params.temperature, "cot_prompt": cot},
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# one arm: train then eval
# ---------------------------------------------------------------------------
def run_arm(arm: str, rs) -> dict:
    from chess_trainer.config import CONFIG
    from chess_trainer.river_io import run_sft

    spec = ARMS[arm]
    dataset = _ensure_cot_dataset() if spec["cot"] else _ensure_terse_dataset()
    rows = sum(1 for _ in open(dataset))

    cfg = replace(
        CONFIG,
        sft_learning_rate=spec["lr"],
        sft_epochs=1,
        sft_checkpoint_every=50,   # step-level resume across workflow reboots
        lora_rank=32,
    )
    print(f"\n--- ablation arm {arm}: {spec['label']} ---")
    print(f"    dataset={dataset} rows={rows} lr={spec['lr']:g} rank=32 epochs=1")

    train_run_id = f"river_ablate_{arm}"
    infer_path = run_sft(dataset, train_run_id, rs, config=cfg)
    checkpoint = infer_path if infer_path.startswith("river://") else f"river://{infer_path}"

    n_positions = int(os.environ.get("RIVER_ABLATE_POSITIONS", "20"))
    print(f"[ablate] evaluating {arm} on {n_positions} positions "
          f"({'CoT' if spec['cot'] else 'terse'} prompt, greedy) ...")
    ev = _eval_checkpoint(checkpoint, spec["cot"], n_positions)
    print(f"[ablate] {arm}: greedy legal {ev['greedy_legal_rate']:.0%} "
          f"(base reference {BASE_GREEDY_REFERENCE:.0%})")

    return {
        "label": spec["label"],
        "lr": spec["lr"],
        "format": "cot" if spec["cot"] else "terse",
        "dataset": os.path.basename(dataset),
        "rows": rows,
        "checkpoint": checkpoint,
        "eval": ev,
        "references": {
            "untrained_base_greedy": BASE_GREEDY_REFERENCE,
            "speed100k_ckpt_greedy": SPEED100K_GREEDY_REFERENCE,
        },
    }


def _bench_row(arm: str, payload: dict) -> dict:
    return {
        "greedy": {"legal_rate": payload["eval"]["greedy_legal_rate"]},
        "arm": arm,
        "label": payload["label"],
        # Ablation arms *test* whether training destroys legality; a low rate
        # is a candidate real outcome, not a harness failure.
        "suspect": False,
        "suspect_note": "ablation arm: low legality is a candidate outcome by design",
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def print_report(results: dict) -> None:
    if not results:
        print("No ablation arms finished yet.")
        return
    print("\n== River 35B SFT-damage ablation ==")
    print(f"{'arm':<12} {'lr':>8} {'format':>7} {'rows':>7} {'greedy legal':>13}")
    print(f"{'(base)':<12} {'-':>8} {'-':>7} {'0':>7} {BASE_GREEDY_REFERENCE:>12.0%}")
    print(f"{'(speed100k)':<12} {'2e-4':>8} {'terse':>7} {'100000':>7} {SPEED100K_GREEDY_REFERENCE:>12.0%}")
    for arm in REPORT_ORDER:
        if arm not in results:
            continue
        r = results[arm]
        print(f"{arm:<12} {r['lr']:>8g} {r['format']:>7} {r['rows']:>7} "
              f"{r['eval']['greedy_legal_rate']:>12.0%}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    mode = os.environ.get("RIVER_ABLATE_ARM", "all").strip()
    if mode == "report":
        print_report(_load_results())
        return

    # Arm-file guard (one-shot; a reboot mid-campaign resumes via results file
    # only when re-armed intentionally).
    if not os.path.exists(_ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            f"To launch intentionally:\n  touch {_ARM_FILE}\n  restart this workflow."
        )
        sys.exit(0)
    os.remove(_ARM_FILE)

    provider = os.environ.get("CHESS_PROVIDER", "").lower()
    if provider != "river":
        print("ERROR: CHESS_PROVIDER must be 'river'.")
        sys.exit(1)

    from chess_trainer.river_io import _get_api_key
    _get_api_key()  # fail loudly before doing any work

    from chess_trainer.run_status import RunStatus

    arms = REPORT_ORDER if mode == "all" else [a.strip() for a in mode.split(",")]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"Unknown arm {a!r}; choose from {REPORT_ORDER}")

    done = _load_results()
    todo = [a for a in arms if a not in done]
    rs = RunStatus(
        run=RUN_ID, kind="sft", phase="init",
        note="SFT-damage ablation on River 35B (LR vs format)",
    )
    rs._total_steps = len(REPORT_ORDER)

    try:
        for arm in todo:
            payload = run_arm(arm, rs)
            _save_result(arm, payload)
            done = _load_results()
            rs._total_steps = len(REPORT_ORDER)  # run_sft overwrote it with train steps
            rs.record_bench(len(done), **_bench_row(arm, payload))
            rs.update(step=len(done), phase="between_arms", force=True)
            print(f"saved '{arm}' -> {_RESULTS_FILE}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    done = _load_results()
    if all(a in done for a in REPORT_ORDER):
        rs.finish(note="all ablation arms complete")
    print_report(done)


if __name__ == "__main__":
    main()
