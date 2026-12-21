"""
dense_benchmark -- benchmark a dense enumerate-and-score checkpoint
===================================================================

Runs, against the dense SFT checkpoint (CKPT_PREFIX=dense_ pointers):

1. **Enumeration accuracy** (NEW axis, :mod:`dense_eval`): per-position
   precision/recall of the generated legal-move list on held-out positions,
   plus trace hygiene and median completion tokens. Reported separately,
   never merged into legality numbers.
2. **Completion benchmark** under both the greedy and the shipped sampled
   policy (:mod:`completion_benchmark`), with the dense prompt/parse path
   (``dense_cot=1`` + ``rl_cot=1`` so the </move> stop and tag parser apply).
3. **Phase-2 gate verdict** vs the terse 2M-SFT baseline
   (scale2m: greedy completion 10%, sampled 70%, 20 games):
   PASS iff enumeration accuracy is meaningfully above zero (list recall >=
   0.25) AND greedy completion >= the terse baseline's.

Standalone usage (appends a bench row + verdict to the run doc)::

    CHESS_PROVIDER=fireworks CKPT_PREFIX=dense_ RUN_ID=dense_cot \
      PYTHONPATH=chess-trainer python -u -m chess_trainer.dense_benchmark
"""

from __future__ import annotations

import dataclasses
import os

from chess_trainer import checkpoints, chess_core, dense_eval
from chess_trainer.config import CONFIG, Config

# Terse 2M-SFT baseline (scale2m_sft-addce69c registry metrics, 20 games).
TERSE_BASELINE = {
    "id": "scale2m_sft-addce69c",
    "greedy_completion_rate": 0.10,
    "sampled_completion_rate": 0.70,
    "games": 20,
}


def dense_eval_config(base: Config = CONFIG) -> Config:
    """The eval config for a dense checkpoint: dense prompt/parse path with
    the dense token budget riding the CoT stop/budget plumbing."""
    return dataclasses.replace(
        base,
        dense_cot=True,
        rl_cot=True,
        native_thinking=False,
        cot_max_tokens=base.dense_max_tokens,
    )


def gate_verdict(enum_metrics: dict, greedy_metrics: dict) -> tuple[bool, str]:
    """The phase-2 go/no-go gate, applied mechanically."""
    recall = enum_metrics.get("list_recall", 0.0)
    greedy_cr = greedy_metrics.get("completion_rate", 0.0)
    base_cr = TERSE_BASELINE["greedy_completion_rate"]
    enum_ok = recall >= 0.25
    greedy_ok = greedy_cr >= base_cr
    verdict = "GO" if (enum_ok and greedy_ok) else "NO-GO"
    text = (
        f"Phase-2 gate: {verdict}. "
        f"Enumeration recall {recall:.2f} ({'meets' if enum_ok else 'FAILS'} "
        f">=0.25 'meaningfully above zero'); greedy completion "
        f"{greedy_cr:.0%} vs terse-2M baseline {base_cr:.0%} "
        f"({'meets' if greedy_ok else 'FAILS'} the >=baseline gate)."
    )
    return verdict == "GO", text


def run_benchmark(rs=None, sampling_client=None, tokenizer=None) -> dict:
    """Run all axes; append a bench row (+ verdict) to the run doc.

    ``rs`` may be an existing RunStatus (when called inline from the
    launcher, which owns the doc) or None for standalone use, in which case
    the bench row is appended via ``append_bench`` without touching the doc.
    """
    from chess_trainer import stockfish_engine as sf
    from chess_trainer.completion_benchmark import run_both_policies
    from chess_trainer.evaluate import load_sampling_client

    config = dense_eval_config()
    if sampling_client is None:
        sampling_client, _svc = load_sampling_client(
            config, prefer=checkpoints.SFT_SAMPLER
        )
    if tokenizer is None:
        tokenizer = sampling_client.get_tokenizer()

    games = int(os.environ.get("COMPLETION_GAMES", "20"))

    print("[dense_benchmark] Enumeration-accuracy axis (held-out shard) ...")
    enum_rep = dense_eval.run_enumeration_eval(sampling_client, tokenizer, config)
    enum_metrics = enum_rep.as_metrics()
    enum_metrics["terse_tokens_per_move"] = dense_eval.terse_tokens_per_move(tokenizer)
    print(f"[dense_benchmark] enumeration: {enum_metrics}")

    print(f"[dense_benchmark] Completion benchmark ({games} games/policy) ...")
    with sf.open_engine() as engine:
        greedy_rep, sampled_rep = run_both_policies(
            sampling_client, tokenizer, engine, config, games
        )
    greedy = greedy_rep.as_metrics()
    sampled = sampled_rep.as_metrics()
    print(f"[dense_benchmark] greedy:  {greedy}")
    print(f"[dense_benchmark] sampled: {sampled}")

    ok, verdict_text = gate_verdict(enum_metrics, greedy)
    print(f"[dense_benchmark] {verdict_text}")

    row_extra = {
        "enumeration": enum_metrics,   # separate axis -- never merged into legality
        "baseline": TERSE_BASELINE,
        "verdict": verdict_text,
        "gate_pass": ok,
    }
    if rs is not None:
        rs.record_bench(step=0, greedy=greedy, sampled=sampled,
                        source="dense_benchmark", **row_extra)
    else:
        from chess_trainer import run_status
        run_status.append_bench(
            os.environ.get("RUN_ID", "dense_cot"),
            {"step": 0, "greedy": greedy, "sampled": sampled,
             "source": "dense_benchmark", **row_extra},
        )
    return {
        "enumeration": enum_metrics,
        "greedy": greedy,
        "sampled": sampled,
        "gate_pass": ok,
        "verdict": verdict_text,
    }


if __name__ == "__main__":
    run_benchmark()
