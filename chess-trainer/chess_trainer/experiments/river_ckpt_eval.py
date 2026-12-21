"""
river_ckpt_eval -- did the River-trained checkpoint actually learn?
===================================================================

The first River speed-bench arm finished all its steps but emitted no loss
curve, so "did it learn?" could not be answered from the run doc.  This
one-shot eval answers it directly: measure move legality on the same
benchmark positions for (a) the untrained River base model and (b) a
river:// checkpoint, and print them side by side.

This script also exposes the **token-budget diagnostic arm** that revealed
why greedy legality was only 12.5% on the first speed-bench run:

  * The default ``max_move_tokens=8`` is exhausted inside the thinking trace
    that River's reasoning models emit before every answer.  Generation stops
    mid-thought; ``_strip_thinking`` receives an unclosed ``<think>`` tag and
    returns an empty string -- no move.
  * The default ``stop=["\\n"]`` fires on the first newline *inside* the
    thinking trace, same outcome.

Running ``ckpt_broken`` (same checkpoint, original broken params) vs ``ckpt``
(corrected 300-token budget, no stop sequences) confirms whether the SFT
actually learned chess or whether the gap was purely a budget artifact.
See ``docs/research/RIVER_DIAGNOSTIC.md`` for the full root cause write-up.

This script samples directly via ``river_io.{sample_moves,batch_sample_moves}``
with explicit per-arm params so the comparison is guaranteed to differ only
in the sampling configuration, not in prompt or parser.

Usage::

    CHESS_PROVIDER=river PYTHONPATH=chess-trainer \\
        python -m chess_trainer.experiments.river_ckpt_eval

Environment variables
---------------------
RIVER_EVAL_CKPT_KEY   pointer key in checkpoints.json (default: spdrv_sft_sampler)
RIVER_EVAL_POSITIONS  number of benchmark positions (default: 20)
RIVER_EVAL_ARMS       comma list of arms to run:
                        base          -- untrained base, corrected budget
                        base_broken   -- untrained base, broken budget (8 tok + "\\n" stop)
                        ckpt          -- trained checkpoint, corrected budget
                        ckpt_broken   -- trained checkpoint, broken budget (8 tok + "\\n" stop)
                        ckpt_sampled  -- trained checkpoint, N-sample majority-vote policy
                      default: base,ckpt,ckpt_sampled
RIVER_EVAL_OUT        JSON results path
                      (default: artifacts/river_ckpt_eval.json, merged per arm)
RIVER_EVAL_N_SAMPLES  samples for the sampled-policy arm (default: 8)
RIVER_EVAL_TEMPERATURE temperature for the sampled-policy arm (default: 0.8)
"""

from __future__ import annotations

import json
import os
from collections import Counter


def _eval_arm(
    name: str,
    client,         # RiverSamplingClient
    tokenizer,
    positions: list,
    params,         # _RiverSamplingParams
    n_samples: int,
    out_path: str,
    results: dict,
) -> None:
    """Evaluate one arm directly via river_io.sample_moves with the given params.

    This is arm-local rather than going through evaluate.measure_move_quality /
    evaluate.model_move, both of which re-build sampling params from global
    config and would ignore the per-arm ``params`` argument.  Keeping the loop
    here guarantees the broken vs corrected arms differ *only* in their
    sampling configuration.

    For ``n_samples == 1`` (greedy / broken greedy arms) the policy plays the
    single sample if legal, otherwise forfeits.  For ``n_samples > 1`` the
    policy does majority-vote over legal samples -- the same logic as
    evaluate.sampled_model_move, but wired to the explicit params.
    """
    from chess_trainer.chess_core import render_prompt, parse_move
    from chess_trainer.river_io import sample_moves

    is_sampled = n_samples > 1
    print(f"\n== {name} ({'sampled N=' + str(n_samples) if is_sampled else 'greedy'}, "
          f"tok={params.max_tokens}, stop={params.stop!r}) ==")
    print(f"   checkpoint : {client.checkpoint or 'untrained base'}")

    legal = 0
    for pos in positions:
        board = pos.board
        prompt = render_prompt(board, cot=False)
        samples = sample_moves(client, tokenizer, prompt, n_samples, params)
        if is_sampled:
            votes: Counter[str] = Counter()
            for s in samples:
                pm = parse_move(s.text, board, cot=False)
                if pm.legal and pm.move is not None:
                    votes[pm.move.uci()] += 1
            if votes:
                legal += 1
        else:
            # greedy: single sample
            pm = parse_move(samples[0].text, board, cot=False)
            if pm.legal and pm.move is not None:
                legal += 1

    rate = legal / len(positions) if positions else float("nan")
    print(f"   positions  : {len(positions)}")
    print(f"   legal rate : {rate:.2%}")

    arm_row: dict = {
        "checkpoint": client.checkpoint,
        "params": {
            "max_tokens": params.max_tokens,
            "stop": params.stop,
            "temperature": params.temperature,
            "n_samples": n_samples,
        },
        "positions": len(positions),
        "legal_rate": rate,
    }
    # Plausibility check: a TRAINED checkpoint under corrected (non-broken)
    # params should clear the legality floor; anything below is flagged as
    # suspect instead of reported as a clean number. Untrained-base arms and
    # deliberately-broken diagnostic arms are expected to be low, so they are
    # exempt (their whole point is to demonstrate the failure mode).
    from chess_trainer import run_status
    trained_arm = name.startswith("ckpt") and not name.endswith("_broken")
    if trained_arm:
        reason = run_status.legality_suspect(rate)
        if reason:
            arm_row["suspect"] = True
            arm_row["suspect_reason"] = reason
            print(f"   *** SUSPECT: {reason}")
    results[name] = arm_row
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    from chess_trainer import checkpoints, rl_env
    from chess_trainer.config import CONFIG
    from chess_trainer.river_io import (
        RiverSamplingClient,
        _RiverSamplingParams,
        get_base_model,
        make_sampling_params,
    )

    ckpt_key = os.environ.get("RIVER_EVAL_CKPT_KEY", "spdrv_sft_sampler")
    n_positions = int(os.environ.get("RIVER_EVAL_POSITIONS", "20"))
    arms = os.environ.get("RIVER_EVAL_ARMS", "base,ckpt,ckpt_sampled").split(",")
    out_path = os.environ.get(
        "RIVER_EVAL_OUT",
        os.path.normpath(
            os.path.join(
                os.path.dirname(__file__), "..", "..", "artifacts",
                "river_ckpt_eval.json",
            )
        ),
    )
    n_samples = int(os.environ.get("RIVER_EVAL_N_SAMPLES", "8"))
    temperature = float(os.environ.get("RIVER_EVAL_TEMPERATURE", "0.8"))

    ckpt_path = checkpoints.load_pointer(ckpt_key)
    if any(a in ("ckpt", "ckpt_broken", "ckpt_sampled") for a in arms) and not ckpt_path:
        raise SystemExit(f"No checkpoint pointer under key {ckpt_key!r} in checkpoints.json")

    base_model = get_base_model()
    print(f"Base model : {base_model}")
    print(f"Checkpoint : {ckpt_path} (key={ckpt_key})")
    print(f"Positions  : {n_positions}")

    positions = rl_env.sample_positions(CONFIG, n=n_positions)

    results: dict = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            try:
                results = json.load(f)
            except (json.JSONDecodeError, OSError):
                results = {}

    # --- sampling params ---------------------------------------------------
    # Corrected params: large budget, no stop sequences (River-standard).
    corrected_params = make_sampling_params(config=CONFIG, temperature=0.0)

    # Broken params: mimics the original speed-bench bug.
    # 8 tokens + "\n" stop -- the same values the terse path used before this
    # diagnostic was written.  Used to prove the budget was the culprit.
    broken_params = _RiverSamplingParams(
        max_tokens=8,
        temperature=0.0,
        stop=["\n"],
    )

    # Sampled-policy params: non-zero temperature, large budget.
    sampled_params = make_sampling_params(config=CONFIG, temperature=temperature)

    base_client = RiverSamplingClient(base_model=base_model, checkpoint=None)
    ckpt_client = RiverSamplingClient(base_model=base_model, checkpoint=ckpt_path)

    # Pre-load tokenizers (both arms share the same base model, so one object).
    base_tok = base_client.get_tokenizer()
    ckpt_tok = ckpt_client.get_tokenizer()

    arm_spec = {
        "base":         (base_client, base_tok, corrected_params, 1),
        "base_broken":  (base_client, base_tok, broken_params,    1),
        "ckpt":         (ckpt_client, ckpt_tok, corrected_params, 1),
        "ckpt_broken":  (ckpt_client, ckpt_tok, broken_params,    1),
        "ckpt_sampled": (ckpt_client, ckpt_tok, sampled_params,   n_samples),
    }

    for arm in arms:
        arm = arm.strip()
        if arm not in arm_spec:
            print(f"[river_ckpt_eval] Unknown arm {arm!r}; skipping.")
            continue
        client, tok, params, n = arm_spec[arm]
        _eval_arm(arm, client, tok, positions, params, n, out_path, results)

    print(f"\nResults written to {out_path}")

    # Summary table
    print("\n── Summary ─────────────────────────────────────────────────────────")
    fmt = "{:<15s}  legal={:.2%}  tok={:<5s}  stop={}"
    for arm in ("base_broken", "base", "ckpt_broken", "ckpt", "ckpt_sampled"):
        if arm not in results:
            continue
        r = results[arm]
        p = r.get("params", {})
        tok = str(p.get("max_tokens", "?"))
        stop = repr(p.get("stop", []))
        line = fmt.format(arm, r["legal_rate"], tok, stop)
        if r.get("suspect"):
            line += "  *** SUSPECT"
        print(line)
    print("─────────────────────────────────────────────────────────────────────")

    # Diagnostic conclusion (only when both broken and corrected ckpt arms ran).
    if "ckpt_broken" in results and "ckpt" in results:
        b = results["ckpt_broken"]["legal_rate"]
        c = results["ckpt"]["legal_rate"]
        delta = c - b
        print(f"\nBudget-fix delta: ckpt_broken={b:.2%} -> ckpt={c:.2%} (+{delta:.2%})")
        if delta >= 0.15:
            print("  => Token budget was the primary cause of the low legality rate.")
        elif delta >= 0.05:
            print("  => Budget contributed but base-model disadvantage also plays a role.")
        else:
            print("  => Budget fix had little effect; investigate base model or LR.")


if __name__ == "__main__":
    main()
