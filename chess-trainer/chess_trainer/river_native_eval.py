"""
river_native_eval -- can River's 35B base clear the legality floor 8B could not?
================================================================================

The 8B native-thinking experiment (``native_eval.py``,
``NATIVE_THINKING_EXPERIMENT.md``) was stark: native ``<think>`` reasoning on
the *untrained* Qwen3-8B base scored **0% legal** even at a 2048-token budget.
This module asks whether sheer capacity changes that verdict: River's ~35B
reasoning MoE (``Qwen/Qwen3.6-35B-A3B-FP8``), untrained on our chess data,
measured under three prompting arms on the same seeded position procedure:

* **terse**  -- move-only raw-completion prompt (thinking stripped by the
  River backend; budget ``RIVER_MAX_MOVE_TOKENS``, default 300).
* **native** -- the chat template with thinking enabled and a *generous*
  budget (``RIVER_NATIVE_MAX_TOKENS``, default 4096). Note: River exposes no
  separate max-*thinking*-token control (verified against the live SDK --
  ``Session.sample`` has only ``max_tokens``), so the thinking budget IS the
  completion budget, recorded per arm in the results file.
* **cot**    -- our taught reason-then-``<move>`` format used purely as a
  *prompt* (no 35B SFT exists); budget ``RIVER_COT_MAX_TOKENS``, default 1024.

This is measurement only: no training, no registry writes, no serving change.

Like ``native_eval.py`` it is **chunkable** -- one arm per invocation, results
appended to ``artifacts/river35_native_eval_results.json`` so an interrupted
campaign resumes without repeating finished arms::

    CHESS_PROVIDER=river RIVER_NATIVE_EVAL_ARM=terse  python -m chess_trainer.river_native_eval
    CHESS_PROVIDER=river RIVER_NATIVE_EVAL_ARM=native python -m chess_trainer.river_native_eval
    CHESS_PROVIDER=river RIVER_NATIVE_EVAL_ARM=cot    python -m chess_trainer.river_native_eval
    CHESS_PROVIDER=river RIVER_NATIVE_EVAL_ARM=all    python -m chess_trainer.river_native_eval
    RIVER_NATIVE_EVAL_ARM=report python -m chess_trainer.river_native_eval

Progress is visible through the standard status CLI (run
``river35-native-eval``). Bench rows for these arms pre-set ``suspect=False``:
the legality plausibility floor exists to catch silent generation failures on
*trained* checkpoints, and an untrained base scoring near 0% legal is an
expected, real result -- flagging it would be noise.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core, rl_env, run_status
from chess_trainer import completion_benchmark as cb
from chess_trainer import stockfish_engine as sf


RUN_ID = "river35-native-eval"
_RESULTS_FILE = os.path.join(CONFIG.data_dir, "river35_native_eval_results.json")

# Budgets (task contract: record the exact budget per arm in the results file).
NATIVE_MAX_TOKENS = int(os.environ.get("RIVER_NATIVE_MAX_TOKENS", "4096"))
COT_MAX_TOKENS = int(os.environ.get("RIVER_COT_MAX_TOKENS", "1024"))
TERSE_MAX_TOKENS = int(os.environ.get("RIVER_MAX_MOVE_TOKENS", "300"))

# Bound runaway games: at thousands of tokens per move a legal-playing 35B
# could otherwise burn hours in one game. A cap ends the game as a draw
# (counts as completed) -- recorded in the results so the caveat is explicit.
MAX_PLIES = int(os.environ.get("RIVER_NATIVE_EVAL_MAX_PLIES", "60"))

ARMS = {
    "terse": {
        "label": "terse prompt (35B base)",
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=False),
        "max_tokens": TERSE_MAX_TOKENS,
        "prompt_style": "raw move-only completion prompt (chess_core.render_prompt, "
                        "cot=False); River backend strips any <think> block; no stop "
                        "sequences, max_tokens is the only terminator",
    },
    "native": {
        "label": "native long thinking (35B base)",
        "cfg": lambda c: replace(
            c, rl_cot=False, native_thinking=True,
            native_thinking_max_tokens=NATIVE_MAX_TOKENS,
        ),
        "max_tokens": NATIVE_MAX_TOKENS,
        "prompt_style": "instruct chat template with enable_thinking=True "
                        "(chess_core.render_native_prompt); the template pre-opens "
                        "<think> in the generation prompt, so the completion is "
                        "trace + '</think>' + answer; stop=['<|im_end|>']; move "
                        "parsed from the post-</think> answer",
    },
    "cot": {
        "label": "custom CoT prompt (35B base)",
        "cfg": lambda c: replace(c, rl_cot=True, native_thinking=False,
                                 cot_max_tokens=COT_MAX_TOKENS),
        "max_tokens": COT_MAX_TOKENS,
        "prompt_style": "our taught reason-then-<move> format as a prompt only "
                        "(chess_core.render_prompt, cot=True) -- no SFT exists for "
                        "35B; stop=['</move>']; move parsed from the <move> tag; "
                        "RIVER_KEEP_UNCLOSED_THINK=1 so a spontaneous <think> block "
                        "cut by the </move> stop keeps its content (the model often "
                        "commits the move inside the trace)",
    },
}
REPORT_ORDER = ["terse", "native", "cot"]

# Recorded 8B arms (NATIVE_THINKING_EXPERIMENT.md) -- reused, never re-run.
EIGHT_B_REFERENCE = {
    "native thinking (8B base)": {
        "legal_rate": 0.0, "median_forfeit_ply": 2, "completion_rate": 0.0,
        "avg_completion_tokens": 1024.0, "note": "0% legal even at a 2048-token budget",
    },
    "terse baseline (8B trained)": {
        "legal_rate": 0.88, "median_forfeit_ply": 20, "completion_rate": 0.0,
        "avg_completion_tokens": 5.0,
    },
}


def _load_results() -> dict:
    if not os.path.exists(_RESULTS_FILE):
        return {}
    with open(_RESULTS_FILE) as f:
        return json.load(f)


def _save_result(arm: str, payload: dict) -> None:
    data = _load_results()
    data[arm] = payload
    os.makedirs(os.path.dirname(_RESULTS_FILE), exist_ok=True)
    tmp = _RESULTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, _RESULTS_FILE)
    print(f"\nsaved '{arm}' result -> {_RESULTS_FILE}")


def _median(xs: list) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def _sampling_client():
    from chess_trainer.river_io import RiverSamplingClient, get_base_model

    base = get_base_model()
    print(f"    model: <untrained River base {base}>")
    return RiverSamplingClient(base_model=base, checkpoint=None)


def _measure_cost(sampling_client, tokenizer, positions, config: Config, keep_samples: int = 3):
    """Greedy one move per position; per-move token counts (median + mean) and
    wall-clock, plus a few raw completions for the write-up."""
    from chess_trainer.provider_io import make_sampling_params, sample_moves

    sp = make_sampling_params(config, temperature=0.0)
    token_counts: list[int] = []
    texts: list[str] = []
    per_move_secs: list[float] = []
    for pos in positions:
        if config.native_thinking:
            prompt = chess_core.render_native_prompt(pos.board, tokenizer)
        else:
            prompt = chess_core.render_prompt(pos.board, config.rl_cot)
        t0 = time.time()
        s = sample_moves(sampling_client, tokenizer, prompt, 1, sp)[0]
        per_move_secs.append(time.time() - t0)
        token_counts.append(len(s.token_ids))
        if len(texts) < keep_samples:
            texts.append(s.text)
    n = max(1, len(positions))
    return {
        "moves": len(positions),
        "avg_completion_tokens": sum(token_counts) / n,
        "median_completion_tokens": _median(token_counts),
        "avg_seconds_per_move": sum(per_move_secs) / n,
        "median_seconds_per_move": _median(per_move_secs),
        "samples": texts,
    }


def evaluate_arm(arm: str, config: Config, games: int, n_positions: int) -> dict:
    from chess_trainer.evaluate import measure_move_quality

    spec = ARMS[arm]
    cfg = spec["cfg"](config)
    if arm == "cot":
        # See ARMS["cot"]["prompt_style"]: without this, a spontaneous <think>
        # block cut by the </move> stop is stripped to an empty completion.
        os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")
    print(f"\n--- Evaluating arm: {spec['label']} ({arm}) ---")
    print(f"    native_thinking={cfg.native_thinking}  rl_cot={cfg.rl_cot}  "
          f"max_tokens={spec['max_tokens']}")
    sampling_client = _sampling_client()
    tokenizer = sampling_client.get_tokenizer()

    # Same seeded position procedure as the 8B native-thinking experiment
    # (native_eval.py: plain terse config, seed 123).
    positions = rl_env.sample_positions(
        replace(config, rl_cot=False, native_thinking=False), n=n_positions, seed=123
    )

    with sf.open_engine() as engine:
        completion = cb.run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, games,
            skill_level=0, max_plies=MAX_PLIES,
        )
        mq = measure_move_quality(sampling_client, tokenizer, engine, positions, cfg)
        cost = _measure_cost(sampling_client, tokenizer, positions, cfg)

    return {
        "label": spec["label"],
        "model": sampling_client.base_model,
        "prompt_style": spec["prompt_style"],
        "max_tokens_budget": spec["max_tokens"],
        "max_plies_cap": MAX_PLIES,
        "completion": {
            "completion_rate": completion.completion_rate,
            "match_score": completion.score,
            "avg_game_plies": completion.avg_game_plies,
            "forfeit_plies": sorted(completion.forfeit_plies),
            "games": completion.games,
        },
        "move_quality": {
            "n": mq.n,
            "legal_rate": mq.legal_rate,
            "avg_cp_loss": mq.avg_centipawn_loss,
        },
        "cost": {k: v for k, v in cost.items() if k != "samples"},
        "samples": cost["samples"],
    }


def print_report(data: dict) -> None:
    present = [a for a in REPORT_ORDER if a in data]
    if not present:
        print("No arms evaluated yet.")
        return

    def cell(v, fmt):
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)

    labels = [data[a]["label"] for a in present]
    width = 30
    header = f"  {'metric':<28}" + "".join(f" | {l:>{width}}" for l in labels)
    print("\n" + "=" * len(header))
    print("River 35B base: terse vs native long thinking vs CoT prompt (greedy)")
    print("=" * len(header))
    print(header)
    print("  " + "-" * (len(header) - 2))

    def row(name, getter, fmt):
        cells = "".join(f" | {cell(getter(data[a]), fmt):>{width}}" for a in present)
        print(f"  {name:<28}{cells}")

    row("token budget", lambda d: d["max_tokens_budget"], "{:d}")
    row("completion rate", lambda d: d["completion"]["completion_rate"], "{:.0%}")
    row("match score", lambda d: d["completion"]["match_score"], "{:.2f}")
    row("avg game plies", lambda d: d["completion"]["avg_game_plies"], "{:.0f}")
    row("median forfeit ply", lambda d: _median(d["completion"]["forfeit_plies"]), "{:.0f}")
    row("move legal rate", lambda d: d["move_quality"]["legal_rate"], "{:.0%}")
    row("avg cp loss (legal only)", lambda d: d["move_quality"]["avg_cp_loss"], "{:.0f}")
    row("median completion tokens", lambda d: d["cost"]["median_completion_tokens"], "{:.0f}")
    row("avg sec / move", lambda d: d["cost"]["avg_seconds_per_move"], "{:.2f}")
    print("=" * len(header))

    print("\n8B reference (recorded, NATIVE_THINKING_EXPERIMENT.md -- not re-run):")
    for label, ref in EIGHT_B_REFERENCE.items():
        print(f"  {label}: legal {ref['legal_rate']:.0%}, median forfeit ply "
              f"{ref['median_forfeit_ply']}, ~{ref['avg_completion_tokens']:.0f} tok/move"
              + (f"  ({ref['note']})" if ref.get("note") else ""))

    for a in present:
        print(f"\nSample completions -- {data[a]['label']}:")
        for i, s in enumerate(data[a].get("samples", [])):
            snippet = s if len(s) < 600 else s[:300] + " ... " + s[-260:]
            print(f"  [{i}] {snippet!r}")


def _bench_row(arm: str, payload: dict) -> dict:
    """Bench-log row for one arm. suspect=False is pre-set deliberately: the
    plausibility floor guards *trained* checkpoints against silent generation
    failures; an untrained base near 0% legal is an expected real result."""
    return {
        "arm": arm,
        "label": payload["label"],
        "greedy": {
            "completion_rate": payload["completion"]["completion_rate"],
            "match_score": payload["completion"]["match_score"],
            "games": payload["completion"]["games"],
        },
        "move_quality": {"legal_rate": payload["move_quality"]["legal_rate"]},
        "max_tokens_budget": payload["max_tokens_budget"],
        "suspect": False,
        "suspect_note": "untrained 35B base under prompting-only arms; near-0% "
                        "legality is an expected result, not a generation failure",
    }


def run_arm_with_status(arm: str, config: Config, games: int, n_positions: int) -> None:
    data = _load_results()
    done_before = [a for a in REPORT_ORDER if a in data]
    rs = run_status.RunStatus(
        RUN_ID, kind="eval", total_steps=len(REPORT_ORDER),
        phase=f"arm:{arm}", note="River 35B base benchmark (measurement only)",
    )
    rs.update(step=len(done_before), force=True)
    try:
        payload = evaluate_arm(arm, config, games, n_positions)
    except BaseException as exc:  # noqa: BLE001 -- fail() then re-raise
        rs.fail(f"arm {arm}: {exc}")
        raise
    _save_result(arm, payload)
    data = _load_results()
    done = [a for a in REPORT_ORDER if a in data]
    rs.record_bench(len(done), **_bench_row(arm, payload))
    rs.update(step=len(done), phase=f"arm:{arm}:done", force=True)
    if all(a in data for a in REPORT_ORDER):
        rs.finish(note="all arms complete")
        print_report(data)
    else:
        missing = [a for a in REPORT_ORDER if a not in data]
        print(f"\n(arms still to run: {missing})")


def main(config: Config = CONFIG) -> None:
    arm = os.environ.get("RIVER_NATIVE_EVAL_ARM", "report").strip().lower()
    games = int(os.environ.get("RIVER_NATIVE_EVAL_GAMES", 4))
    n_positions = int(os.environ.get("RIVER_NATIVE_EVAL_POSITIONS", 8))

    if arm == "report":
        print_report(_load_results())
        return
    if arm == "all":
        # Per-arm resume: skip arms already in the results file.
        data = _load_results()
        todo = [a for a in REPORT_ORDER if a not in data]
        if not todo:
            print("All arms already evaluated.")
            print_report(data)
            return
        for a in todo:
            run_arm_with_status(a, config, games, n_positions)
        return
    if arm not in ARMS:
        raise SystemExit(
            f"Unknown RIVER_NATIVE_EVAL_ARM={arm!r}; choose from "
            f"{list(ARMS)}, 'all', or 'report'."
        )
    run_arm_with_status(arm, config, games, n_positions)


if __name__ == "__main__":
    main()
