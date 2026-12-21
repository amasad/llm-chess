"""
hybrid_benchmark -- does the value model make the shipped policy stronger?
==========================================================================

Benchmarks the **hybrid** policy class: the move-prediction engine draws the
shipped policy's N samples, the legal ones go on the ballot, and the *value
model* (the harness-assisted lane's distilled evaluator) picks among them by
expected win% instead of raw vote count. See
:func:`evaluate.value_reranked_policy`.

Why this is its own policy class
--------------------------------
* Unlike **value-argmax** (the rules engine enumerates candidates -- legality
  by construction), only moves the LLM emitted are on the ballot here. The
  forfeit rule is identical to the shipped majority vote, so its completion
  rate remains an honest legality signal.
* Unlike the plain **sampled** majority vote, the winner among the legal
  candidates is chosen by the value model -- so any strength delta between the
  two arms below is *purely* the re-ranking.

Every bench row carries ``policy_class`` so downstream readers can't merge the
classes by accident.

What it measures (>=20 games per arm by default)
------------------------------------------------
Full games vs Stockfish (``HYBRID_SKILL``, default 0), same engine checkpoint,
same sampling budget, two arms side by side:

* ``sampled`` -- the plain majority-vote baseline (the app's policy);
* ``hybrid``  -- the value-reranked pick, plus how often the value model
  actually made the pick vs falling back to the vote.

Run via the arm-file-guarded workflow::

    touch chess-trainer/artifacts/.arm-hybrid-bench
    # restart the "Hybrid Value Bench" workflow

or standalone::

    CHESS_PROVIDER=fireworks HYBRID_BENCH_GAMES=20 PYTHONPATH=chess-trainer \
        python -u -m chess_trainer.hybrid_benchmark --force
"""

from __future__ import annotations

import os
import sys

POLICY_CLASS = "hybrid value-rerank (LLM candidates, value pick)"
BASELINE_CLASS = "sampled majority-vote (shipped)"
RUN_ID_DEFAULT = "hybrid_bench"

_ARTIFACTS = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts")
)
_ARM_FILE = os.path.join(_ARTIFACTS, ".arm-hybrid-bench")

# The value lane's flat sampler pointer, written by fireworks_value_sft under
# CKPT_PREFIX=value_. Spelled literally here (not via checkpoints.SFT_SAMPLER)
# so this benchmark finds the value model regardless of its own CKPT_PREFIX.
_VALUE_POINTER_KEY = "value_sft_sampler"


def _resolve_value_pointer() -> str:
    """The fireworks:// pointer of the value model used for re-ranking.

    ``VALUE_CKPT`` env wins; otherwise the value lane's flat sampler pointer.
    Loud failure when neither exists -- re-ranking with the base model as if it
    were the value model would be a silent lie."""
    from chess_trainer import checkpoints

    path = os.environ.get("VALUE_CKPT") or checkpoints.load_pointer(_VALUE_POINTER_KEY)
    if not path or not path.startswith("fireworks://"):
        raise RuntimeError(
            "No value checkpoint found: set VALUE_CKPT=fireworks://... or run "
            "the Fireworks Value SFT lane first (pointer key "
            f"'{_VALUE_POINTER_KEY}')."
        )
    return path


def _resolve_engine_pointer() -> str:
    """The fireworks:// pointer of the move-prediction engine under test.

    ``ENGINE_CKPT`` env wins; otherwise the registry's pinned *default* -- the
    checkpoint the app actually ships -- NOT the flat rl_sampler/sft_sampler
    pointers (those can be stale tinker:// paths that would silently fall back
    to the untrained base model)."""
    from chess_trainer import checkpoints

    path = os.environ.get("ENGINE_CKPT")
    if not path:
        entry = checkpoints.get_default_checkpoint() or {}
        path = entry.get("sampler_path")
    if not path or not path.startswith("fireworks://"):
        raise RuntimeError(
            "No Fireworks engine checkpoint: set ENGINE_CKPT=fireworks://... "
            f"or promote a fireworks:// registry default (got: {path!r})."
        )
    return path


def main() -> None:
    force = "--force" in sys.argv
    if not force:
        if not os.path.exists(_ARM_FILE):
            print(
                "Disarmed launcher: refusing to start.\n"
                f"To launch intentionally:\n  touch {_ARM_FILE}\n"
                "  restart this workflow (or run with --force)."
            )
            sys.exit(0)
        os.remove(_ARM_FILE)
        print(f"Arm file found and removed: {_ARM_FILE}")

    from chess_trainer import stockfish_engine as sf
    from chess_trainer.completion_benchmark import (
        print_report,
        run_completion_benchmark,
    )
    from chess_trainer.config import CONFIG
    from chess_trainer.evaluate import (
        sampled_policy,
        value_reranked_policy,
    )
    from chess_trainer.fireworks_io import (
        FireworksSamplingClient,
        resolve_model_for_path,
    )
    from chess_trainer.run_status import RunStatus, env_int

    games = env_int("HYBRID_BENCH_GAMES", 20)
    skill = env_int("HYBRID_SKILL", 0)
    run_id = os.environ.get("RUN_ID", RUN_ID_DEFAULT)

    value_pointer = _resolve_value_pointer()
    value_client = FireworksSamplingClient(
        model=resolve_model_for_path(value_pointer)
    )

    # The engine under test: the registry default (what the app ships).
    engine_pointer = _resolve_engine_pointer()
    sampling_client = FireworksSamplingClient(
        model=resolve_model_for_path(engine_pointer)
    )
    tokenizer = sampling_client.get_tokenizer()

    n = CONFIG.eval_sampled_samples
    t = CONFIG.eval_sampled_temperature
    print(f"Engine checkpoint: {engine_pointer}")
    print(f"Value checkpoint : {value_pointer}")
    print(f"Policy class     : {POLICY_CLASS}")
    print(f"Baseline class   : {BASELINE_CLASS}")
    print(f"Sampling budget  : best-of-{n} legal @ T={t} (both arms)")
    print(
        "NOTE: only LLM-emitted moves are on the ballot; the forfeit rule is "
        "identical to majority vote, so completion here IS an honest legality "
        "signal (unlike value-argmax)."
    )

    rs = RunStatus(
        run=run_id,
        kind="bench",
        phase="init",
        policy_class=POLICY_CLASS,
        value_ckpt=value_pointer,
        sampler_path=engine_pointer,
    )
    try:
        with sf.open_engine() as engine:
            # Arm 1: the plain majority-vote baseline.
            rs.update(phase="baseline_sampled", force=True)
            baseline = run_completion_benchmark(
                sampling_client, tokenizer, engine, CONFIG, games,
                skill_level=skill,
                policy=sampled_policy(sampling_client, tokenizer, CONFIG),
                max_plies=CONFIG.completion_max_plies,
            )
            print_report(baseline, skill, policy_label=BASELINE_CLASS)

            # Arm 2: the value-reranked hybrid, same budget, same engine.
            rs.update(phase="hybrid_rerank", force=True)
            hybrid_pol = value_reranked_policy(
                sampling_client, tokenizer, CONFIG, value_client
            )
            hybrid = run_completion_benchmark(
                sampling_client, tokenizer, engine, CONFIG, games,
                skill_level=skill,
                policy=hybrid_pol,
                max_plies=CONFIG.completion_max_plies,
            )
            print_report(hybrid, skill, policy_label=POLICY_CLASS)

        stats = hybrid_pol.stats
        moves = stats["moves"] or 1
        print(f"\n== Value re-ranking stats ({POLICY_CLASS}) ==")
        print(f"  moves played      : {stats['moves']}")
        print(
            f"  value picked      : {stats['value_picks']} "
            f"({stats['value_picks'] / moves:.0%})"
        )
        print(f"  vote fallbacks    : {stats['vote_fallbacks']}")
        cand = stats["candidates"] or 1
        print(
            f"  candidates scored : {stats['scored']}/{stats['candidates']} "
            f"({stats['scored'] / cand:.0%})"
        )

        b, h = baseline.as_metrics(), hybrid.as_metrics()
        print(f"\n== Hybrid vs baseline (skill {skill}, {games} games/arm) ==")
        print(f"  baseline (vote) : {b}")
        print(f"  hybrid (value)  : {h}")
        delta = h["match_score"] - b["match_score"]
        print(f"  match-score delta (hybrid - baseline): {delta:+.4f}")

        rs.record_bench(
            step=0,
            greedy=None,
            sampled=b,
            source="hybrid_benchmark",
            policy_class=POLICY_CLASS,
            baseline_policy_class=BASELINE_CLASS,
            hybrid=h,
            rerank_stats=dict(stats),
            skill=skill,
            value_ckpt=value_pointer,
            sampler_path=engine_pointer,
        )
        rs.finish(
            note=f"{POLICY_CLASS}: hybrid={h} baseline={b} delta={delta:+.4f}"
        )
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    print("\nBench row appended (policy_class tagged) -- see "
          f"chess-trainer/artifacts/runs/{run_id}.bench.jsonl")


if __name__ == "__main__":
    main()
