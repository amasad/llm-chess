"""
value_benchmark -- the harness-assisted lane's SEPARATE scoreboard
===================================================================

Benchmarks the **value-argmax** policy (action-value distillation, arXiv
2402.04494) and prints/records it side by side with the shipped policy -- but
always as a distinct **policy class**:

* The shipped greedy/sampled policies measure whether the *LLM* can emit legal
  moves. That is this project's honest headline number.
* The value-argmax policy is *harness-assisted*: the rules engine enumerates
  legal candidates and the model only scores them, so every game completes
  legally **by construction**. Its completion rate says nothing about raw
  legality and must never be merged into the greedy/sampled numbers.

Every bench row this module appends carries ``policy_class`` so downstream
readers (status CLI, reports, walkthrough) can't accidentally mix the classes.

What it measures (>=20 games by default)
----------------------------------------
* full games vs Stockfish skill 0 under value-argmax: match score, game
  length, scored-candidate rate (how often the model actually ranked the
  moves vs the harness falling back);
* a Stockfish ladder (``VALUE_LADDER_SKILLS``, default "0,1,2");
* greedy cp-loss over sampled positions for move quality;
* the shipped policy's most recent bench point (from the default checkpoint's
  bench history) quoted alongside for comparison -- replayed fresh only if
  ``SHIPPED_GAMES`` > 0 (needs the Tinker provider for tinker:// defaults).

Run via the arm-file-guarded workflow::

    touch chess-trainer/artifacts/.arm-value-bench
    # restart the "Value Bench" workflow

or standalone::

    VALUE_BENCH_GAMES=20 PYTHONPATH=chess-trainer \
        python -u -m chess_trainer.value_benchmark --force
"""

from __future__ import annotations

import os
import sys

# The value lane's pointers live under the value_ prefix (see
# fireworks_value_sft); must be set before chess_trainer.checkpoints imports.
os.environ.setdefault("CKPT_PREFIX", "value_")

POLICY_CLASS = "value-argmax (harness-assisted)"
RUN_ID_DEFAULT = "value_bench"

_ARTIFACTS = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts")
)
_ARM_FILE = os.path.join(_ARTIFACTS, ".arm-value-bench")


def _resolve_value_pointer() -> str:
    """The fireworks:// pointer of the value checkpoint to benchmark.

    ``VALUE_CKPT`` env wins; otherwise the value lane's sampler pointer
    (``value_sft_sampler``). Loud failure when neither exists -- benchmarking
    the base model as if it were the value model would be a silent lie."""
    from chess_trainer import checkpoints

    path = os.environ.get("VALUE_CKPT") or checkpoints.load_pointer(
        checkpoints.SFT_SAMPLER
    )
    if not path or not path.startswith("fireworks://"):
        raise RuntimeError(
            "No value checkpoint found: set VALUE_CKPT=fireworks://... or run "
            "the Fireworks Value SFT lane first (pointer key "
            f"'{checkpoints.SFT_SAMPLER}')."
        )
    return path


def _measure_policy_cp_loss(policy, engine, positions, config) -> tuple[float, int]:
    """Average centipawn loss of the moves ``policy`` actually plays.

    Same grading as :func:`evaluate.measure_move_quality` (loss vs Stockfish's
    best at teacher depth), but over an arbitrary MovePolicy so the value-
    argmax harness is graded on the exact moves it would play."""
    from chess_trainer import stockfish_engine as sf

    losses: list[float] = []
    for pos in positions:
        board = pos.board
        pm = policy(board)
        if pm.move is None:
            continue
        best = sf.best_move(engine, board, depth=config.teacher_depth)
        b_best = board.copy(); b_best.push(best)
        b_played = board.copy(); b_played.push(pm.move)
        cp_best = -sf.evaluate_cp(engine, b_best, depth=config.teacher_depth)
        cp_played = -sf.evaluate_cp(engine, b_played, depth=config.teacher_depth)
        losses.append(max(0, cp_best - cp_played))
    return (
        (sum(losses) / len(losses)) if losses else float("nan"),
        len(losses),
    )


def _shipped_reference() -> dict | None:
    """The shipped policy's latest recorded bench numbers, for the side-by-side.

    Read from bench history rather than replayed: the shipped default runs on
    Tinker, and replaying 20+ games there just to re-print a known number
    would double this benchmark's cost. Returns ``None`` when no history
    mentions the default checkpoint."""
    from chess_trainer import checkpoints, run_status

    entry = checkpoints.get_default_checkpoint()
    if not entry:
        return None
    ref: dict = {
        "checkpoint_id": entry.get("id"),
        "label": entry.get("label"),
        "metrics": entry.get("metrics") or {},
    }
    # Latest bench row across all runs that includes a sampled (shipped) block.
    latest = None
    for doc in run_status.load_all(include_bench=True):
        for row in doc.get("bench", []):
            if row.get("sampled") and (
                latest is None or row.get("ts", "") > latest.get("ts", "")
            ):
                latest = row
    if latest:
        ref["latest_bench"] = {
            "run": latest.get("run"),
            "ts": latest.get("ts"),
            "greedy": latest.get("greedy"),
            "sampled": latest.get("sampled"),
        }
    return ref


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

    from chess_trainer import rl_env
    from chess_trainer import stockfish_engine as sf
    from chess_trainer.completion_benchmark import (
        print_report,
        run_completion_benchmark,
    )
    from chess_trainer.config import CONFIG
    from chess_trainer.evaluate import value_argmax_policy
    from chess_trainer.fireworks_io import (
        FireworksSamplingClient,
        resolve_model_for_path,
    )
    from chess_trainer.run_status import RunStatus, env_int

    games = env_int("VALUE_BENCH_GAMES", 20)
    cp_positions = env_int("VALUE_CP_POSITIONS", 30)
    skills = [
        int(s)
        for s in os.environ.get("VALUE_LADDER_SKILLS", "0,1,2").split(",")
        if s.strip() != ""
    ]
    run_id = os.environ.get("RUN_ID", RUN_ID_DEFAULT)

    pointer = _resolve_value_pointer()
    model = resolve_model_for_path(pointer)
    client = FireworksSamplingClient(model=model)
    print(f"Value checkpoint: {pointer}")
    print(f"Policy class    : {POLICY_CLASS}")
    print(
        "NOTE: legality is guaranteed by the harness (the rules engine "
        "enumerates candidates); completion here is NOT comparable to the raw "
        "greedy/sampled legality numbers."
    )

    rs = RunStatus(
        run=run_id,
        kind="bench",
        phase="init",
        policy_class=POLICY_CLASS,
        sampler_path=pointer,
    )
    try:
        policy = value_argmax_policy(client, CONFIG)
        with sf.open_engine() as engine:
            # 1) Ladder: full games at each skill rung (skill 0 first == the
            # headline >=20-game comparison rung).
            ladder_rows = {}
            for i, skill in enumerate(skills):
                n = games if i == 0 else max(6, games // 2)
                rs.update(phase=f"ladder_skill_{skill}", force=True)
                report = run_completion_benchmark(
                    client, None, engine, CONFIG, n,
                    skill_level=skill,
                    policy=policy,
                    max_plies=CONFIG.completion_max_plies,
                )
                print_report(
                    report, skill, policy_label=f"{POLICY_CLASS}"
                )
                ladder_rows[str(skill)] = report.as_metrics()

            # 2) Move quality: cp-loss of the argmax move on fresh positions.
            rs.update(phase="cp_loss", force=True)
            positions = rl_env.sample_positions(CONFIG, n=cp_positions)
            avg_cp_loss, cp_n = _measure_policy_cp_loss(
                policy, engine, positions, CONFIG
            )
            print(
                f"\n== Move quality ({POLICY_CLASS}) ==\n"
                f"  avg centipawn loss: {avg_cp_loss:.1f} over {cp_n} positions"
            )

        shipped = _shipped_reference()
        if shipped:
            print("\n== Shipped policy reference (RAW policy class -- separate!) ==")
            print(f"  default checkpoint: {shipped.get('label')}")
            lb = shipped.get("latest_bench")
            if lb:
                print(
                    f"  latest bench ({lb.get('run')} @ {lb.get('ts')}): "
                    f"greedy={lb.get('greedy')} sampled={lb.get('sampled')}"
                )

        headline = ladder_rows.get(str(skills[0]), {})
        rs.record_bench(
            step=0,
            sampled=None,
            greedy=None,
            source="value_benchmark",
            policy_class=POLICY_CLASS,
            value_argmax=headline,
            ladder=ladder_rows,
            avg_cp_loss=avg_cp_loss,
            cp_positions=cp_n,
            sampler_path=pointer,
            shipped_reference=shipped,
        )
        rs.finish(note=f"{POLICY_CLASS}: {headline}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise

    print("\nBench row appended (policy_class tagged) -- see "
          f"chess-trainer/artifacts/runs/{run_id}.bench.jsonl")


if __name__ == "__main__":
    main()
