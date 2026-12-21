"""
lane_dryrun -- a tiny two-arm campaign that proves the parallel path
====================================================================

Task #465, step 6. Parallel arm training is only trustworthy if the whole
path -- fan-out, adoption, reboot-resume, and the arms' *numbers* -- behaves
under real processes rather than in a unit test with injected fakes. This runs
a deliberately tiny two-arm campaign three ways and writes one report:

  serial     two arms at TRAIN_LANES=1  (the control)
  parallel   the same two arms at TRAIN_LANES=2
  resume     parallel again, meant to be KILLED mid-flight and re-run

and answers, from the recorded evidence:

  1. is parallel wall-clock clearly under serial?
  2. after a mid-flight kill, does the restart resume BOTH arms (and adopt any
     arm that already finished) instead of retraining from zero?
  3. was any arm trained twice?
  4. do the parallel arms' numbers match the serial control within noise --
     i.e. is contention quietly distorting results?

Everything is namespaced into a scratch ``DATA_DIR`` so the dry run never
touches the real registry, the real run docs, or the real datasets. The
"corpus" is synthetic (random legal moves): this exercises plumbing and
timing, and a model trained on it is thrown away.

Usage (each phase is its own command; the kill happens between them)::

    PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase serial
    PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase parallel
    PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase resume   # kill me
    PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase resume   # resumes
    PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --report

Env:
  DRY_STEPS   optimizer steps per arm     (default 8)
  DRY_ROWS    synthetic rows per arm      (default 320)
  DRY_BATCH   examples per step           (default 32)
"""

from __future__ import annotations

import json
import os
import random
import sys
import time

import chess

from chess_trainer import chess_core, run_status, train_lanes
from chess_trainer.pointer_file import update_json_atomic, write_json_atomic
from chess_trainer.train_lanes import TrainJob

DRY_DIR = "chess-trainer/artifacts/lane_dryrun"
REPORT = os.path.join(DRY_DIR, "report.json")
LAUNCH_LOG = os.path.join(DRY_DIR, "launches.jsonl")
ARMS = ("a", "b")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw and raw.strip() else default


# --------------------------------------------------------------------------- #
# Scratch environment + synthetic corpus
# --------------------------------------------------------------------------- #
def _isolate() -> None:
    """Point every shared file at the scratch dir, for us AND for children."""
    os.makedirs(os.path.join(DRY_DIR, "runs"), exist_ok=True)
    os.environ["DATA_DIR"] = DRY_DIR
    os.environ["RUN_STATUS_DIR"] = os.path.join(DRY_DIR, "runs")


def _dataset(arm: str, rows: int) -> str:
    """A tiny synthetic (prompt -> legal move) corpus, deterministic per arm."""
    path = os.path.join(DRY_DIR, f"arm_{arm}.jsonl")
    if os.path.exists(path) and sum(1 for _ in open(path)) >= rows:
        return path
    rng = random.Random(hash(arm) & 0xFFFF)
    out = []
    board = chess.Board()
    while len(out) < rows:
        if board.is_game_over() or len(board.move_stack) > 40:
            board = chess.Board()
            continue
        move = rng.choice(list(board.legal_moves))
        out.append({"prompt": chess_core.render_prompt(board),
                    "completion": chess_core.render_completion(move),
                    "best_move": move.uci(), "fen": board.fen()})
        board.push(move)
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  dryrun: wrote {len(out)} synthetic rows -> {path}")
    return path


def _jobs(phase: str) -> list[TrainJob]:
    steps = _env_int("DRY_STEPS", 8)
    rows = _env_int("DRY_ROWS", 320)
    batch = _env_int("DRY_BATCH", 32)
    return [
        TrainJob(
            arm=arm,
            prefix=f"dry_{phase}_{arm}_",
            steps=steps,
            dataset_path=_dataset(arm, rows),
            status_path=os.path.join(DRY_DIR, f"{phase}_{arm}_status.json"),
            run_id=f"dry_{phase}_{arm}",
            campaign=f"dry_{phase}",
            env=(("SFT_BATCH_SIZE", str(batch)),
                 # Checkpoint often, so a mid-flight kill leaves something to
                 # resume from -- the whole point of the resume phase.
                 ("SFT_CHECKPOINT_EVERY", "2")),
            label=f"dry_{phase}:{arm}",
        )
        for arm in ARMS
    ]


# --------------------------------------------------------------------------- #
# Launch accounting (how "no duplicate work" is actually checked)
# --------------------------------------------------------------------------- #
def _counting_launch(job: TrainJob):
    with open(LAUNCH_LOG, "a") as f:
        f.write(json.dumps({"ts": time.time(), "run_id": job.run_id,
                            "arm": job.arm, "pid": os.getpid()}) + "\n")
    return train_lanes._launch(job)


def _launches(run_id: str) -> int:
    if not os.path.exists(LAUNCH_LOG):
        return 0
    return sum(1 for line in open(LAUNCH_LOG)
               if json.loads(line).get("run_id") == run_id)


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #
def _arm_numbers(job: TrainJob) -> dict:
    """What this arm actually produced, from its own run doc."""
    doc = run_status.load_run(job.run_id) or {}
    m = doc.get("metrics") or {}
    return {"step": doc.get("step"), "loss": m.get("loss"),
            "examples_per_hour": m.get("examples_per_hour"),
            "launches": _launches(job.run_id)}


def _attempt(phase: str, patch: dict, new: bool = False) -> None:
    """Append (or update) this phase's attempt log.

    Written BEFORE the work starts, so an attempt that gets killed mid-flight
    leaves a record with no ``finished`` -- that is the evidence the resume
    check reads.
    """
    def mutate(doc: dict) -> dict:
        att = list((doc.get("attempts") or {}).get(phase) or [])
        if new or not att:
            att.append(patch)
        else:
            att[-1] = {**att[-1], **patch}
        return {**doc, "attempts": {**(doc.get("attempts") or {}), phase: att}}
    update_json_atomic(REPORT, mutate)


def _partial_step(job: TrainJob) -> int:
    """Steps an unfinished arm already has on disk (its resume point)."""
    from chess_trainer.pointer_file import read_json_lenient
    st = read_json_lenient(job.status_path) if os.path.exists(job.status_path) else {}
    return 0 if st.get("done") else int(st.get("step") or 0)


def run_phase(phase: str, lanes: int) -> dict:
    jobs = _jobs(phase)
    adopted_before = {j.arm: bool(train_lanes.adopt(j)) for j in jobs}
    resumed_from = {j.arm: _partial_step(j) for j in jobs}
    print(f"\n=== dry-run phase {phase!r} at {lanes} lane(s) ===")
    print(f"    already finished before this attempt: "
          f"{[a for a, v in adopted_before.items() if v] or 'none'}")
    t0 = time.time()
    _attempt(phase, {"started_ts": t0, "adopted_before": adopted_before,
                     "lanes": lanes}, new=True)
    out = train_lanes.run_trainings(jobs, lanes=lanes, launch=_counting_launch)
    secs = time.time() - t0
    rec = {
        "phase": phase, "lanes": lanes,
        "wall_secs": round(secs, 1),
        "adopted_before": adopted_before,
        "resumed_from": resumed_from,
        "arms": {j.arm: {**_arm_numbers(j),
                         "checkpoint_id": out[j.arm].get("checkpoint_id")}
                 for j in jobs},
        "finished_ts": time.time(),
    }
    update_json_atomic(REPORT, lambda d: {**d, phase: rec})
    _attempt(phase, {"finished": True, "wall_secs": rec["wall_secs"]})
    print(f"    phase {phase}: {rec['wall_secs']}s "
          f"({ {a: v['launches'] for a, v in rec['arms'].items()} } launches/arm)")
    return rec


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def _close(x, y, tol: float) -> bool:
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return False
    return abs(x - y) <= tol * max(1e-9, abs(y))


def report() -> dict:
    from chess_trainer.pointer_file import read_json_lenient
    doc = read_json_lenient(REPORT)
    ser, par, res = doc.get("serial"), doc.get("parallel"), doc.get("resume")
    checks: list[dict] = []

    if ser and par:
        speedup = ser["wall_secs"] / max(1e-9, par["wall_secs"])
        checks.append({
            "check": "parallel wall-clock clearly under serial",
            "detail": f"{ser['wall_secs']}s serial vs {par['wall_secs']}s "
                      f"parallel = {speedup:.2f}x",
            "ok": speedup >= 1.25,
        })
        # Contention must not distort the arms' numbers. Loss is the thing a
        # campaign compares its arms on, so that is what gets checked.
        for arm in ARMS:
            s, p = ser["arms"][arm], par["arms"][arm]
            checks.append({
                "check": f"arm {arm} loss matches the serial control",
                "detail": f"serial {s['loss']} vs parallel {p['loss']}",
                "ok": _close(p["loss"], s["loss"], 0.05),
            })
        checks.append({
            "check": "no arm was trained twice in the parallel phase",
            "detail": str({a: v["launches"] for a, v in par["arms"].items()}),
            "ok": all(v["launches"] <= 1 for v in par["arms"].values()),
        })

    if res:
        attempts = (doc.get("attempts") or {}).get("resume") or []
        killed = [a for a in attempts if not a.get("finished")]
        checks.append({
            "check": "an attempt really was killed mid-flight",
            "detail": f"{len(attempts)} attempt(s), {len(killed)} never "
                      "finished",
            "ok": bool(killed),
        })
        checks.append({
            "check": "after the kill, BOTH arms finish (not just the first)",
            "detail": "final steps "
                      + str({a: v["step"] for a, v in res["arms"].items()}),
            "ok": all(v["step"] for v in res["arms"].values()),
        })
        checks.append({
            "check": "the restart resumed/adopted instead of retraining "
                     "from zero",
            "detail": "resume-phase launches per arm "
                      + str({a: v["launches"] for a, v in res["arms"].items()})
                      + "; resumed from step "
                      + str(res.get("resumed_from"))
                      + "; adopted on the final attempt: "
                      + str(res.get("adopted_before")),
            # <=2 launches: one before the kill, at most one after (and an arm
            # that had already finished must be adopted with none). At least
            # one arm must have picked up mid-corpus, or nothing was resumed.
            "ok": (all(v["launches"] <= 2 for v in res["arms"].values())
                   and any((res.get("resumed_from") or {}).get(a)
                           for a in ARMS)),
        })

    out = {"checks": checks,
           "ok": bool(checks) and all(c["ok"] for c in checks)}
    update_json_atomic(REPORT, lambda d: {**d, "verdict": out})
    # The scratch dir is gitignored, so keep the evidence somewhere durable.
    research = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "docs", "research", "lane_dryrun.json"))
    write_json_atomic(research, {
        "task": 465,
        "phases": {k: doc[k] for k in ("serial", "parallel", "resume")
                   if k in doc},
        "attempts": doc.get("attempts"),
        "verdict": out,
    })
    print(f"[dryrun] wrote {research}")
    print("\n" + "=" * 78)
    print("DRY-RUN REPORT")
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['check']}")
        print(f"         {c['detail']}")
    print(f"  OVERALL: {'PASS' if out['ok'] else 'FAIL'}")
    print("=" * 78)
    return out


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    _isolate()
    if not os.path.exists(REPORT):
        write_json_atomic(REPORT, {})
    if "--report" in argv:
        report()
        return
    if "--reset" in argv:
        import shutil
        shutil.rmtree(DRY_DIR, ignore_errors=True)
        _isolate()
        write_json_atomic(REPORT, {})
        print(f"  dryrun: cleared {DRY_DIR}")
        return
    phase = "parallel"
    if "--phase" in argv:
        phase = argv[argv.index("--phase") + 1]
    lanes = 1 if phase == "serial" else train_lanes.lane_count()
    run_phase(phase, lanes)


if __name__ == "__main__":
    main()
