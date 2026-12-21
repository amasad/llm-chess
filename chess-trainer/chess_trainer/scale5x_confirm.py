"""
scale5x_confirm.py -- screen the scale5x trajectory, then confirm properly
==========================================================================

The scale5x training run leaves two things behind: a trajectory of small live
benches (the Bench Watcher's 8+4-game points, each with the sampler it
exported) and a final-epoch checkpoint. Neither is a result yet.

* **The screen is not the verdict.** A live screen once read 62.5% where the
  confirmation read 46%. Trajectory points select candidates; they never make
  a claim.
* **The endpoint is usually not the best checkpoint.** The 30M run's final
  checkpoint benched 0.00 greedy match against 0.13 mid-trajectory.
* **Drift must not be mistaken for progress.** The champion is re-measured in
  the same window, on the same Stockfish and the same serving policy, as a
  control -- into its own result file, never into its registry entry, so the
  live site's published numbers cannot be overwritten.

Usage::

    # 1. look at the curve and the candidates it suggests (no benching)
    python -m chess_trainer.scale5x_confirm screen

    # 2. register the candidates and run the 50+50 confirmations in lanes
    python -m chess_trainer.scale5x_confirm confirm

    # 3. the champion control (separate, so it can share a spare workflow)
    python -m chess_trainer.scale5x_confirm control

Env:
  SCALE5X_CANDIDATES     3        how many trajectory candidates to confirm
  SCALE5X_MIN_STEP       2500     ignore points before this campaign step
  WIDE_BENCH_GAMES       50       confirmation games per policy
  BENCH_LANES            2        parallel confirmation lanes
  SCALE5X_BASELINE_ID    commscale5_sft-3e25da17
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from chess_trainer import bench_lanes, checkpoints, run_status

RUN_ID       = os.environ.get("RUN_ID", "scale5x_sft")
ART          = "chess-trainer/artifacts"
RESULTS_PATH = "chess-trainer/docs/research/scale5x_results.json"
CONFIRM_PATH = "chess-trainer/docs/research/scale5x_confirm.json"
CONTROL_PATH = "chess-trainer/docs/research/scale5x_champion_control.json"
BASELINE_ID  = os.environ.get("SCALE5X_BASELINE_ID", "commscale5_sft-3e25da17")
N_CANDIDATES = int(os.environ.get("SCALE5X_CANDIDATES", "3"))
MIN_STEP     = int(os.environ.get("SCALE5X_MIN_STEP", "2500"))
GAMES        = int(os.environ.get("WIDE_BENCH_GAMES", "50"))


def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def trajectory() -> list[dict]:
    """Bench Watcher points that carry an addressable sampler."""
    path = run_status.bench_log_path(RUN_ID)
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not row.get("sampler_path"):
                continue
            if row.get("source") == "resume_check":
                rows.append(row)
                continue
            step = row.get("step_after") or row.get("step") or 0
            if step < MIN_STEP:
                continue
            rows.append(row)
    return rows


def _score(row: dict) -> float:
    """Screening score.

    BENCH_VS_ELO.md: only ``match_score`` (itself a W/D/L score) predicts Elo,
    so the screen ranks on match, greedy first (the axis the scale lane is
    trying to move) with sampled as the tie-break. Completion is printed but
    not ranked on -- it is confounded by how long the model survives.
    """
    g = (row.get("greedy") or {}).get("match_score") or 0.0
    s = (row.get("sampled") or {}).get("match_score") or 0.0
    return g + 0.25 * s


def screen(verbose: bool = True) -> list[dict]:
    rows = trajectory()
    if verbose:
        print(f"Trajectory for {RUN_ID}: {len(rows)} points "
              f"({run_status.bench_log_path(RUN_ID)})")
        print(f"{'step':>8} {'g.match':>8} {'g.compl':>8} {'s.match':>8} "
              f"{'s.compl':>8}  source")
        for r in rows:
            g, s = r.get("greedy") or {}, r.get("sampled") or {}
            step = r.get("step_after") or r.get("step") or 0
            print(f"{step:>8,} {g.get('match_score', 0):>8.2f} "
                  f"{g.get('completion_rate', 0):>8.0%} "
                  f"{s.get('match_score', 0):>8.2f} "
                  f"{s.get('completion_rate', 0):>8.0%}  {r.get('source', '')}")
    cands = sorted(
        (r for r in rows if r.get("source") != "resume_check"),
        key=_score, reverse=True,
    )[:N_CANDIDATES]
    if verbose:
        print(f"\nTop {len(cands)} candidates by screening score "
              "(SELECTION SIGNAL ONLY -- a screen has read 62.5% where the "
              "confirmation read 46%):")
        for r in cands:
            print(f"  step {r.get('step_after') or r.get('step'):,}  "
                  f"score {_score(r):.3f}  {r['sampler_path']}")
    return cands


def _register(row: dict) -> str:
    step = row.get("step_after") or row.get("step") or 0
    return checkpoints.register_checkpoint_once(
        "sft",
        row["sampler_path"],
        label=f"scale5x trajectory candidate @ step {step:,} "
              f"(screen: greedy match "
              f"{(row.get('greedy') or {}).get('match_score', 0):.2f})",
        metrics={"scale5x": {"role": "trajectory_candidate",
                             "campaign_step": step,
                             "screen": {"greedy": row.get("greedy"),
                                        "sampled": row.get("sampled")}}},
        modes=["terse", "cot"],
    )


def confirm() -> dict:
    cands = screen()
    jobs: list[bench_lanes.BenchJob] = []
    seen: set[str] = set()
    entries: list[dict] = []

    for row in cands:
        ckpt_id = _register(row)
        if ckpt_id in seen:
            continue
        seen.add(ckpt_id)
        step = row.get("step_after") or row.get("step") or 0
        entries.append({"checkpoint_id": ckpt_id, "role": "candidate",
                        "campaign_step": step, "screen": {
                            "greedy": row.get("greedy"),
                            "sampled": row.get("sampled")}})
        jobs.append(bench_lanes.BenchJob(
            ckpt_id, row["sampler_path"], key="wide_bench", games=GAMES,
            label=f"scale5x:step{step}", campaign="scale5x_confirm"))

    results = _read_json(RESULTS_PATH) or {}
    final_id = results.get("final_checkpoint_id")
    if final_id and final_id not in seen:
        entry = checkpoints.get_checkpoint(final_id) or {}
        sampler = entry.get("sampler_path")
        if sampler:
            seen.add(final_id)
            entries.append({"checkpoint_id": final_id, "role": "final_epoch"})
            jobs.append(bench_lanes.BenchJob(
                final_id, sampler, key="wide_bench", games=GAMES,
                label="scale5x:final", campaign="scale5x_confirm"))

    if not jobs:
        raise SystemExit(
            "No candidates to confirm: the trajectory has no bench points with "
            "a sampler yet (is the Bench Watcher running?) and no final "
            f"checkpoint is recorded in {RESULTS_PATH}."
        )
    print(f"\nConfirming {len(jobs)} checkpoints at {GAMES}+{GAMES} games "
          f"across {bench_lanes.lane_count()} lanes ...")
    scored = bench_lanes.run_benches(jobs)

    for e in entries:
        e["wide_bench"] = scored.get((e["checkpoint_id"], "wide_bench"))
    doc = {
        "run": RUN_ID,
        "games": GAMES,
        "baseline_id": BASELINE_ID,
        "baseline_registry_wide_bench": (
            (checkpoints.get_checkpoint(BASELINE_ID) or {})
            .get("metrics", {}).get("wide_bench")),
        "champion_control": _read_json(CONTROL_PATH),
        "candidates": entries,
        "note": ("Screen numbers are selection signal only; the 50+50 bench is "
                 "the candidate screen and the Elo ladder is the verdict "
                 "(BENCH_VS_ELO.md)."),
    }
    _write_json(CONFIRM_PATH, doc)
    _print_table(doc)
    return doc


def control() -> dict:
    """Re-measure the champion NOW, into its own file.

    Run without ``WIDE_BENCH_CHECKPOINT_ID`` on purpose: the champion's
    registry entry carries the rating the live site publishes, and a control
    measurement must not overwrite it. Only one ad-hoc bench may run at a time
    (they share the ``adhoc`` resume cache).
    """
    if os.path.exists(CONTROL_PATH):
        print(f"Champion control already measured -> {CONTROL_PATH}")
        return _read_json(CONTROL_PATH) or {}
    entry = checkpoints.get_checkpoint(BASELINE_ID)
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(f"No sampler_path on {BASELINE_ID}.")
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.pop("WIDE_BENCH_CHECKPOINT_ID", None)
    env.update({
        "WIDE_BENCH_SAMPLER": entry["sampler_path"],
        "WIDE_BENCH_GAMES": str(GAMES),
        "WIDE_BENCH_RESULT_PATH": CONTROL_PATH,
        "RUN_ID": f"scale5x_control_{BASELINE_ID}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"champion control bench exited with {proc.returncode}")
    doc = _read_json(CONTROL_PATH) or {}
    print(f"Champion control -> {CONTROL_PATH}")
    return doc


def _print_table(doc: dict) -> None:
    def cell(wb, half, k, fmt="{:.2f}"):
        v = ((wb or {}).get(half) or {}).get(k)
        try:
            return fmt.format(v)
        except (TypeError, ValueError):
            return "n/a"

    rows = []
    base = doc.get("champion_control") or doc.get("baseline_registry_wide_bench")
    if base:
        src = "control (fresh)" if doc.get("champion_control") else "registry"
        rows.append((f"champion {BASELINE_ID} [{src}]", base))
    for e in doc["candidates"]:
        tag = e["role"] + (f" @{e['campaign_step']:,}" if e.get("campaign_step")
                           else "")
        rows.append((f"{e['checkpoint_id']} ({tag})", e.get("wide_bench")))
    print(f"\n{'checkpoint':<58} {'g.match':>8} {'g.compl':>8} "
          f"{'s.match':>8} {'s.compl':>8} {'s.blund':>8}")
    for name, wb in rows:
        print(f"{name:<58} {cell(wb, 'greedy', 'match_score'):>8} "
              f"{cell(wb, 'greedy', 'completion_rate', '{:.0%}'):>8} "
              f"{cell(wb, 'sampled', 'match_score'):>8} "
              f"{cell(wb, 'sampled', 'completion_rate', '{:.0%}'):>8} "
              f"{cell(wb, 'sampled', 'blunder_rate', '{:.0%}'):>8}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "screen"
    if cmd == "screen":
        screen()
    elif cmd == "confirm":
        confirm()
    elif cmd == "control":
        control()
    else:
        raise SystemExit(f"unknown command {cmd!r} (screen|confirm|control)")
