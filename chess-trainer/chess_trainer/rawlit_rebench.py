"""
rawlit_rebench.py -- task #547 wider re-bench of the rawlit endpoint arms
=========================================================================

One-shot 300-game/arm confirmation bench of the two BANKED checkpoints from
the rawlit campaign (task #522) -- inference only, no training. The decision
rule is pre-registered in ``docs/research/RAWLIT_PREREG.md`` ("Wider re-bench
pre-registration (task #547)"); read that first, it is fixed BEFORE this ran.

- Re-benches ``control`` + ``treat`` on the standard sampled+greedy wide
  bench at REBENCH_GAMES (default 300) via the shared bench lanes (game
  caches make partial runs resumable across reboots).
- Argmax benches are NOT rerun (pre-registered): the banked 50-game
  always-score results are adopted from the registry for the guards.
- Publishes: a ``rebench`` block in ``rawlit_results.json`` and an appended
  section in ``RAWLIT_VERDICT.md`` through the shared verdict-table guard.
  The original machine-decision and owner-decision blocks are preserved.

Launch (never by hand -- workflow only)::

    touch chess-trainer/artifacts/.arm-rawlit-rebench
    # then restart the "Rawlit Rebench" workflow
"""

from __future__ import annotations

import json
import os
import time

from chess_trainer import ab_stats
from chess_trainer import bench_lanes
from chess_trainer import checkpoints
from chess_trainer import pointer_file
from chess_trainer import verdict_fallback
from chess_trainer import verdict_tables
from chess_trainer.run_status import RunStatus

# The campaign module owns decide()/guards/RULE; importing it also sets the
# rawlit env defaults, which is harmless for an inference-only driver.
from chess_trainer import rawlit_run as rl

ART = "chess-trainer/artifacts"
DOC_PATH = f"{ART}/rawlit_rebench.json"
RESULTS_PATH = rl.RESULTS_PATH
VERDICT_PATH = rl.VERDICT_PATH
GAMES = int(os.environ.get("REBENCH_GAMES", "300"))
RUN_ID = "rawlit_rebench"


def _load_arms() -> dict:
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    arms = results.get("arms") or {}
    out = {}
    for arm in (rl.CONTROL, rl.TREAT):
        rec = arms.get(arm) or {}
        ckpt, sampler = rec.get("checkpoint_id"), rec.get("sampler_path")
        if not ckpt or not sampler:
            raise SystemExit(f"arm {arm}: checkpoint_id/sampler_path missing "
                             f"from {RESULTS_PATH}; refusing to guess")
        if not checkpoints.get_checkpoint(ckpt):
            raise SystemExit(f"arm {arm}: {ckpt} not in the checkpoint "
                             "registry -- banked checkpoint required")
        out[arm] = {"checkpoint_id": ckpt, "sampler_path": sampler}
    return out


def _adopt_argmax(arms_out: dict) -> None:
    """Pre-registered: carry the banked 50-game argmax benches unchanged."""
    for arm, rec in arms_out.items():
        entry = checkpoints.get_checkpoint(rec["checkpoint_id"]) or {}
        got = (entry.get("metrics") or {}).get("wide_bench_argmax")
        if not got:
            raise SystemExit(f"arm {arm}: banked wide_bench_argmax missing "
                             "from the registry -- the guards need it")
        rec["wide_bench_argmax"] = got


def main() -> int:
    thr = ab_stats.cross_arm_threshold(GAMES)
    arms_out = _load_arms()
    _adopt_argmax(arms_out)
    rs = RunStatus(RUN_ID, kind="bench", total_steps=2 * GAMES)
    pointer_file.write_json_atomic(DOC_PATH, {
        "state": "in_progress", "task": 547, "games": GAMES,
        "threshold": round(thr, 4),
        "arms": {a: r["checkpoint_id"] for a, r in arms_out.items()},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        rs.update(phase="bench", force=True)
        jobs = [bench_lanes.BenchJob(
                    checkpoint_id=r["checkpoint_id"],
                    sampler_path=r["sampler_path"],
                    key="wide_bench", games=GAMES,
                    label=f"{arm}:wide_bench_{GAMES}", campaign="rawlit_rebench")
                for arm, r in arms_out.items()]
        results = bench_lanes.run_benches(jobs, rs=rs)
        for arm, rec in arms_out.items():
            got = results.get((rec["checkpoint_id"], "wide_bench"))
            if got is None:
                got = ((checkpoints.get_checkpoint(rec["checkpoint_id"]) or {})
                       .get("metrics") or {}).get("wide_bench")
            if not got or got.get("games", 0) < GAMES:
                raise SystemExit(f"wide_bench@{GAMES} missing for {arm}")
            rec["wide_bench"] = got

        rs.update(phase="verdict", force=True)
        ratings = {a: r for a in arms_out
                   if (r := verdict_fallback.registry_elo(
                       arms_out[a]["checkpoint_id"])) is not None}
        decision = rl.decide(arms_out, thr, ratings)
        gain = decision["gain_sampled_completion"]
        if decision["verdict"] == "OPEN":
            call = "CORROBORATED"
        elif gain is not None and gain <= -thr:
            call = "OVERTURNED (harm)"
        else:
            call = "NOT CORROBORATED"
        _publish(arms_out, decision, thr, call)
        pointer_file.write_json_atomic(DOC_PATH, {
            "state": "done", "task": 547, "games": GAMES,
            "threshold": round(thr, 4), "call": call,
            "gain_sampled_completion": gain,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        rs.finish(note=f"rebench {call}: gain {gain:+.3f} vs ±{thr:.4f}")
        print(f"[rebench] {call}: gain {gain:+.3f} vs ±{thr:.4f}")
        return 0
    except BaseException as e:  # noqa: BLE001
        rs.fail(str(e))
        raise


def _publish(arms_out: dict, decision: dict, thr: float, call: str) -> None:
    # results doc: add a rebench block, leave the original decision untouched
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    results["rebench"] = rl._sanitize({
        "task": 547, "games": GAMES, "threshold": round(thr, 4),
        "prereg": "RAWLIT_PREREG.md: 'Wider re-bench pre-registration "
                  "(task #547)'",
        "call": call,
        "decision": decision,
        "arms": {a: {"checkpoint_id": r["checkpoint_id"],
                     "wide_bench": r.get("wide_bench"),
                     "wide_bench_argmax_adopted": r.get("wide_bench_argmax")}
                 for a, r in arms_out.items()},
    })
    pointer_file.write_json_atomic(RESULTS_PATH, rl._sanitize(results))

    def wb(field, split="sampled"):
        return lambda a: ((a.get("wide_bench") or {}).get(split) or {}).get(field)

    gain = decision["gain_sampled_completion"]
    lines = [
        "",
        f"## Wider re-bench (task #547, {GAMES} games/arm, 2026-08-09)",
        "",
        f"**{call}** -- sampled completion delta {gain:+.3f} vs the "
        f"pre-registered ±{thr:.4f} band (RAWLIT_PREREG.md, task #547 "
        "section; one-shot, inference only, argmax guards carried over "
        "from the banked 50-game benches).",
        "",
        f"| metric | control | treat | delta |",
        "|---|---|---|---|",
        rl._bench_row(arms_out, f"sampled completion (PRIMARY, {GAMES}g)",
                      wb("completion_rate")),
        rl._bench_row(arms_out, "sampled match", wb("match_score")),
        rl._bench_row(arms_out, "greedy completion",
                      wb("completion_rate", "greedy")),
        rl._bench_row(arms_out, "greedy match", wb("match_score", "greedy")),
        rl._bench_row(arms_out, "sampled blunder rate", wb("blunder_rate")),
        rl._bench_row(arms_out, "sampled severe blunders",
                      wb("severe_blunder_rate")),
        "",
        "Notes: " + "; ".join(decision.get("notes") or ["none"]) + ".",
        "",
        "The machine-decision and owner-decision blocks above are preserved "
        "unchanged; full numbers in `rawlit_results.json.rebench`.",
        "",
    ]
    verdict_tables.append(VERDICT_PATH, "\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
