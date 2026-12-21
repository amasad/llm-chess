"""Ladder A/B: the repetition-averse draw guard vs the shipped guards (#542).

Same checkpoint, same rungs, same games per rung, same opponent calibration --
the only difference between the arms is the draw guard's *winning test*:

* ``guards``  -- the policy shipped between tasks #386 and #542 (material +4,
  confine, mate);
* ``repdraw`` -- #542's extension: also refuse claimable draws when at least
  a pawn up ("ahead on material") or holding a won passed-pawn race.

The replayed Lichess audit (``docs/research/DRAW_GUARD_REPLAY.json``) shows
the extended test fires in 4/4 of the >= +300cp repetition draws the old test
missed -- but the finishing-guards lesson stands: a serving filter that
changes which moves are reachable once won the bench and lost 78 Elo, so
nothing ships without the ladder. This driver rates both arms concurrently
through :mod:`elo_lanes` and writes the verdict report; neither arm annotates
the registry (annotation would replace the pinned default's production
rating).

Run (arm-file guarded, via the "Elo Ladder" workflow)::

    echo 'go' > chess-trainer/artifacts/.arm-guard-ab   # then restart the workflow

Env:
  GUARD_AB_CHECKPOINT   registry id to rate (default: the pinned default)
  GUARD_AB_LEVELS       rung spec           (default: 1320,1500,1700,1900)
  GUARD_AB_GAMES        games per rung/arm  (default: 40)
  GUARD_AB_ARMS         comma list of GUARD_ARMS names (default: guards,repdraw)
"""

from __future__ import annotations

import os

from chess_trainer import checkpoints, elo_lanes
from chess_trainer.evaluate import GUARD_ARMS
from chess_trainer.pointer_file import write_json_atomic

RESEARCH = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research"))
REPORT_PATH = os.path.join(RESEARCH, "guard_ab_results.json")

DEFAULT_LEVELS = "1320,1500,1700,1900"
DEFAULT_GAMES = 40
DEFAULT_ARMS = "guards,repdraw"


def _arm_env(arm: str) -> dict[str, str]:
    """Every guard flag, pinned (an arm must never inherit a stray env var
    from the launching shell). ``ELO_GUARD_ARM`` is set so the child ladder
    applies the same pins itself."""
    if arm not in GUARD_ARMS:
        raise SystemExit(f"unknown guard arm {arm!r}; pick from {sorted(GUARD_ARMS)}")
    return {**GUARD_ARMS[arm], "ELO_GUARD_ARM": arm}


def _policy_label(arm: str) -> str:
    """The shipped-policy label this arm will record under.

    Computed with the arm's flags applied, because the label keys the rung
    cache -- two arms with one label would silently share cached rungs and
    the A/B would compare an arm to itself."""
    from chess_trainer.elo_ladder import _shipped_policy_label

    env = _arm_env(arm)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return _shipped_policy_label()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def arm_job(arm: str, *, sampler_path: str, levels: str, games: int,
            run_id: str) -> elo_lanes.EloJob:
    """One guard arm as a lane job (no ``checkpoint_id``: never annotate)."""
    return elo_lanes.EloJob(
        sampler_path=sampler_path, run_id=run_id, levels=levels, games=games,
        policy=_policy_label(arm), label=arm, campaign="guard_ab",
        env=tuple(_arm_env(arm).items()),
    )


def compare(arms: dict[str, dict], *, base: str, treat: str) -> dict:
    """Elo delta between the shipped arm and the treatment arm."""
    a_rec, b_rec = arms.get(base), arms.get(treat)
    out: dict = {"arms": arms}
    if not (a_rec and b_rec):
        return out
    a, b = a_rec["elo"], b_rec["elo"]
    delta = (None if a.get("elo") is None or b.get("elo") is None
             else b["elo"] - a["elo"])
    overlap = None
    if all(x.get("ci_low") is not None and x.get("ci_high") is not None
           for x in (a, b)):
        overlap = not (b["ci_low"] > a["ci_high"] or a["ci_low"] > b["ci_high"])
    out["comparison"] = {
        f"{base}_elo": a.get("elo"), f"{base}_display": a.get("display"),
        f"{treat}_elo": b.get("elo"), f"{treat}_display": b.get("display"),
        "delta_elo": delta,
        "ci_overlap": overlap,
    }
    return out


def main() -> None:
    ckpt_id = (os.environ.get("GUARD_AB_CHECKPOINT", "").strip()
               or checkpoints.get_default_id())
    entry = checkpoints.get_checkpoint(ckpt_id) if ckpt_id else None
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(f"no sampler_path for checkpoint {ckpt_id!r}")
    sampler_path = entry["sampler_path"]
    levels = os.environ.get("GUARD_AB_LEVELS", DEFAULT_LEVELS)
    games = int(os.environ.get("GUARD_AB_GAMES", str(DEFAULT_GAMES)))
    arm_names = [a.strip() for a in
                 os.environ.get("GUARD_AB_ARMS", DEFAULT_ARMS).split(",")
                 if a.strip()]

    print(f"[guard_ab] checkpoint {ckpt_id}")
    print(f"[guard_ab] {games} games x {levels} per arm; arms={arm_names}")
    for arm in arm_names:
        print(f"[guard_ab]   {arm}: {_arm_env(arm)}")

    # elo_ladder appends "_{arm}" to RUN_ID when ELO_GUARD_ARM is set (own
    # status doc + own rung cache); include it here too (the child's
    # endswith-guard makes that idempotent) so the driver's adoption check
    # looks where the landed ratings actually live.
    jobs = [arm_job(arm, sampler_path=sampler_path, levels=levels, games=games,
                    run_id=f"elo_ab_{arm}_{ckpt_id}_{arm}") for arm in arm_names]
    print(f"[guard_ab] rating {len(jobs)} arm(s) concurrently "
          f"({elo_lanes.lane_count()} lane(s))")
    landed = elo_lanes.run_ladders(jobs)
    results = {job.label: landed[job.run_id] for job in jobs}

    base, treat = arm_names[0], arm_names[-1]
    report = compare(results, base=base, treat=treat)
    report.update({
        "task": 542,
        "checkpoint": ckpt_id, "sampler_path": sampler_path,
        "levels": levels, "games_per_rung": games,
        "arm_flags": {arm: _arm_env(arm) for arm in arm_names},
    })
    os.makedirs(RESEARCH, exist_ok=True)
    write_json_atomic(REPORT_PATH, report)

    cmp_ = report.get("comparison")
    if cmp_:
        print(f"\n{'=' * 78}")
        print(f"  {base:8s}: {cmp_[f'{base}_display']}")
        print(f"  {treat:8s}: {cmp_[f'{treat}_display']}")
        delta = cmp_["delta_elo"]
        print(f"  delta   : {delta:+} Elo (CIs overlap: {cmp_['ci_overlap']})"
              if delta is not None else "  delta   : n/a")
        print("=" * 78)
    print(f"[guard_ab] wrote {os.path.relpath(REPORT_PATH, os.getcwd())}")


if __name__ == "__main__":
    main()
