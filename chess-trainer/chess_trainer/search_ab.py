"""Ladder A/B: two-ply self-search vs the shipped one-ply policy (task #439).

Same checkpoint, same rungs, same games per rung, same opponent calibration --
the only difference between the arms is ``ENGINE_SEARCH``. That is the whole
point: a rating gain has to be attributable to the search, not to a different
checkpoint, a different rung set, or a different guard configuration.

Two deliberate structural choices:

* **Each arm is a child process.** The serving flags and the provider binding
  are read at import time in several places, so flipping ``ENGINE_SEARCH``
  inside one process would leave a half-configured ladder. A child also means a
  reaped arm resumes from *its own* rung cache without disturbing the other.
  Since task #465 those children run *concurrently* through
  :mod:`elo_lanes`, under one machine-wide Stockfish/core budget: the arms are
  independent games, so an A/B costs about one ladder of wall-clock instead of
  two.
* **No registry annotation.** The arms run against an explicit ``ELO_SAMPLER``
  with no ``ELO_CHECKPOINT_ID``, because ``elo_ladder`` *replaces* a
  checkpoint's ``elo_ladder`` metrics wholesale -- annotating a 4-rung A/B
  would destroy the production 6-rung 50-game rating of the pinned default.
  The A/B lives in its own report instead.

Both arms are priced. A rating gain that costs 4x the inference is a trade, not
a free win, so the report always carries calls/tokens/seconds per move next to
the Elo.

Run (arm-file guarded, via the "Elo Ladder" workflow)::

    echo 'go' > chess-trainer/artifacts/.arm-search-ab   # then restart the workflow

Env:
  SEARCH_AB_CHECKPOINT   registry id to rate (default: the pinned default)
  SEARCH_AB_LEVELS       rung spec           (default: 1320,1500,1700,1900)
  SEARCH_AB_GAMES        games per rung/arm  (default: 40)
  SEARCH_AB_ARMS         comma list          (default: oneply,search)
  ENGINE_SEARCH_*        search knobs for the search arm (see ``search.py``)
"""

from __future__ import annotations

import json
import os

from chess_trainer import checkpoints, elo_lanes, search

RESEARCH = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research"))
REPORT_PATH = os.path.join(RESEARCH, "search_ab_results.json")

DEFAULT_LEVELS = "1320,1500,1700,1900"
DEFAULT_GAMES = 40


def _arm_env(arm: str) -> dict[str, str]:
    """The one variable that differs between the arms."""
    return {"ENGINE_SEARCH": "1" if arm == "search" else "0"}


def _policy_label(arm: str) -> str:
    """The shipped-policy label this arm will record under.

    Computed with the arm's flags applied, because the label is what keys the
    rung cache -- if the two arms ever produced the same label they would
    silently share cached rungs and the A/B would compare an arm to itself."""
    from chess_trainer.elo_ladder import _shipped_policy_label

    saved = {k: os.environ.get(k) for k in _arm_env(arm)}
    os.environ.update(_arm_env(arm))
    try:
        return _shipped_policy_label()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# The "did this arm already run?" test is shared with every other ladder A/B.
_landed = elo_lanes.landed


def arm_job(arm: str, *, sampler_path: str, levels: str, games: int,
            run_id: str) -> elo_lanes.EloJob:
    """One arm as a lane job for :func:`elo_lanes.run_ladders`.

    ``ELO_GUARD_ARM`` is dropped so both arms use the live guards, and no
    ``checkpoint_id`` is set so neither arm annotates the registry.
    """
    return elo_lanes.EloJob(
        sampler_path=sampler_path, run_id=run_id, levels=levels, games=games,
        policy=_policy_label(arm), label=arm, campaign="search_ab",
        env=tuple({**_arm_env(arm), "ELO_GUARD_ARM": ""}.items()),
    )


def _cost_multiple(search_cost: dict | None, base_cost: dict | None,
                   key: str) -> float | None:
    if not search_cost or not base_cost or not base_cost.get(key):
        return None
    return round(search_cost[key] / base_cost[key], 2)


def compare(arms: dict[str, dict]) -> dict:
    """Elo delta + the price of getting it."""
    one, srch = arms.get("oneply"), arms.get("search")
    out: dict = {"arms": arms}
    if not (one and srch):
        return out
    a, b = one["elo"], srch["elo"]
    delta = (None if a.get("elo") is None or b.get("elo") is None
             else b["elo"] - a["elo"])
    # Independent fits, so the delta's interval is the (conservative) sum of
    # the half-widths -- and the CIs overlapping is exactly the MATCH case.
    overlap = None
    if all(x.get("ci_low") is not None and x.get("ci_high") is not None
           for x in (a, b)):
        overlap = not (b["ci_low"] > a["ci_high"] or a["ci_low"] > b["ci_high"])
    # Search degrades to one ply on budget/error, so a "search" arm that fell
    # back most of the time did not rate the policy we think it rated.
    scost = srch.get("move_cost") or {}
    searched_fraction = (round(scost["searched_moves"] / scost["moves"], 3)
                         if scost.get("moves") else None)
    out["comparison"] = {
        "oneply_elo": a.get("elo"), "oneply_display": a.get("display"),
        "search_elo": b.get("elo"), "search_display": b.get("display"),
        "delta_elo": delta,
        "ci_overlap": overlap,
        "search_arm_searched_fraction": searched_fraction,
        "cost_multiple_calls": _cost_multiple(
            srch.get("move_cost"), one.get("move_cost"), "calls_per_move"),
        "cost_multiple_tokens": _cost_multiple(
            srch.get("move_cost"), one.get("move_cost"), "tokens_per_move"),
        "cost_multiple_seconds": _cost_multiple(
            srch.get("move_cost"), one.get("move_cost"), "seconds_per_move"),
    }
    return out


def main() -> None:
    ckpt_id = (os.environ.get("SEARCH_AB_CHECKPOINT", "").strip()
               or checkpoints.get_default_id())
    entry = checkpoints.get_checkpoint(ckpt_id) if ckpt_id else None
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(f"no sampler_path for checkpoint {ckpt_id!r}")
    sampler_path = entry["sampler_path"]
    levels = os.environ.get("SEARCH_AB_LEVELS", DEFAULT_LEVELS)
    games = int(os.environ.get("SEARCH_AB_GAMES", DEFAULT_GAMES))
    arm_names = [a.strip() for a in
                 os.environ.get("SEARCH_AB_ARMS", "oneply,search").split(",")
                 if a.strip()]

    knobs = search.search_knobs()
    print(f"[search_ab] checkpoint {ckpt_id}")
    print(f"[search_ab] {games} games x {levels} per arm; arms={arm_names}")
    print(f"[search_ab] search knobs: {knobs}")

    jobs = [arm_job(arm, sampler_path=sampler_path, levels=levels, games=games,
                    run_id=f"elo_ab_{arm}_{ckpt_id}") for arm in arm_names]
    print(f"[search_ab] rating {len(jobs)} arm(s) concurrently "
          f"({elo_lanes.lane_count()} lane(s))")
    landed = elo_lanes.run_ladders(jobs)
    results = {job.label: landed[job.run_id] for job in jobs}

    report = compare(results)
    report.update({
        "checkpoint": ckpt_id, "sampler_path": sampler_path,
        "levels": levels, "games_per_rung": games,
        "search_knobs": {
            "candidates": knobs.candidates, "replies": knobs.replies,
            "lambda": knobs.lam, "variant": knobs.variant,
        },
    })
    os.makedirs(RESEARCH, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    cmp_ = report.get("comparison")
    if cmp_:
        print(f"\n{'=' * 78}")
        print(f"  one-ply : {cmp_['oneply_display']}")
        print(f"  search  : {cmp_['search_display']}")
        print(f"  delta   : {cmp_['delta_elo']:+} Elo"
              f"  (CIs overlap: {cmp_['ci_overlap']})")
        print(f"  price   : x{cmp_['cost_multiple_calls']} calls, "
              f"x{cmp_['cost_multiple_tokens']} tokens, "
              f"x{cmp_['cost_multiple_seconds']} seconds per move")
        print(f"  searched: {cmp_['search_arm_searched_fraction']} of the "
              f"search arm's moves actually got two plies")
        print("=" * 78)
    print(f"[search_ab] wrote {os.path.relpath(REPORT_PATH, os.getcwd())}")


if __name__ == "__main__":
    main()
