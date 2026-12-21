"""
elo_lanes -- rate several checkpoints at once, under one machine budget
=======================================================================

Task #465. The Elo ladder is the slowest step in any A/B: ~40-60 minutes per
checkpoint, and every driver ran them one checkpoint at a time even though
nothing in a ladder needs the others to be finished. Two arms of a comparison
are independent games against independent Stockfish opponents; the only shared
resource is the machine.

So this module is the ladder's twin of :mod:`bench_lanes` /
:mod:`train_lanes`, plus the one thing ladders need that benches do not: a
**global core budget**. Each ladder lane is a python process plus its own
Stockfish subprocess; fanning out without a budget oversubscribes an 8-core
box and makes every lane slower than serial. ``lane_count`` therefore derives
the cap from ``os.cpu_count()`` (``ELO_CORES_PER_LANE``, default 2 -- one
Stockfish + the lane's own process) and ``ELO_SF_THREADS`` (default 1) pins
each lane's engine so a lane can never quietly take the whole machine.

Two lanes never collide on disk: a ladder's rung-resume cache and bench log
are keyed by its ``RUN_ID``, so distinct run ids are asserted before anything
launches -- a shared id would interleave two ladders' rungs into one file.

A/B mode (the "one command" for a comparison)::

    ELO_AB_CHECKPOINTS=cd08_sft-1234,cd16_sft-5678 \\
    PYTHONPATH=chess-trainer python -m chess_trainer.elo_lanes

Both arms are rated concurrently, then the report (delta, CI overlap, price
per move) lands in ``docs/research/elo_ab_<tag>.json``.

**Ratings are recorded by sampler path, not by registry annotation.**
``elo_ladder`` *replaces* a checkpoint's ``elo_ladder`` metrics wholesale, so a
short A/B ladder annotated onto a production entry destroys its full-length
rating. Arms therefore run with ``ELO_SAMPLER`` and no ``ELO_CHECKPOINT_ID``;
``ELO_AB_ANNOTATE=1`` opts in when the arms are fresh checkpoints with no
rating worth protecting.

Env:
  ELO_LANES            ladders in flight (default 2; 1 = serial)
  ELO_CORES_PER_LANE   cores each lane is assumed to need (default 2)
  ELO_SF_THREADS       Stockfish threads per lane (default 1)
  ELO_AB_CHECKPOINTS   comma list of registry ids to rate (A/B mode)
  ELO_AB_SAMPLERS      comma list of ``name=sampler_path`` (A/B mode)
  ELO_AB_LEVELS        rung spec           (default elo_ladder's default)
  ELO_AB_GAMES         games per rung/arm  (default 40)
  ELO_AB_TAG           report name suffix  (default from the arm names)
  ELO_AB_ANNOTATE      1 = let each arm annotate its registry entry
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

from chess_trainer import run_status

DEFAULT_LANES = 2
DEFAULT_CORES_PER_LANE = 2
DEFAULT_AB_GAMES = 40

RESEARCH = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research"))


@dataclass(frozen=True)
class EloJob:
    """One checkpoint's ladder, run in its own process.

    ``run_id`` keys the rung-resume cache, the bench log and the status doc --
    it is the lane's whole identity, and two jobs may never share one.
    ``policy`` is the shipped-policy label the arm will record under; it is
    what makes an already-finished ladder adoptable instead of replayed.
    """

    sampler_path: str
    run_id: str
    levels: str
    games: int
    checkpoint_id: str | None = None   # set only when annotation is wanted
    policy: str | None = None
    env: tuple[tuple[str, str], ...] = ()
    label: str = ""
    campaign: str = ""
    module: str = "chess_trainer.elo_ladder"

    @property
    def name(self) -> str:
        return self.label or self.run_id

    @property
    def rungs(self) -> list[str]:
        return [t.strip() for t in self.levels.split(",") if t.strip()]


# --------------------------------------------------------------------------- #
# Machine budget
# --------------------------------------------------------------------------- #
def usable_cores() -> int:
    """Cores this process may actually use (affinity, not just cpu_count).

    The box has had its CPU affinity pinned below its core count before, so
    the budget reads the affinity mask when the OS exposes one.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def lane_count(lanes: int | None = None, *, cores: int | None = None) -> int:
    """How many ladders may run at once, capped by the machine's cores.

    Each lane is charged ``ELO_CORES_PER_LANE`` cores (its own process plus
    its Stockfish subprocess). The request is honoured only up to what the
    box can actually field, so a caller asking for 4 lanes on a 2-core
    machine gets 1 instead of four mutually-starving ladders.
    """
    if lanes is None:
        lanes = run_status.env_int("ELO_LANES", DEFAULT_LANES)
    per_lane = max(1, run_status.env_int("ELO_CORES_PER_LANE",
                                         DEFAULT_CORES_PER_LANE))
    cores = usable_cores() if cores is None else max(1, int(cores))
    return max(1, min(int(lanes), cores // per_lane or 1))


def sf_threads() -> int:
    """Stockfish threads per lane (1 = deterministic and budget-respecting)."""
    return max(1, run_status.env_int("ELO_SF_THREADS", 1))


# --------------------------------------------------------------------------- #
# Adoption / liveness
# --------------------------------------------------------------------------- #
def landed(run_id: str, policy: str | None, rungs: list[str],
           games: int) -> dict | None:
    """The finished ladder record for these exact conditions, if it exists.

    Matched on policy label, rung set and games per rung, so a re-run after a
    knob change replays instead of reporting a stale rating under the new
    knobs' name. (Lifted from ``search_ab`` -- every A/B driver needs it.)
    """
    for row in reversed(run_status.load_bench(run_id)):
        led = row.get("elo_ladder") or {}
        if row.get("source") != "elo_ladder":
            continue
        if policy is not None and led.get("policy") != policy:
            continue
        levels = led.get("levels") or []
        # Early-stop moves unplayed top rungs into ``skipped_levels``; they
        # are still this ladder's conditions (a record that skipped 1900+
        # after sweeping below IS the finished ladder for a 1900-including
        # rung spec), so match on played + skipped, but require the games
        # knob only of rungs actually played.
        skipped = led.get("skipped_levels") or []
        covered = ([l.get("opponent") or str(l["opponent_elo"]) for l in levels]
                   + [s.get("rung_key") or str(s["opponent_elo"])
                      for s in skipped])
        if sorted(covered) != sorted(rungs):
            continue
        if any(l.get("games") != games for l in levels):
            continue
        return led
    return None


def adopt(job: EloJob) -> dict | None:
    return landed(job.run_id, job.policy, job.rungs, job.games)


def lane_live(job: EloJob, *, stale_after: int = run_status.STALE_SECS) -> bool:
    """Is another process already playing this ladder?

    The recorded owner pid settles it when known (a killed or rebooted-away
    ladder is dead immediately, not after a staleness window); document
    staleness is the fallback for lanes nobody stamped.
    """
    doc = run_status.load_run(job.run_id) or {}
    if doc.get("state") != "running":
        return False
    owner = run_status.lane_pid_alive(job.run_id)
    if owner is not None:
        return owner
    age = doc.get("age_secs")
    if isinstance(age, (int, float)) and age > stale_after:
        return False
    return True


# --------------------------------------------------------------------------- #
# Launching
# --------------------------------------------------------------------------- #
def _lane_log_path(job: EloJob) -> str:
    return os.path.join(run_status.runs_dir(),
                        f"{run_status._slug(job.run_id)}.lane.log")


def _launch(job: EloJob) -> subprocess.Popen:
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "ELO_SAMPLER": job.sampler_path,
        "ELO_LEVELS": job.levels,
        "ELO_GAMES": str(job.games),
        "RUN_ID": job.run_id,
        "ELO_SF_THREADS": str(sf_threads()),
        "RUN_CAMPAIGN": job.campaign,
        "RUN_LANE": f"rate:{job.label or job.run_id}",
        "CHESS_PROVIDER": env.get("CHESS_PROVIDER", "tinker"),
    })
    if job.checkpoint_id:
        env["ELO_CHECKPOINT_ID"] = job.checkpoint_id
    else:
        env.pop("ELO_CHECKPOINT_ID", None)   # never annotate by accident
    env.update(dict(job.env))
    path = _lane_log_path(job)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    log = open(path, "a")
    log.write(f"\n===== lane launch {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
              f"{job.name} =====\n")
    log.flush()
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", job.module],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    log.close()
    try:
        # Atomic handoff (task #477): refuses instead of overwriting a live
        # foreign owner's lease with our child's pid.
        run_status.handoff_lease(job.run_id, proc.pid, job.module)
    except run_status.LeaseHeldError:
        proc.terminate()
        raise
    print(f"  lane: launched elo {job.name} ({job.games} games x "
          f"{job.rungs}) pid {proc.pid}; log {path}")
    return proc


def _log_tail(job: EloJob, lines: int = 20) -> str:
    try:
        with open(_lane_log_path(job)) as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(no lane log)"


_EXTERNAL = "external"


def run_ladders(
    jobs: list[EloJob],
    lanes: int | None = None,
    rs: run_status.RunStatus | None = None,
    *,
    poll: float = 30.0,
    max_attempts: int = 3,
    launch=None,
    adopt_fn=None,
    live_fn=None,
    sleep=time.sleep,
) -> dict[str, dict]:
    """Rate every job, up to ``lanes`` at a time; adopt whatever is done.

    Returns ``{run_id: ladder_record}`` for EVERY job, or raises. A crashed
    lane is relaunched and resumes from its own rung cache (per-rung
    granularity), so a reaped ladder never replays finished rungs.
    """
    launch = launch or _launch
    adopt_fn = adopt_fn or adopt
    live_fn = live_fn or lane_live
    lanes = lane_count(lanes)

    if len({j.run_id for j in jobs}) != len(jobs):
        raise SystemExit("elo_lanes: duplicate run ids -- two ladders would "
                         "share one rung cache and one bench log.")

    results: dict[str, dict] = {}
    queue: list[EloJob] = []
    for job in jobs:
        got = adopt_fn(job)
        if got is not None:
            print(f"  lane: adopted finished ladder {job.name} "
                  f"({(got.get('elo') or {}).get('display')}).")
            results[job.run_id] = got
        else:
            queue.append(job)
    if not queue:
        return results

    print(f"  elo lanes: {len(queue)} ladder(s) to play, up to {lanes} at a "
          f"time ({usable_cores()} usable cores, {sf_threads()} SF thread(s)"
          f"/lane)" + (" -- serial fallback" if lanes == 1 else ""))

    running: dict[EloJob, object] = {}
    attempts: dict[EloJob, int] = {}

    def _finish(job: EloJob) -> None:
        got = adopt_fn(job)
        if got is None:
            raise SystemExit(
                f"elo lane {job.name} exited cleanly but recorded no ladder "
                f"for its conditions. Lane log tail:\n{_log_tail(job)}")
        results[job.run_id] = got
        print(f"  lane: {job.name} rated "
              f"{(got.get('elo') or {}).get('display')}.")

    while queue or running:
        for job, handle in list(running.items()):
            if handle is _EXTERNAL:
                if adopt_fn(job) is not None:
                    del running[job]
                    _finish(job)
                elif not live_fn(job):
                    print(f"  lane: out-of-band ladder for {job.name} is gone "
                          "without a rating; running it ourselves.")
                    del running[job]
                    queue.insert(0, job)
                continue
            rc = handle.poll()
            if rc is None:
                continue
            del running[job]
            if rc == 0:
                _finish(job)
                continue
            got = adopt_fn(job)
            if got is not None:
                results[job.run_id] = got
                print(f"  lane: {job.name} exited {rc} but its rating landed; "
                      "adopted.")
                continue
            attempts[job] = attempts.get(job, 0) + 1
            if attempts[job] >= max_attempts:
                raise SystemExit(
                    f"elo lane {job.name} failed {attempts[job]} times (last "
                    f"exit {rc}). Lane log tail:\n{_log_tail(job)}")
            print(f"  lane: {job.name} exited {rc} "
                  f"(attempt {attempts[job]}/{max_attempts}); relaunching -- "
                  "it resumes from its rung cache.")
            queue.insert(0, job)

        while queue and len(running) < lanes:
            job = queue.pop(0)
            got = adopt_fn(job)
            if got is not None:
                print(f"  lane: adopted finished ladder {job.name}.")
                results[job.run_id] = got
                continue
            if live_fn(job):
                print(f"  lane: another process is already rating {job.name}; "
                      "parking the job and polling for its result.")
                running[job] = _EXTERNAL
                continue
            running[job] = launch(job)

        if rs is not None and (running or queue):
            rs.update(
                phase=f"elo_lanes ({len(running)} running, {len(queue)} "
                      f"queued, {len(results)}/{len(jobs)} done)",
                force=True)
        if running:
            sleep(poll)

    return results


# --------------------------------------------------------------------------- #
# A/B comparison
# --------------------------------------------------------------------------- #
def _cost_multiple(cost: dict | None, base: dict | None, key: str):
    if not cost or not base or not base.get(key):
        return None
    return round(cost[key] / base[key], 2)


def compare_arms(arms: dict[str, dict], control: str | None = None) -> dict:
    """Elo delta of every arm against the control, plus the price of getting it.

    Independent fits, so the honest statement about a delta is whether the two
    ~95% intervals OVERLAP -- overlapping intervals are the MATCH case, not a
    win for whichever number is bigger.
    """
    names = list(arms)
    if not names:
        return {"arms": arms, "comparison": {}}
    control = control or names[0]
    base = arms.get(control) or {}
    a = base.get("elo") or {}
    out: dict = {"arms": arms, "control": control, "comparison": {}}
    for name in names:
        if name == control:
            continue
        b = (arms[name].get("elo") or {})
        delta = (None if a.get("elo") is None or b.get("elo") is None
                 else round(b["elo"] - a["elo"], 1))
        overlap = None
        if all(x.get("ci_low") is not None and x.get("ci_high") is not None
               for x in (a, b)):
            overlap = not (b["ci_low"] > a["ci_high"]
                           or a["ci_low"] > b["ci_high"])
        out["comparison"][name] = {
            "control_elo": a.get("elo"), "control_display": a.get("display"),
            "arm_elo": b.get("elo"), "arm_display": b.get("display"),
            "delta_elo": delta,
            "ci_overlap": overlap,
            "verdict": ("MATCH (CIs overlap)" if overlap
                        else ("WIN" if (delta or 0) > 0 else "LOSS")
                        if overlap is False else "unknown"),
            "cost_multiple_calls": _cost_multiple(
                arms[name].get("move_cost"), base.get("move_cost"),
                "calls_per_move"),
            "cost_multiple_tokens": _cost_multiple(
                arms[name].get("move_cost"), base.get("move_cost"),
                "tokens_per_move"),
            "cost_multiple_seconds": _cost_multiple(
                arms[name].get("move_cost"), base.get("move_cost"),
                "seconds_per_move"),
        }
    return out


def rate_ab(
    arms: dict[str, str],
    *,
    levels: str,
    games: int,
    tag: str,
    annotate: dict[str, str] | None = None,
    campaign: str = "",
    lanes: int | None = None,
) -> dict:
    """Rate every ``{arm_name: sampler_path}`` concurrently and compare them.

    ``annotate`` maps arm name -> registry id for the opt-in annotation case
    (fresh checkpoints with no rating worth protecting).
    """
    from chess_trainer.elo_ladder import _shipped_policy_label

    policy = _shipped_policy_label()
    annotate = annotate or {}
    jobs = [
        EloJob(sampler_path=path, run_id=f"elo_ab_{tag}_{name}", levels=levels,
               games=games, policy=policy, label=name, campaign=campaign,
               checkpoint_id=annotate.get(name))
        for name, path in arms.items()
    ]
    results = run_ladders(jobs, lanes=lanes)
    named = {j.label: results[j.run_id] for j in jobs}
    report = compare_arms(named)
    report.update({"tag": tag, "levels": levels, "games_per_rung": games,
                   "policy": policy, "samplers": dict(arms)})
    return report


def _parse_arms() -> tuple[dict[str, str], dict[str, str]]:
    """``{arm: sampler_path}`` and ``{arm: registry_id}`` from the A/B env."""
    from chess_trainer import checkpoints

    arms: dict[str, str] = {}
    ids: dict[str, str] = {}
    raw_ids = [t.strip() for t in
               os.environ.get("ELO_AB_CHECKPOINTS", "").split(",") if t.strip()]
    for ckpt_id in raw_ids:
        entry = checkpoints.get_checkpoint(ckpt_id)
        if not entry or not entry.get("sampler_path"):
            raise SystemExit(f"no sampler_path for checkpoint {ckpt_id!r}")
        arms[ckpt_id] = entry["sampler_path"]
        ids[ckpt_id] = ckpt_id
    for spec in [t.strip() for t in
                 os.environ.get("ELO_AB_SAMPLERS", "").split(",") if t.strip()]:
        if "=" not in spec:
            raise SystemExit(f"ELO_AB_SAMPLERS entry {spec!r} is not name=path")
        name, path = spec.split("=", 1)
        arms[name.strip()] = path.strip()
    return arms, ids


def main() -> None:
    from chess_trainer.elo_ladder import DEFAULT_LEVELS

    arms, ids = _parse_arms()
    if len(arms) < 2:
        raise SystemExit(
            "A/B mode needs at least two arms: set ELO_AB_CHECKPOINTS=<id>,<id> "
            "and/or ELO_AB_SAMPLERS=<name>=<path>,<name>=<path>.")
    levels = os.environ.get("ELO_AB_LEVELS", DEFAULT_LEVELS)
    games = run_status.env_int("ELO_AB_GAMES", DEFAULT_AB_GAMES)
    tag = os.environ.get("ELO_AB_TAG", "").strip() or "_".join(
        run_status._slug(a)[:12] for a in arms)
    annotate = ids if os.environ.get("ELO_AB_ANNOTATE") == "1" else {}
    if annotate:
        print("ELO_AB_ANNOTATE=1: each arm WILL replace its registry entry's "
              "elo_ladder metrics -- only correct for fresh checkpoints.")

    print("=" * 78)
    print(f"Elo A/B: {list(arms)}  {games} games x {levels}")
    print(f"  lanes: {lane_count()} of {usable_cores()} usable cores")
    print("=" * 78)

    report = rate_ab(arms, levels=levels, games=games, tag=tag,
                     annotate=annotate,
                     campaign=os.environ.get("RUN_CAMPAIGN", ""))

    os.makedirs(RESEARCH, exist_ok=True)
    path = os.path.join(RESEARCH, f"elo_ab_{run_status._slug(tag)}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")

    print("\n" + "=" * 78)
    print(f"  control : {report['control']} "
          f"{(report['arms'][report['control']].get('elo') or {}).get('display')}")
    for name, c in report["comparison"].items():
        # delta_elo is None when a rung-bounded arm has no point estimate
        # (">962" -- swept the lowest rung, so the ladder only has a floor).
        delta = c["delta_elo"]
        delta = f"{delta:+}" if isinstance(delta, (int, float)) else "n/a"
        print(f"  {name:<10}: {c['arm_display']}  delta {delta}"
              f"  ({c['verdict']})")
    print("=" * 78)
    print(f"[elo_lanes] wrote {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
