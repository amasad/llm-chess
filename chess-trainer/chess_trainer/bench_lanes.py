"""
bench_lanes -- fan a campaign's serial bench tail across parallel lanes
=======================================================================

Task #446. Multi-arm campaigns train fast and then idle for hours in a
*serial* scoring tail: every arm's wide benches run one after another inside
the campaign process, even though the checkpoints being scored are frozen and
the machine can run several benches at once. The commentary-dose sweep cut
that tail by hand -- extra benches were launched in spare workflow slots and
the campaign *adopted* their finished registry annotations instead of
rerunning them (``wide_bench.wait_for_inflight_lane`` + the registry-cached
result check). That trick was copy-paste per campaign; this module is the
shared version.

What a campaign does::

    from chess_trainer import bench_lanes

    jobs = [
        bench_lanes.BenchJob(ckpt_id, sampler_path, key="wide_bench",
                             games=50, label="cot08:wide"),
        bench_lanes.BenchJob(ckpt_id, sampler_path, key="wide_bench_argmax",
                             games=50, env=(("WIDE_BENCH_ARGMAX", "1"),),
                             label="cot08:argmax"),
        ...
    ]
    results = bench_lanes.run_benches(jobs, rs=rs)
    wb = results[(ckpt_id, "wide_bench")]

Semantics (all inherited from the hand-run trick, now in one place):

* **Adopt before you run.** A job whose registry entry already carries
  ``metrics.<key>`` with at least the requested game count is adopted
  outright -- whether the campaign's own previous session, an out-of-band
  pre-warm lane, or a prior campaign wrote it.
* **Never duplicate a live lane.** If the standalone launcher's run doc
  (``wide_bench.lane_run_id``) says an out-of-band lane is ALREADY running
  this exact bench, the job is parked and polled instead of launched: the
  reboot-proof resume cache is keyed by checkpoint + suffix, NOT run id, so a
  duplicate would interleave per-game records into one file. A lane whose
  status doc goes stale (reaped workflow) is taken back and run locally.
* **Restarts are safe at game granularity.** Launched benches are
  ``wide_bench`` subprocesses, which persist every finished game to their
  resume cache. If a lane dies -- or the whole campaign is rebooted, killing
  its children -- the relaunch replays the cached games and resumes at the
  first unplayed one; the campaign re-adopts whatever landed in the registry
  in the meantime.
* **Serial is the fallback, not a separate code path.** ``BENCH_LANES=1``
  (or ``lanes=1``) runs the same scheduler one job at a time -- exactly the
  old serial tail, still with adoption and live-lane parking.

Concurrency safety: each (checkpoint, suffix) pair has its own resume cache
and run doc, and registry annotation goes through ``checkpoints.merge_metrics``
inside the registry file lock, so lanes for different jobs never share mutable
state. Callers must not enqueue two jobs with the same (checkpoint_id, key).

Lane output goes to ``artifacts/runs/<run_id>.lane.log`` (parallel children
would interleave the campaign console); progress is visible in the run-status
docs as usual (``python -m chess_trainer.status``).

Env:
  BENCH_LANES   how many benches may run at once (default 2; 1 = serial).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

from chess_trainer import checkpoints, run_status

DEFAULT_LANES = 2


@dataclass(frozen=True)
class BenchJob:
    """One frozen-checkpoint bench a campaign needs.

    ``key`` is the registry annotation key the bench lands under
    (``metrics.<key>``) -- it must match the suffix ``wide_bench`` derives
    from the env flags in ``env`` (e.g. ``wide_bench_argmax`` requires
    ``WIDE_BENCH_ARGMAX=1``). A mismatch is caught loudly: a lane that exits
    cleanly but leaves no ``metrics.<key>`` fails the job.
    """

    checkpoint_id: str
    sampler_path: str
    key: str = "wide_bench"
    games: int = 50
    env: tuple[tuple[str, str], ...] = ()   # extra env for the subprocess
    label: str = ""                          # for log lines only
    campaign: str = ""                       # groups the lane in `status`

    @property
    def run_id(self) -> str:
        # The campaign-owned run id convention (``<key>_<ckpt>``). It never
        # collides with the standalone launcher's ``widebench<suffix>_<ckpt>``
        # id, which is what makes that id a reliable "somebody ELSE is
        # running this bench" signal.
        return f"{self.key}_{self.checkpoint_id}"

    @property
    def name(self) -> str:
        return self.label or f"{self.checkpoint_id}:{self.key}"


def lane_count(lanes: int | None = None) -> int:
    """How many benches may run at once (env ``BENCH_LANES``, min 1)."""
    if lanes is None:
        lanes = run_status.env_int("BENCH_LANES", DEFAULT_LANES)
    return max(1, int(lanes))


def adopt(job: BenchJob) -> dict | None:
    """The finished result for ``job``, if anyone already produced it.

    Reads the registry annotation ``metrics.<key>`` and requires at least the
    requested game count -- a smaller smoke bench never satisfies a bigger
    request (mirrors the campaign-side check the sweeps used).
    """
    entry = checkpoints.get_checkpoint(job.checkpoint_id) or {}
    existing = (entry.get("metrics") or {}).get(job.key)
    if isinstance(existing, dict) and existing.get("games", 0) >= job.games:
        return existing
    return None


def external_lane_live(job: BenchJob, *, stale_after: int = 1200) -> bool:
    """Is a surviving campaign child or standalone lane running this bench?

    A campaign restart must park on its already-running child instead of
    launching a second writer for the same run/cache. Stale docs and dead
    owners count as dead so a reaped lane can never wedge the campaign.
    """
    from chess_trainer import wide_bench

    run_ids = (
        job.run_id,
        wide_bench.lane_run_id(job.checkpoint_id, job.key),
    )
    for run_id in dict.fromkeys(run_ids):
        doc = run_status.load_run(run_id) or {}
        if doc.get("state") != "running":
            continue
        owner = run_status.lane_pid_alive(run_id)
        if owner is not None:
            if owner:
                return True
            continue
        age = doc.get("age_secs")
        if isinstance(age, (int, float)) and age > stale_after:
            continue
        return True
    return False


def _lane_log_path(job: BenchJob) -> str:
    return os.path.join(run_status.runs_dir(),
                        f"{run_status._slug(job.run_id)}.lane.log")


def _launch(job: BenchJob) -> subprocess.Popen:
    env = dict(os.environ)
    # A campaign namespace must never leak into a bench subprocess.
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": job.sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": job.checkpoint_id,
        "WIDE_BENCH_GAMES": str(job.games),
        "RUN_ID": job.run_id,
        # Campaign membership, so `status` can group a parallel campaign's
        # live lanes (train / bench / rate) instead of showing loose runs.
        "RUN_CAMPAIGN": job.campaign or os.environ.get("RUN_CAMPAIGN", ""),
        "RUN_LANE": f"bench:{job.name}",
    })
    env.update(dict(job.env))
    # Task #500: a bare env now means "bench the SHIPPED policy" inside
    # wide_bench, but a lane job's policy is named by its registry ``key``
    # (campaigns compare wide_bench vs wide_bench_argmax etc. across arms and
    # time). Pin any policy flag the job didn't set to its legacy default so
    # the key keeps meaning exactly what it says -- the shipped-by-default
    # resolution is for bare operators, not for keyed lanes.
    for _var in ("WIDE_BENCH_ARGMAX", "WIDE_BENCH_OPENING_VARIANCE",
                 "WIDE_BENCH_RESCUE", "WIDE_BENCH_VOTE_RESCUE"):
        env.setdefault(_var, "0")
    path = _lane_log_path(job)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    log = open(path, "a")
    log.write(f"\n===== lane launch {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
              f"{job.name} =====\n")
    log.flush()
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    log.close()  # the child holds its own fd
    print(f"  lane: launched {job.name} ({job.games} games, key={job.key}) "
          f"pid {proc.pid}; log {path}")
    return proc


def _log_tail(job: BenchJob, lines: int = 15) -> str:
    try:
        with open(_lane_log_path(job)) as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(no lane log)"


# A sentinel marking a job parked on an out-of-band lane instead of a Popen.
_EXTERNAL = "external"


def run_benches(
    jobs: list[BenchJob],
    lanes: int | None = None,
    rs: run_status.RunStatus | None = None,
    *,
    poll: float = 30.0,
    max_attempts: int = 3,
    launch=None,
    adopt_fn=None,
    live_fn=None,
    sleep=time.sleep,
) -> dict[tuple[str, str], dict]:
    """Score every job, up to ``lanes`` at a time; adopt whatever is done.

    Returns ``{(checkpoint_id, key): metrics}`` with an entry for EVERY job,
    or raises: a bench the campaign cannot obtain (job failed
    ``max_attempts`` times, or a clean exit left no ``metrics.<key>``
    annotation) is fatal, exactly like the old serial tail.

    ``launch``/``adopt_fn``/``live_fn``/``sleep`` exist for tests.
    """
    launch = launch or _launch
    adopt_fn = adopt_fn or adopt
    live_fn = live_fn or external_lane_live
    lanes = lane_count(lanes)

    if len({(j.checkpoint_id, j.key) for j in jobs}) != len(jobs):
        raise SystemExit("bench_lanes: duplicate (checkpoint, key) jobs -- "
                         "they would share one resume cache.")

    results: dict[tuple[str, str], dict] = {}
    queue: list[BenchJob] = []
    for job in jobs:
        got = adopt_fn(job)
        if got is not None:
            print(f"  lane: adopted finished {job.name} "
                  f"(metrics.{job.key} already on the registry entry).")
            results[(job.checkpoint_id, job.key)] = got
        else:
            queue.append(job)
    if not queue:
        return results

    print(f"  bench lanes: {len(queue)} bench(es) to run, up to {lanes} at a "
          f"time" + (" (serial fallback)" if lanes == 1 else ""))

    running: dict[BenchJob, object] = {}   # job -> Popen | _EXTERNAL
    attempts: dict[BenchJob, int] = {}

    def _finish(job: BenchJob) -> None:
        got = adopt_fn(job)
        if got is None:
            raise SystemExit(
                f"bench lane for {job.name} exited cleanly but left no "
                f"metrics.{job.key} on {job.checkpoint_id} -- key/env "
                "mismatch between the job and wide_bench's derived suffix?")
        results[(job.checkpoint_id, job.key)] = got
        print(f"  lane: {job.name} done (metrics.{job.key} adopted).")

    while queue or running:
        # -- reap / poll what's in flight ---------------------------------
        for job, handle in list(running.items()):
            if handle is _EXTERNAL:
                if adopt_fn(job) is not None:
                    del running[job]
                    _finish(job)
                elif not live_fn(job):
                    # The out-of-band lane died without landing a result;
                    # take the bench back (its game cache makes the rerun a
                    # resume, not a restart).
                    print(f"  lane: out-of-band lane for {job.name} is gone "
                          "without a result; running it ourselves.")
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
            got = adopt_fn(job)      # a lane can crash AFTER annotating
            if got is not None:
                results[(job.checkpoint_id, job.key)] = got
                print(f"  lane: {job.name} exited {rc} but its result "
                      "landed; adopted.")
                continue
            attempts[job] = attempts.get(job, 0) + 1
            if attempts[job] >= max_attempts:
                raise SystemExit(
                    f"bench lane for {job.name} failed {attempts[job]} times "
                    f"(last exit {rc}). Lane log tail:\n{_log_tail(job)}")
            print(f"  lane: {job.name} exited {rc} "
                  f"(attempt {attempts[job]}/{max_attempts}); relaunching -- "
                  "it resumes from its game cache.")
            queue.insert(0, job)

        # -- fill free lanes ----------------------------------------------
        while queue and len(running) < lanes:
            job = queue.pop(0)
            got = adopt_fn(job)
            if got is not None:
                print(f"  lane: adopted finished {job.name}.")
                results[(job.checkpoint_id, job.key)] = got
                continue
            if live_fn(job):
                print(f"  lane: out-of-band lane already running {job.name}; "
                      "parking the job and polling for its result.")
                running[job] = _EXTERNAL
                continue
            running[job] = launch(job)

        if rs is not None and (running or queue):
            rs.update(
                phase=f"bench_lanes ({len(running)} running, "
                      f"{len(queue)} queued, {len(results)}/{len(jobs)} done)",
                force=True)
        if running:
            sleep(poll)

    return results
