"""
train_lanes -- fan a campaign's serial ARM TRAINING across parallel lanes
=========================================================================

Task #465. :mod:`bench_lanes` parallelised the scoring tail of an A/B
campaign; this is the same scheduler for the phase before it. Campaign
runners trained their arms in a strictly serial subprocess loop, so a
three-arm dose sweep spent roughly the *sum* of its arms where it should
spend the *max*. Nothing about the arms requires that order: each arm has its
own corpus, its own checkpoint namespace, its own durable training state and
its own status doc, and the training provider is latency-bound (see
docs/research/TRAIN_LANE_PROBE.md -- the measured verdict that sets
``TRAIN_LANES``).

What a campaign does::

    from chess_trainer import train_lanes

    jobs = [
        train_lanes.TrainJob(arm="cot08", prefix="cd08_", steps=1250,
                             dataset_path=..., status_path=...,
                             run_id="cotdose_cot08", campaign="cotdose"),
        ...
    ]
    results = train_lanes.run_trainings(jobs, rs=rs, adopt_fn=..., preflight=...)
    ckpt = results["cot08"]["checkpoint_id"]

Semantics (deliberately the same words as ``bench_lanes``, because the
failure modes are the same):

* **Adopt before you run.** A job whose arm already produced a finished
  checkpoint -- its own status doc from a previous session, or a registry
  entry a fresh-workspace resume can still see -- is adopted outright and
  never retrained. This is what makes reboot-resume *concurrent*: every
  incomplete arm is queued, not just the first one in the old serial order.
* **Never duplicate a live lane.** If an arm's run doc says a process is
  already training it (and the doc is fresh), the job is parked and polled
  instead of launched. Two trainers sharing one checkpoint prefix would
  fight over the same state pointer.
* **Restarts are safe at checkpoint granularity.** Lanes are ``sft_train``
  subprocesses that resume from their own durable state checkpoint and
  pre-tokenized cache, so a relaunch continues an arm instead of restarting
  it.
* **A provider outage is a delay, not a failure.** ``preflight(job)`` (the
  campaign's provider probe) gates every launch; it blocks the scheduler on
  purpose, because the provider is global -- if it is down, no lane can make
  progress either.
* **Serial is the fallback, not a separate code path.** ``TRAIN_LANES=1``
  runs the same scheduler one arm at a time.

Concurrency safety: each arm owns a distinct ``CKPT_PREFIX``, dataset,
status doc and run doc (all asserted before anything launches), so lanes
share no mutable state except the checkpoint registry -- whose writes go
through the registry file lock.

Per-arm status docs are the other half of parallelism: the serial loop framed
every arm into ONE campaign doc via ``RUN_STEP_OFFSET`` (arm 2 starts at step
N, arm 3 at 2N), which is meaningless once arms run at the same time. Each
lane now writes its own doc, tagged with ``campaign`` + ``lane`` so
``python -m chess_trainer.status`` can show a campaign's live lanes together.

Lane output goes to ``artifacts/runs/<run_id>.lane.log`` (parallel children
would interleave the campaign console).

Env:
  TRAIN_LANES   how many arms may train at once (default 2; 1 = serial).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

from chess_trainer import run_status

# Set from the measured concurrency probe (docs/research/TRAIN_LANE_PROBE.md).
# The pre-registered rule was: two lanes must clearly beat serial (>=1.5x) in
# AGGREGATE throughput or this stays 1. Measured 2.71x -- and THREE lanes came
# in at 0.49x of two (one lane starved to a third of its solo rate), so two is
# the cap, not a step toward more.
DEFAULT_LANES = 2

LANE_KIND = "train"


@dataclass(frozen=True)
class TrainJob:
    """One arm of a campaign, trained in its own subprocess.

    ``status_path`` is the trainer's own JSON status file (``SFT_STATUS_PATH``)
    -- the campaign reads ``done`` / ``checkpoint_id`` / ``sampler_path`` from
    it, which is also the default adoption check. ``prefix`` is the arm's
    checkpoint namespace (``CKPT_PREFIX``); two jobs may never share one.
    """

    arm: str
    prefix: str
    steps: int
    dataset_path: str
    status_path: str
    run_id: str
    campaign: str = ""
    module: str = "chess_trainer.sft_train"
    env: tuple[tuple[str, str], ...] = ()
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or self.arm


def lane_count(lanes: int | None = None) -> int:
    """How many arms may train at once (env ``TRAIN_LANES``, min 1)."""
    if lanes is None:
        lanes = run_status.env_int("TRAIN_LANES", DEFAULT_LANES)
    return max(1, int(lanes))


# --------------------------------------------------------------------------- #
# Adoption / liveness
# --------------------------------------------------------------------------- #
def _read_status(path: str) -> dict | None:
    import json

    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def adopt(job: TrainJob) -> dict | None:
    """The finished result for ``job``, if this arm already trained.

    The trainer's own status doc is the authority: ``done`` plus a
    ``checkpoint_id``/``sampler_path`` pair. Campaigns with an extra durable
    record (a registry scan that survives a fresh workspace) pass their own
    ``adopt_fn`` and fall back to this.
    """
    status = _read_status(job.status_path)
    if status and status.get("done") and status.get("checkpoint_id") \
            and status.get("sampler_path"):
        return status
    return None


def lane_live(job: TrainJob, *, stale_after: int = run_status.STALE_SECS) -> bool:
    """Is another process already training this arm?

    Reads the arm's run doc. A stale doc (reaped workflow, killed campaign)
    counts as dead, so a dead slot can never wedge a restarted campaign --
    same rule as ``bench_lanes.external_lane_live``.

    Staleness alone is too slow for the case this scheduler exists to serve:
    right after a reboot every arm's doc is fresh and every owning process is
    gone, and waiting out the 20-minute window on each arm would make
    "resume every incomplete arm at once" a lie. So the recorded owner pid is
    checked first and settles it outright when it is knowable.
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
def _lane_log_path(job: TrainJob) -> str:
    return os.path.join(run_status.runs_dir(),
                        f"{run_status._slug(job.run_id)}.lane.log")


def _launch(job: TrainJob) -> subprocess.Popen:
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      job.prefix,
        "SFT_DATASET_PATH": job.dataset_path,
        "SFT_STATUS_PATH":  job.status_path,
        "RUN_ID":           job.run_id,
        # Each arm owns its doc now: absolute framing, and the lane marks
        # itself finished (the serial loop's RUN_STEP_OFFSET framing assumed
        # an ordering that no longer exists).
        "RUN_TOTAL_STEPS":  str(job.steps),
        "RUN_STEP_OFFSET":  "0",
        "RUN_FINISH":       "1",
        "SFT_MAX_STEPS":    str(job.steps),
        "RUN_CAMPAIGN":     job.campaign,
        "RUN_LANE":         f"{LANE_KIND}:{job.arm}",
    })
    env.pop("DATASET_PATH", None)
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
    log.close()  # the child holds its own fd
    try:
        # Atomic handoff (task #477): refuses instead of overwriting a live
        # foreign owner's lease with our child's pid.
        run_status.handoff_lease(job.run_id, proc.pid, job.module)
    except run_status.LeaseHeldError:
        proc.terminate()
        raise
    print(f"  lane: launched train {job.name} ({job.steps:,} steps, "
          f"prefix {job.prefix}) pid {proc.pid}; log {path}")
    return proc


def _log_tail(job: TrainJob, lines: int = 20) -> str:
    try:
        with open(_lane_log_path(job)) as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(no lane log)"


def warm_tokenizer(state_path: str | None = None) -> bool:
    """Fetch the base tokenizer once, before arms fan out.

    Every lane's first act is to open a training client and pull the model's
    tokenizer; done concurrently by cold processes that is N identical
    downloads racing into one Hugging Face cache directory. Warming it in the
    parent makes those lookups local cache hits. Best-effort by design: a
    provider hiccup here must not stop a campaign that is about to probe the
    provider properly anyway.
    """
    try:
        from chess_trainer.tinker_io import (get_tokenizer, make_service_client,
                                             make_training_client)
        from chess_trainer.config import CONFIG
        from chess_trainer import checkpoints

        sc = make_service_client()
        client = (sc.create_training_client_from_state(
                      checkpoints.require_state_checkpoint(
                          state_path, "warm_tokenizer state_path"))
                  if state_path else make_training_client(CONFIG))
        get_tokenizer(client)
        print("  lane: tokenizer cache warmed once before fan-out.")
        return True
    except Exception as e:  # noqa: BLE001 -- best effort
        print(f"  lane: tokenizer pre-warm skipped ({type(e).__name__}: {e})")
        return False


# A sentinel marking a job parked on an out-of-band lane instead of a Popen.
_EXTERNAL = "external"


def run_trainings(
    jobs: list[TrainJob],
    lanes: int | None = None,
    rs: run_status.RunStatus | None = None,
    *,
    poll: float = 30.0,
    max_attempts: int = 10,
    launch=None,
    adopt_fn=None,
    live_fn=None,
    preflight=None,
    sleep=None,
) -> dict[str, dict]:
    """Train every job, up to ``lanes`` at a time; adopt whatever is done.

    Returns ``{arm: status_doc}`` with an entry for EVERY job, or raises: an
    arm the campaign cannot obtain (failed ``max_attempts`` times, or exited
    cleanly without marking its status doc done) is fatal, exactly like the
    old serial loop.

    ``preflight(job) -> bool`` is called immediately before each launch; a
    False return aborts the campaign (the campaign's provider-wait budget ran
    out). ``launch``/``adopt_fn``/``live_fn``/``sleep`` exist for tests.
    """
    launch = launch or _launch
    adopt_fn = adopt_fn or adopt
    live_fn = live_fn or lane_live
    sleep = sleep or time.sleep      # resolved late, so tests can patch it
    lanes = lane_count(lanes)

    for field in ("arm", "prefix", "status_path", "run_id", "dataset_path"):
        seen = [getattr(j, field) for j in jobs]
        if len(set(seen)) != len(seen):
            raise SystemExit(
                f"train_lanes: two jobs share a {field} ({seen}) -- parallel "
                "arms must not share checkpoint namespaces, corpora, status "
                "docs or run docs.")

    results: dict[str, dict] = {}
    queue: list[TrainJob] = []
    for job in jobs:
        got = adopt_fn(job)
        if got is not None:
            print(f"  lane: adopted trained arm {job.name} "
                  f"(ckpt {got.get('checkpoint_id')}).")
            results[job.arm] = got
        else:
            queue.append(job)
    if not queue:
        return results

    print(f"  train lanes: {len(queue)} arm(s) to train, up to {lanes} at a "
          f"time" + (" (serial fallback)" if lanes == 1 else ""))

    running: dict[TrainJob, object] = {}
    attempts: dict[TrainJob, int] = {}

    def _finish(job: TrainJob) -> None:
        got = adopt_fn(job)
        if got is None:
            raise SystemExit(
                f"train lane for {job.name} exited cleanly but {job.status_path} "
                "is not marked done with a checkpoint; refusing to guess. "
                f"Lane log tail:\n{_log_tail(job)}")
        results[job.arm] = got
        print(f"  lane: {job.name} trained (ckpt {got.get('checkpoint_id')}).")

    while queue or running:
        # -- reap / poll what's in flight ---------------------------------
        for job, handle in list(running.items()):
            if handle is _EXTERNAL:
                if adopt_fn(job) is not None:
                    del running[job]
                    _finish(job)
                elif not live_fn(job):
                    print(f"  lane: out-of-band trainer for {job.name} is gone "
                          "without a checkpoint; running it ourselves.")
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
            got = adopt_fn(job)      # a lane can die AFTER finalizing
            if got is not None:
                results[job.arm] = got
                print(f"  lane: {job.name} exited {rc} but its checkpoint "
                      "landed; adopted.")
                continue
            attempts[job] = attempts.get(job, 0) + 1
            reached = (_read_status(job.status_path) or {}).get("step", 0)
            if attempts[job] >= max_attempts:
                raise SystemExit(
                    f"train lane for {job.name} failed {attempts[job]} times "
                    f"(last exit {rc}). Lane log tail:\n{_log_tail(job)}")
            print(f"  lane: {job.name} exited {rc} "
                  f"(attempt {attempts[job]}/{max_attempts}, reached step "
                  f"{reached:,}); relaunching -- it resumes from its state "
                  "checkpoint.")
            queue.insert(0, job)

        # -- fill free lanes ----------------------------------------------
        while queue and len(running) < lanes:
            job = queue.pop(0)
            got = adopt_fn(job)
            if got is not None:
                print(f"  lane: adopted trained arm {job.name}.")
                results[job.arm] = got
                continue
            if live_fn(job):
                print(f"  lane: another process is already training {job.name}; "
                      "parking the job and polling for its checkpoint.")
                running[job] = _EXTERNAL
                continue
            if preflight is not None and not preflight(job):
                raise SystemExit(
                    f"train lane for {job.name}: preflight refused to launch "
                    "(provider never came back within the wait budget).")
            running[job] = launch(job)

        if rs is not None and (running or queue):
            rs.update(
                phase=f"train_lanes ({len(running)} running, {len(queue)} "
                      f"queued, {len(results)}/{len(jobs)} done)",
                force=True)
        if running:
            sleep(poll)

    return results
