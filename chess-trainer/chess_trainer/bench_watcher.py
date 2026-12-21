"""
bench_watcher -- a benchmark trajectory for long SFT runs
=========================================================

A long SFT run tells you its loss every step but its *strength* only once, at
the end. That hid the most interesting fact of the 1M-row run: the greedy
completion jump landed entirely in the final third of the epoch. This watcher
turns that from folklore into data: while trainer lanes run, it periodically
benchmarks the *current* weights and appends one JSON line per point, so every
run leaves a (step -> strength) curve behind for the walkthrough.

How a mid-run bench is possible at all: ``sft_train`` saves a rolling *training
state* every ``SFT_CHECKPOINT_EVERY`` steps (for durable resume) and records its
path + step in the run's status file. Training states cannot be sampled from --
sampling needs a *sampler* checkpoint -- so for each point we restore a training
client from the state (``create_training_client_from_state``; the adapter rank
travels with the state) and export sampler weights from it. The trainer itself
is never touched: it keeps stepping on its own client while we bench a copy.

Because the rolling state is overwritten in place, a save can land *during* our
restore; we re-read the status file after exporting and record both steps
(``step`` / ``step_after``). When they differ the point's true step is between
the two -- flagged, not hidden.

Run it (console workflow). With no WATCH_LANES it runs in **auto mode**: it
discovers every *running* standard run doc (see :mod:`run_status`) of kind
"sft" with ``bench_every > 0``, picks up new runs as they appear, and mirrors
each point into the run's standard bench history -- which is what makes
``python -m chess_trainer.status`` show "latest bench / trend / next bench"::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.bench_watcher

Explicit lanes still work (then the watcher exits when all lanes are done)::

    WATCH_LANES=scale2m:chess-trainer/artifacts/scale2m_sft_status.json:1000 \\
      PYTHONPATH=chess-trainer python -u -m chess_trainer.bench_watcher

Env vars:
  WATCH_LANES          optional ``name:status_path:bench_every_steps,...``;
                       empty/unset = auto-discover standard run docs
  BENCH_GREEDY_GAMES   greedy games per point (default 8)
  BENCH_SAMPLED_GAMES  sampled (best-of-N legal) games per point (default 4)
  BENCH_LOG            output JSONL (default artifacts/bench_trajectory.jsonl)
  POLL_SECS            seconds between status polls (default 120)
  IDLE_EXIT_HOURS      exit if NO lane's status changes for this long (default 6)

Each point is smaller than the end-of-run benchmark (8+4 games vs 20+20), so
single points are noisy -- read the *curve*, not one dot. Points use the same
policies, opponent (Stockfish skill 0) and caps as the final bench, so the last
trajectory point and the registry entry measure the same thing.
"""

from __future__ import annotations

import json
import os
import time
import uuid

from chess_trainer import checkpoints
from chess_trainer.config import Config
from chess_trainer import run_status
from chess_trainer import stockfish_engine as sf
from chess_trainer.completion_benchmark import run_completion_benchmark
from chess_trainer.evaluate import sampled_batch_policy
from chess_trainer.tinker_io import await_future, make_service_client

BENCH_LOG = os.environ.get(
    "BENCH_LOG", "chess-trainer/artifacts/bench_trajectory.jsonl"
)
GREEDY_GAMES = int(os.environ.get("BENCH_GREEDY_GAMES", "8"))
SAMPLED_GAMES = int(os.environ.get("BENCH_SAMPLED_GAMES", "4"))
POLL_SECS = int(os.environ.get("POLL_SECS", "120"))
IDLE_EXIT_HOURS = float(os.environ.get("IDLE_EXIT_HOURS", "6"))


class Lane:
    """One watched training run: its status file, cadence, and progress."""

    def __init__(self, name: str, status_path: str, every: int) -> None:
        self.name = name
        self.status_path = status_path
        self.every = every
        self.next_bench: int | None = None  # set on first sighting of the lane
        self.finished = False

    def read_status(self) -> dict | None:
        if not os.path.exists(self.status_path):
            return None
        try:
            with open(self.status_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None  # mid-write; next poll gets it


def _parse_lanes() -> list[Lane]:
    """Explicit lanes from WATCH_LANES; empty means auto-discovery mode."""
    raw = os.environ.get("WATCH_LANES", "").strip()
    lanes: list[Lane] = []
    if not raw:
        return lanes
    for part in raw.split(","):
        name, status_path, every = part.strip().rsplit(":", 2)
        lanes.append(Lane(name, status_path, int(every)))
    return lanes


_skip_warned: set[str] = set()  # dead-"failed" docs already warned about


def _discover_lanes(known: dict[str, Lane]) -> None:
    """Auto mode: watch every *running* standard-doc SFT run that asks for
    in-run benches (bench_every > 0). RL/vote campaigns bench inline (their
    per-chunk gates), so they are not watched here. New runs are picked up
    as they appear."""
    for doc in run_status.load_all(include_bench=False):
        name = doc.get("run")
        if not name or name in known:
            continue
        if doc.get("kind") != "sft":
            continue
        every = int(doc.get("bench_every") or 0)
        if every <= 0:
            continue
        state = doc.get("state")
        if state != "running":
            # Trust progress freshness over a possibly stale state: a crashed
            # shard's "failed" can outlive the crash while the run resumes and
            # keeps heartbeating. A recently-updated "failed" doc is treated as
            # alive (and watched); a genuinely dead one is skipped -- loudly,
            # once, so a silently halted trajectory is at least visible.
            age = doc.get("age_secs")
            fresh = isinstance(age, (int, float)) and age <= run_status.STALE_SECS
            if state == "failed" and fresh:
                print(
                    f"[watch] run {name} says state='failed' but its doc was "
                    f"updated {age:.0f}s ago -- treating the state as stale and "
                    "watching it anyway",
                    flush=True,
                )
            else:
                if state == "failed" and name not in _skip_warned:
                    _skip_warned.add(name)
                    print(
                        f"[watch] skipping run {name}: state='failed' and no "
                        f"recent progress (last update {age}s ago)",
                        flush=True,
                    )
                continue
        known[name] = Lane(name, run_status.doc_path(name), every)
        print(f"[watch] discovered run {name} (bench every {every} steps)", flush=True)


def _append_log(row: dict) -> None:
    os.makedirs(os.path.dirname(BENCH_LOG), exist_ok=True)
    with open(BENCH_LOG, "a") as f:
        f.write(json.dumps(row) + "\n")


def _bench_point(lane: Lane, status: dict, cfg: Config) -> None:
    """Convert the lane's rolling training state to sampler weights and bench it."""
    step = int(status["step"])
    state_path = status["state_path"]
    print(f"[{lane.name}] bench @ step {step}: restoring training state ...", flush=True)
    t0 = time.time()

    sc = make_service_client()
    tc = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(
            state_path, f"{lane.name} status state_path"))
    tag = f"bench-{lane.name}-{step}-{uuid.uuid4().hex[:6]}"
    sampler_path = await_future(
        tc.save_weights_for_sampler(tag), "save_weights_for_sampler(bench)"
    ).path

    # The rolling state may have been overwritten while we restored; note it.
    after = lane.read_status() or {}
    step_after = int(after.get("step", step))

    sampling_client = sc.create_sampling_client(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy = run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, GREEDY_GAMES, skill_level=0
        )
        sampled = run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, SAMPLED_GAMES, skill_level=0,
            batch_policy=sampled_batch_policy(sampling_client, tokenizer, cfg),
            max_plies=cfg.completion_max_plies,
        )

    g, s = greedy.as_metrics(), sampled.as_metrics()
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": lane.name,
        "step": step,
        "step_after": step_after,
        "step_uncertain": step_after != step,
        "sampler_path": sampler_path,
        "greedy": g,
        "sampled": s,
        "bench_secs": round(time.time() - t0, 1),
    }
    _append_log(row)
    # Mirror the point into the run's standard bench history (if this lane is
    # a standard run doc) so the status CLI shows latest bench + trend.
    if os.path.exists(run_status.doc_path(lane.name)):
        run_status.append_bench(
            lane.name,
            {
                "step": step,
                "step_after": step_after,
                "step_uncertain": step_after != step,
                "sampler_path": sampler_path,
                "greedy": g,
                "sampled": s,
                "bench_secs": row["bench_secs"],
                "source": "watcher",
            },
        )
    print(
        f"[{lane.name}] step {step}"
        f"{f'~{step_after}' if step_after != step else ''}"
        f" | greedy {g['completion_rate']:.0%}"
        f" (mfp {g.get('median_forfeit_ply', '-')}, score {g['match_score']:.2f})"
        f" | sampled {s['completion_rate']:.0%}"
        f" (mfp {s.get('median_forfeit_ply', '-')}, score {s['match_score']:.2f})"
        f" | {row['bench_secs']:.0f}s",
        flush=True,
    )


def main() -> None:
    explicit = _parse_lanes()
    auto = not explicit
    lanes: dict[str, Lane] = {lane.name: lane for lane in explicit}
    cfg = Config()
    if auto:
        print(
            "No WATCH_LANES set -- auto-watching standard run docs in "
            f"{run_status.runs_dir()} (running sft runs with bench_every > 0)."
        )
        _discover_lanes(lanes)
    print(
        f"Watching {len(lanes)} lane(s); {GREEDY_GAMES} greedy + {SAMPLED_GAMES} "
        f"sampled games per point -> {BENCH_LOG}"
    )
    last_change = time.time()
    last_seen: dict[str, int] = {}

    # Idempotence across restarts: remember which (lane, step) points already
    # exist in the log so a watcher restart (container crash, redeploy) does not
    # append duplicate rows for a step it benched in a previous life.
    benched: set[tuple[str, int]] = set()
    if os.path.exists(BENCH_LOG):
        with open(BENCH_LOG) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    benched.add((row["lane"], int(row["step"])))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue  # torn/partial line -- ignore, never crash

    while True:
        if auto:
            _discover_lanes(lanes)
        summary = []
        for lane in lanes.values():
            if lane.finished:
                summary.append(f"{lane.name}: done")
                continue
            status = lane.read_status()
            if status is None:
                summary.append(f"{lane.name}: no status yet")
                continue
            step = int(status.get("step", 0))
            if last_seen.get(lane.name) != step:
                last_seen[lane.name] = step
                last_change = time.time()
            if status.get("done"):
                # Final 20+20-game bench is the orchestrator's job; ours is done.
                lane.finished = True
                summary.append(f"{lane.name}: done @ step {step}")
                continue
            if lane.next_bench is None:
                lane.next_bench = step  # first sighting: bench immediately
            if step >= lane.next_bench and status.get("state_path"):
                if (lane.name, step) in benched:
                    print(f"[{lane.name}] step {step} already benched; skipping duplicate", flush=True)
                    lane.next_bench = step + lane.every
                else:
                    try:
                        _bench_point(lane, status, cfg)
                        benched.add((lane.name, step))
                        lane.fails = 0
                        lane.next_bench = step + lane.every
                    except Exception as e:  # noqa: BLE001 -- keep watching other lanes
                        # Retry once on the next poll (the trainer will have
                        # moved on, so the retry benches the then-current step);
                        # only after a second consecutive failure do we advance
                        # past the stride point, loudly, so a transient Tinker
                        # hiccup doesn't silently thin the trajectory.
                        lane.fails = getattr(lane, "fails", 0) + 1
                        if lane.fails >= 2:
                            print(f"[{lane.name}] bench FAILED twice at step {step}: {e}; skipping this point", flush=True)
                            lane.fails = 0
                            lane.next_bench = step + lane.every
                        else:
                            print(f"[{lane.name}] bench FAILED at step {step}: {e}; retrying next poll", flush=True)
            summary.append(f"{lane.name}: step {step}, next bench {lane.next_bench}")

        print(
            f"[watch] {' | '.join(summary) if summary else 'no runs to watch yet'}",
            flush=True,
        )
        # Explicit lanes: exit when all are done. Auto mode keeps watching for
        # new runs; the idle timeout below is its exit.
        if not auto and lanes and all(lane.finished for lane in lanes.values()):
            print("All lanes done; exiting.")
            return
        if time.time() - last_change > IDLE_EXIT_HOURS * 3600:
            print(f"No lane progressed in {IDLE_EXIT_HOURS}h; exiting.")
            return
        time.sleep(POLL_SECS)


if __name__ == "__main__":
    main()
