# Running an A/B campaign's arms in parallel, end to end

**Task #465.** A dose sweep is three independent experiments wearing one
campaign's clothes. Until now only the *bench* tails fanned out (#446): the
arms were built, trained and rated one after another, so a three-arm sweep
spent roughly the **sum** of its arms where it should spend the **max**. This
note records what changed, the two measurements that justify it, and the
evidence that parallel arms are not quietly distorting each other's numbers.

## The lane model

Every phase of a campaign is expressed the same way, because the phases share
one problem: work that is per-arm, independent, restartable, and must never be
done twice.

| Lane | Scheduler | Cap | Cap default |
|---|---|---|---|
| build | in-process | — | corpora are cheap, built once |
| train | `train_lanes` | `TRAIN_LANES` | **2** (measured, below) |
| bench | `bench_lanes` | `BENCH_LANES` | as #446 set it |
| rate | `elo_lanes` | `ELO_LANES` | `usable_cores // ELO_CORES_PER_LANE` |

All three schedulers obey the same four rules, and the rules — not the code —
are the thing to keep consistent:

1. **Adopt before you run.** A lane first asks whether its output already
   exists (trainer status file, registry annotation, landed ladder). A resumed
   campaign re-does nothing.
2. **Never duplicate a live lane.** If another process is already doing this
   exact job, park and poll for its result instead of racing it.
3. **A dead lane is dead immediately.** Liveness is the *owner pid* stamped
   with the machine's boot id, not the age of a status document. After a
   reboot every doc is fresh and every owner is gone; waiting out a 20-minute
   staleness window per arm would have made "resume every incomplete arm at
   once" a lie. Staleness remains the fallback for lanes nobody stamped.
4. **Serial is a cap, not a code path.** `TRAIN_LANES=1` walks the same
   scheduler. There is no second implementation to rot.

Reboot-resume follows from rule 1 being *per arm*: the old serial loop walked
arms in order and stopped at the first unfinished one, so a restart trained the
remainder serially no matter how many were incomplete. Now every arm is tested
independently and every incomplete one is relaunched at once.

## Measurement 1 — does concurrent training actually scale?

Pre-registered bar and full results in
[`TRAIN_LANE_PROBE.md`](TRAIN_LANE_PROBE.md). Summary: two lanes deliver
**2.71×** the aggregate throughput of one (bar: 1.50×) with neither lane
starved, while three lanes deliver **0.49×** of two (bar: 1.25×) with one lane
collapsing to a third of its solo rate. The provider is latency-bound at one
client and rations at three. **`TRAIN_LANES = 2`.**

## Measurement 2 — does parallelism distort the results?

A two-arm dry campaign (`chess_trainer.lane_dryrun`, tiny synthetic corpora,
scratch `DATA_DIR`, throwaway checkpoints) runs the same two arms serially,
then in parallel, then in parallel again with a kill in the middle. It reports
from recorded evidence, not from a claim:

| Check | Result |
|---|---|
| parallel wall-clock under serial | 120.0 s → 60.0 s (**2.00×**) |
| arm A loss vs its serial control | 168.76 → 168.62 |
| arm B loss vs its serial control | 175.82 → 175.72 |
| arms trained twice in the parallel phase | none |
| both arms finish after a mid-flight kill | yes — final step 8/8 each |
| restart resumed instead of retraining | resumed from steps 6 and 2 |

The loss check is the one that matters for trust: contention that slowed or
perturbed an arm would show up as arms that no longer match their serial
controls, and the campaign's verdict would be an artifact of scheduling. Both
arms land within 0.1% of serial.

```
PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase serial
PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase parallel
PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase resume  # kill it
PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --phase resume  # resumes
PYTHONPATH=chess-trainer python -m chess_trainer.lane_dryrun --report
```

Evidence copy: `lane_dryrun.json` (the scratch dir itself is gitignored).

## Parallel Elo

`elo_lanes` runs one ladder per checkpoint under a **machine** budget rather
than a lane count: `usable_cores()` respects CPU affinity (this box has
reported as few as 2 usable cores while claiming 8), each lane gets
`ELO_CORES_PER_LANE` (default 2) and pins Stockfish to `ELO_SF_THREADS`
(default 1). Rung caches, bench logs, status docs and lane logs are all keyed
by `run_id`, which the scheduler refuses to let two jobs share.

A/B mode rates both arms of a comparison in one command and prints the delta
with CI overlap:

```
ELO_AB_CHECKPOINTS=<id>,<id>            # or ELO_AB_SAMPLERS=name=path,name=path
ELO_AB_GAMES=50 ELO_AB_LEVELS=1320,1500 \
PYTHONPATH=chess-trainer python -m chess_trainer.elo_lanes
```

**Annotation is opt-in** (`ELO_AB_ANNOTATE=1`). A ladder *replaces* a
checkpoint's `elo_ladder` metrics, so a short 2-rung A/B pointed at a
production entry would destroy a 6-rung production rating. Fresh checkpoints
with nothing to lose are the only correct case.

Verified under real concurrency: two ladders launched together, each played its
own games, and each wrote only its own `runs/<run_id>.bench.jsonl`,
`runs/<run_id>.json` and rung cache — no crossing, no shared file.

## Contention-safe shared files

Lanes are separate processes, so any file more than one of them can touch needs
more than atomic replace — atomic replace prevents *torn* files, not *lost
updates*, and a torn pointer file has reached git before.

* `pointer_file.update_json_atomic(path, mutate)` — one cross-process locked
  read-modify-write, published through the existing atomic replace. This is
  what campaign-level documents use.
* `checkpoints.annotate_checkpoint(..., merge=True)` — merges *inside* the
  lock. The old pattern (read the entry, merge in the caller, write it back)
  is exactly the lost-update race: two arms finishing together each wrote a
  copy built from the pre-merge state.
* `tests/test_concurrent_pointer_writers.py` hammers both with real concurrent
  processes and asserts every writer's update survives.

## Status

`status` folds a campaign's lanes underneath it — `lanes: 2 running, 1 done
(of 3)` plus a line per lane with its phase and step — so a parallel campaign
whose own doc is idle in the scheduler loop is not mistaken for a dead one. An
arm tagged to a campaign that has no doc of its own is still shown top-level:
showing a run twice is a nuisance, hiding a running one is a bug.
