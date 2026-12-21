"""
run_status -- the ONE standard way training runs report progress
=================================================================

Every trainer in this project (SFT, RL, campaign orchestrators) reports
progress through this module, so that one command can always answer
"where is my run?"::

    PYTHONPATH=chess-trainer python -m chess_trainer.status

Why this exists: each trainer used to invent its own status file (RL had
none -- stdout only), so monitoring a run meant bespoke one-liners against
bespoke formats. This module fixes the contract:

* one directory     ``chess-trainer/artifacts/runs/``  (env ``RUN_STATUS_DIR``)
* one status doc    ``<run>.json``        -- written ONLY by the run's trainer
* one bench log     ``<run>.bench.jsonl`` -- append-only benchmark history

The status doc (schema ``run-status/1``) always carries::

    run, kind ("sft"|"rl"|"vote"|...), state ("running"|"done"|"failed"),
    step, total_steps, pct, phase, started_at / updated_at / updated_ts,
    eta_hours, sessions, metrics {...}, bench_every,
    and checkpoint paths as they exist (state_path, sampler_path,
    checkpoint_id). ``done`` mirrors state == "done" for older readers
    (bench_watcher's lane protocol needs step / state_path / done).

Bench history rows carry::

    ts, run, step, greedy {completion_rate, match_score, median_forfeit_ply,
    games}, sampled {...}, source ("inline" | "watcher"), sampler_path, ...

Single-writer rule (what makes this race-free)
----------------------------------------------
The trainer that owns a run writes ``<run>.json``. Benchmark *processes*
(bench_watcher) never touch it -- they only append to ``<run>.bench.jsonl``
via :func:`append_bench`. Readers join the two: :func:`load_run` /
:func:`load_all` return the doc enriched with ``bench`` (history),
``trend`` (over recent bench points), ``next_bench_step``, ``bench_overdue``
(warning when a running run has advanced far past its due bench -- the
watcher probably died), ``age_secs`` and ``stale``. Writes are read-merge-write on a fresh disk copy, so an
orchestrator and its (sequential, in-process) chunk trainer can share one
doc without clobbering each other's fields.

Campaign contract (chunked runs sharing one doc)
------------------------------------------------
An orchestrator that trains in chunks creates the run doc, then passes to
the chunk trainer via env::

    RUN_ID=<run>              # share the orchestrator's doc
    RUN_TOTAL_STEPS=<total>   # campaign-total steps (not the chunk's)
    RUN_STEP_OFFSET=<done>    # steps completed before this chunk
    RUN_FINISH=0              # orchestrator finishes the doc, not the chunk

The chunk trainer then reports campaign-absolute steps into the shared doc
and leaves ``finish()`` to the orchestrator. The same envs work for manual
``RL_RESUME=1`` chunking.

Benchmark cadence standard
--------------------------
* SFT: asynchronous, via bench_watcher, every ``bench_every`` steps
  (``SFT_BENCH_EVERY``, default 1000) -- the watcher benches the rolling
  training state on the side, so the run itself is never slowed.
* RL / campaigns: inline, per chunk (a few steps), because each RL step is
  expensive and the per-chunk 20+20 gate is part of the recipe.
* Reading the trend: bench points are small game samples and noisy; act on
  the *trend* (2+ consecutive declines => "degrading"), not one dot.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import socket
import sys
import time

from chess_trainer.pointer_file import dumps_safe, write_json_atomic

SCHEMA = "run-status/1"
DEFAULT_DIR = "chess-trainer/artifacts/runs"

# A doc still claiming state == "running" but not written for this long is
# flagged stale by readers -- the usual cause is a reaped process that never
# got to fail(). Trainers heartbeat via update() at least once per step/phase.
STALE_SECS = int(os.environ.get("RUN_STALE_SECS", "1200"))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def runs_dir(dir: str | None = None) -> str:
    return dir or os.environ.get("RUN_STATUS_DIR", DEFAULT_DIR)


def doc_path(run: str, dir: str | None = None) -> str:
    return os.path.join(runs_dir(dir), f"{_slug(run)}.json")


def lane_pid_path(run: str, dir: str | None = None) -> str:
    return os.path.join(runs_dir(dir), f"{_slug(run)}.lane.pid")


def bench_log_path(run: str, dir: str | None = None) -> str:
    return os.path.join(runs_dir(dir), f"{_slug(run)}.bench.jsonl")


def _slug(run: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(run).strip())
    return s.strip("-.") or "run"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def env_int(name: str, default: int) -> int:
    """Parse an integer env var; unset/empty means ``default``.

    A malformed value raises ValueError *naming the variable* (a bare
    ``int(os.environ.get(...))`` reports only the bad literal). Trainers parse
    their launch-time envs with this inside a guarded block: on ValueError
    they record the failure on the run doc (``RunStatus(run, kind).fail(...)``)
    and re-raise, so a typo'd env is status-visible instead of a silent
    pre-doc crash."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None


def _read_json(path: str) -> dict | None:
    """Read a run-status doc, tolerating a valid-prefix-plus-garbage tail.

    Docs written by an *older* (non-atomic) version could carry trailing
    garbage after a shorter rewrite over a longer file -- the torn-write mode
    that killed a 19h run's finalizer via checkpoints.json. Recover the valid
    prefix with a loud warning; a truly unparseable file warns and is treated
    as absent (a status doc is telemetry, not a registry -- losing it must not
    crash the trainer or the status CLI)."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        try:
            obj, end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            print(
                f"WARNING: run-status doc {path} is unparseable JSON -- "
                "treating as absent (a fresh doc will replace it)",
                file=sys.stderr,
                flush=True,
            )
            return None
        print(
            f"WARNING: run-status doc {path} contained {len(text) - end} bytes "
            "of trailing garbage after a valid JSON document; recovered the "
            "valid prefix. (Likely a non-atomic write from an older version.)",
            file=sys.stderr,
            flush=True,
        )
    return obj if isinstance(obj, dict) else None
def _clean_metrics(m: dict) -> dict:
    """Keep metrics JSON-strict and compact: drop non-finite floats and Nones,
    round floats, stringify anything exotic."""
    out: dict = {}
    for k, v in dict(m).items():
        if v is None:
            continue
        if isinstance(v, bool) or isinstance(v, (int, str)):
            out[k] = v
        elif isinstance(v, float):
            if math.isfinite(v):
                out[k] = round(v, 4)
        elif isinstance(v, dict):
            out[k] = _clean_metrics(v)
        else:
            out[k] = str(v)
    return out


def _clean_fields(fields: dict) -> dict:
    """Like _clean_metrics but preserves None (used to clear fields)."""
    out: dict = {}
    for k, v in dict(fields).items():
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if isinstance(v, dict):
            v = _clean_fields(v)
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------
class RunStatus:
    """Writer for one run's status doc.

    Single-writer: only the training process (or its orchestrator,
    *sequentially*) may hold one. Attaching to an existing run (same run id)
    continues it: identity fields (kind, started_at, bench_every) are kept,
    ``sessions`` is incremented, state flips back to "running".

    Writes are throttled (``min_write_secs``) so per-step ``update()`` calls
    are effectively free; pass ``force=True`` at milestones (checkpoints,
    phase changes, bench results, finish/fail). Skipped updates are not lost
    -- pending fields accumulate and land with the next write.
    """

    def __init__(
        self,
        run: str,
        kind: str,
        total_steps: int | None = None,
        bench_every: int | None = None,
        dir: str | None = None,
        phase: str | None = None,
        min_write_secs: float = 5.0,
        **fields,
    ) -> None:
        self.run = _slug(run)
        self.dir = runs_dir(dir)
        self.min_write_secs = float(min_write_secs)
        self._last_write = 0.0
        self._session_t0 = time.time()
        self._session_step0: int | None = None  # captured at first update(step=...)
        self._pending: dict = {}

        # Single-writer lease (task #477): creating the writer claims the run.
        # A second process tree that finds a LIVE owner refuses here, loudly,
        # instead of interleaving plausible-looking progress with the first.
        acquire_lease(self.run, dir=self.dir)

        existing = _read_json(doc_path(self.run, self.dir)) or {}
        attached = existing.get("run") == self.run and existing.get("schema") == SCHEMA
        if attached:
            # Continue the run: never rebrand it (a campaign's chunk trainer
            # attaches with kind="rl" but the doc stays kind="vote").
            self._pending["sessions"] = int(existing.get("sessions") or 1) + 1
            if not existing.get("kind"):
                self._pending["kind"] = kind
            if total_steps is not None:
                self._pending["total_steps"] = int(total_steps)
            if bench_every is not None and existing.get("bench_every") is None:
                self._pending["bench_every"] = int(bench_every)
        else:
            self._pending.update(
                run=self.run,
                kind=kind,
                started_at=_now_iso(),
                sessions=1,
                total_steps=int(total_steps) if total_steps is not None else None,
                bench_every=int(bench_every) if bench_every is not None else 0,
            )
        self._pending["state"] = "running"
        self._pending["error"] = None
        if phase is not None:
            self._pending["phase"] = phase
        # Campaign membership (task #465). A parallel campaign fans its arms
        # out into their own docs; without this tag the status view shows a
        # pile of unrelated runs and a live campaign looks dead or half-run.
        # The launcher exports these, so every lane -- train, bench, rate --
        # is tagged the same way with no per-trainer bookkeeping.
        for key, envvar in (("campaign", "RUN_CAMPAIGN"), ("lane", "RUN_LANE")):
            if key not in fields:
                val = (os.environ.get(envvar) or "").strip()
                if val:
                    self._pending[key] = val
        self._pending.update(_clean_fields(fields))
        self._write(force=True)

    # -- the four calls trainers make --------------------------------------
    def update(
        self,
        step: int | None = None,
        phase: str | None = None,
        metrics: dict | None = None,
        force: bool = False,
        **fields,
    ) -> None:
        """Report progress. Call freely (throttled); force at milestones."""
        if step is not None:
            step = int(step)
            if self._session_step0 is None:
                self._session_step0 = step
            self._pending["step"] = step
        if phase is not None:
            self._pending["phase"] = str(phase)
        if metrics is not None:
            self._pending["metrics"] = _clean_metrics(metrics)
        self._pending.update(_clean_fields(fields))
        self._write(force=force)

    def record_bench(
        self,
        step: int,
        greedy: dict | None = None,
        sampled: dict | None = None,
        source: str = "inline",
        **extra,
    ) -> dict:
        """Record one benchmark point (appends to the bench log AND snapshots
        it into the doc as ``last_bench``). Use CompletionReport.as_metrics()
        dicts for greedy/sampled."""
        row: dict = {"ts": _now_iso(), "run": self.run, "step": int(step), "source": source}
        if greedy is not None:
            row["greedy"] = _clean_metrics(greedy)
        if sampled is not None:
            row["sampled"] = _clean_metrics(sampled)
        row.update(_clean_fields(extra))
        # Task #477: the run owner's bench appends are lease-checked, so a
        # tree that lost the lease (a takeover it slept through) fails loudly
        # instead of interleaving rows. The raw append_bench stays open for
        # the bench watcher -- a sanctioned external appender by contract.
        assert_lease_owner(self.run, self.dir)
        row = append_bench(self.run, row, self.dir)
        self._pending["last_bench"] = row
        self._write(force=True)
        return row

    def record_bench_once(
        self,
        step: int,
        *,
        record_key: str,
        greedy: dict | None = None,
        sampled: dict | None = None,
        source: str = "inline",
        **extra,
    ) -> dict:
        """Record one benchmark row exactly once across process restarts."""
        for row in load_bench(self.run, self.dir):
            if row.get("record_key") == record_key:
                self._pending["last_bench"] = row
                self._write(force=True)
                return row
        return self.record_bench(
            step,
            greedy=greedy,
            sampled=sampled,
            source=source,
            record_key=record_key,
            **extra,
        )

    def finish(self, note: str | None = None, **fields) -> None:
        if note is not None:
            fields["note"] = note
        self._pending.update(_clean_fields(fields))
        self._pending["state"] = "done"
        self._pending["phase"] = "done"
        self._pending["finished_at"] = _now_iso()
        self._write(force=True)

    def fail(self, error: str, **fields) -> None:
        """Record a crash (state="failed" + the error). Callers re-raise."""
        self._pending.update(_clean_fields(fields))
        self._pending["state"] = "failed"
        self._pending["error"] = str(error)[:500]
        self._pending["finished_at"] = _now_iso()
        self._write(force=True)

    # -- internals ----------------------------------------------------------
    def _write(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_write) < self.min_write_secs:
            return
        # Read-merge-write: an orchestrator and its sequential chunk trainer
        # share one doc; merging onto the fresh disk copy means neither
        # clobbers fields the other wrote in between.
        base = _read_json(doc_path(self.run, self.dir)) or {}
        if base.get("run") != self.run:
            base = {}
        doc = {**base, **self._pending}
        # Stale-"failed" recovery: only init/finish/fail write ``state``, so a
        # crashed shard's "failed" can outlive the crash -- the orchestrator (or
        # a resumed trainer sharing the doc) keeps reporting progress but never
        # flips the state back, and downstream readers (bench_watcher) then
        # ignore a run that is actually advancing. Any heartbeat that reports
        # progress without explicitly setting a state reclaims the doc.
        if (
            "state" not in self._pending
            and doc.get("state") == "failed"
            and any(k in self._pending for k in ("step", "phase", "metrics", "last_bench"))
        ):
            print(
                f"[run_status] {self.run}: progress resumed while state was "
                "'failed' -- flipping back to 'running' (stale crash marker)",
                flush=True,
            )
            doc["state"] = "running"
            doc["error"] = None
            doc.pop("finished_at", None)
        doc["run"] = self.run
        doc["schema"] = SCHEMA
        step, total = doc.get("step"), doc.get("total_steps")
        if isinstance(step, int) and isinstance(total, int) and total > 0:
            doc["pct"] = round(min(100.0, 100.0 * step / total), 1)
        doc["done"] = doc.get("state") == "done"  # legacy readers
        doc["updated_at"] = _now_iso()
        doc["updated_ts"] = round(now, 1)
        doc["eta_hours"] = self._eta_hours(doc, now)
        # Crash-safe write shared with the pointer files: unique temp file,
        # fsync, os.replace -- readers see old or new, never a torn mix.
        write_json_atomic(doc_path(self.run, self.dir), doc)
        self._pending = {}
        self._last_write = now

    def _eta_hours(self, doc: dict, now: float) -> float | None:
        """Rate over THIS session only (a resume's rate reflects current
        conditions, not the crashed session's)."""
        if doc.get("state") != "running":
            return None
        step, total = doc.get("step"), doc.get("total_steps")
        if not isinstance(step, int) or not isinstance(total, int) or total <= 0:
            return None
        if self._session_step0 is None or step <= self._session_step0:
            return None
        rate = (step - self._session_step0) / max(1e-9, now - self._session_t0)
        if rate <= 0:
            return None
        return round((total - step) / rate / 3600.0, 2)


# ---------------------------------------------------------------------------
# Launcher resume note (armed workflows announcing an auto-resume)
# ---------------------------------------------------------------------------
def note_resume(run: str, note: str | None = None, dir: str | None = None) -> dict:
    """Record on the run doc that a retained arm file is re-running this run.

    Task #381 made the Wide Bench / Elo Ladder launchers keep their arm file
    until the child exits cleanly, so any workflow restart while armed re-runs
    the bench. This is the loud half of that trade-off: the launcher calls
    this BEFORE starting the child (sequential with the single writer, so no
    race), stamping ``resumed_at`` / ``resume_note`` and bumping a ``resumes``
    counter so a monitoring agent or human can spot a surprise re-run in the
    status doc, not just the console. The child's RunStatus attaches to the
    same doc and its read-merge-write preserves these fields."""
    path = doc_path(run, dir)
    doc = _read_json(path) or {}
    if doc.get("run") != _slug(run):
        doc = {"run": _slug(run), "schema": SCHEMA}
    doc["resumes"] = int(doc.get("resumes") or 0) + 1
    doc["resumed_at"] = _now_iso()
    if note:
        doc["resume_note"] = str(note)[:500]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, doc)
    return doc


# ---------------------------------------------------------------------------
# Legality plausibility floor (evals must sanity-check their own outputs)
# ---------------------------------------------------------------------------
# The thinking-token budget bug produced a "successful" eval with 12.5% legality
# that only a human noticed. Any silent generation failure (bad stop sequence,
# truncated prompts, provider quirk) looks the same: a clean-looking number far
# below what a trained checkpoint plausibly produces. Every eval that measures
# per-move legality on a TRAINED checkpoint should compare against this floor
# and mark the result as suspect instead of reporting it as normal.
DEFAULT_LEGALITY_FLOOR = 0.30


def legality_floor() -> float:
    """Plausibility floor for per-move legality of a trained checkpoint.

    Override with SUSPECT_LEGALITY_FLOOR (fraction, e.g. "0.30"). Values are
    per-move legal rates, NOT full-game completion rates — greedy completion
    of 0% is a real observed result and must not be flagged."""
    raw = os.environ.get("SUSPECT_LEGALITY_FLOOR")
    if raw is None or raw.strip() == "":
        return DEFAULT_LEGALITY_FLOOR
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"SUSPECT_LEGALITY_FLOOR={raw!r} is not a number") from None


def legality_suspect(rate, floor: float | None = None) -> str | None:
    """Return a human-readable reason if ``rate`` is implausibly low for a
    trained checkpoint, else None. NaN / non-numeric rates return None (no
    measurement is not the same as a bad measurement)."""
    if not isinstance(rate, (int, float)):
        return None
    r = float(rate)
    if r != r:  # NaN
        return None
    f = legality_floor() if floor is None else float(floor)
    if r < f:
        return (
            f"legal_rate {r:.2%} is below the {f:.0%} plausibility floor for a "
            "trained checkpoint -- likely a silent generation failure "
            "(token budget, stop sequence, truncated prompt), not real strength"
        )
    return None


def annotate_suspect(row: dict, floor: float | None = None) -> dict:
    """Annotate a bench/eval row in place with ``suspect``/``suspect_reason``
    when any per-move legality signal it carries falls below the plausibility
    floor. Checks top-level ``legal_rate`` and one level of nested dicts
    (e.g. ``greedy``/``sampled``/``move_quality`` sub-dicts). Rows that carry
    no legality signal, or already carry an explicit ``suspect`` key, are
    left untouched. Returns the row for convenience."""
    if "suspect" in row:
        return row
    reasons: list[str] = []
    reason = legality_suspect(row.get("legal_rate"), floor)
    if reason:
        reasons.append(reason)
    for key, val in row.items():
        if isinstance(val, dict):
            reason = legality_suspect(val.get("legal_rate"), floor)
            if reason:
                reasons.append(f"{key}: {reason}")
    if reasons:
        row["suspect"] = True
        row["suspect_reason"] = "; ".join(reasons)
    return row


# ---------------------------------------------------------------------------
# Bench history (append-only; the ONLY thing non-owners may write)
# ---------------------------------------------------------------------------
def append_bench(run: str, row: dict, dir: str | None = None) -> dict:
    """Append one bench point to ``<run>.bench.jsonl``. Used by record_bench
    (inline benches) and by bench_watcher (async benches of SFT runs).

    Every appended row is passed through :func:`annotate_suspect`, so any
    legality signal implausibly low for a trained checkpoint is flagged in
    the jsonl itself (visible to trend tooling and humans).

    Rows are serialized with the NaN-safe dump: the bench jsonl is
    git-tracked and read by JS tooling (the learn artifact), and one bare
    ``NaN`` metric would make ``JSON.parse`` reject the line."""
    row = dict(row)
    annotate_suspect(row)
    row.setdefault("ts", _now_iso())
    row.setdefault("run", _slug(run))
    path = bench_log_path(run, dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(dumps_safe(row) + "\n")
    return row


def load_bench(run: str, dir: str | None = None) -> list[dict]:
    path = bench_log_path(run, dir)
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn tail line -- never crash a reader
    # Rows written before suspect-annotation existed carry no flag; annotate
    # at read time so display and trend treat old jsonl files the same way.
    for r in rows:
        annotate_suspect(r)
    rows.sort(key=lambda r: int(r.get("step", 0)))
    return rows


# ---------------------------------------------------------------------------
# Readers (status CLI, bench_watcher discovery, tests)
# ---------------------------------------------------------------------------
def load_run(run: str, dir: str | None = None) -> dict | None:
    doc = _read_json(doc_path(run, dir))
    if not doc or doc.get("schema") != SCHEMA:
        return None
    doc = enrich(doc, load_bench(run, dir))
    doc["lease"] = lease_info(doc["run"], dir)
    return doc


def _boot_id() -> str:
    """An id that changes when the machine (or container) restarts."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


def write_lane_pid(run: str, pid: int, cmd_hint: str = "",
                   dir: str | None = None) -> None:
    """Record which process owns a lane, so a dead one is recognised at once.

    A run doc alone cannot distinguish "another process is training this arm"
    from "a process WAS training this arm until the container was killed" for
    a full staleness window (20 min by default). That is exactly the case a
    reboot-resume hits, on every incomplete arm at once. The owning pid --
    stamped with the boot id, because pids repeat across restarts -- answers
    it immediately.
    """
    path = lane_pid_path(run, dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({
            "pid": int(pid),
            "boot": _boot_id(),
            "cmd": cmd_hint,
            "host": socket.gethostname(),
            "acquired_at": _now_iso(),
        }, f)
    os.replace(tmp, path)


def lane_pid_alive(run: str, dir: str | None = None) -> bool | None:
    """Is the recorded owner of this lane still running?

    ``True``/``False`` when we know; ``None`` when there is nothing to go on
    (no record, or a record from another machine) -- callers then fall back to
    document staleness.
    """
    rec = _read_json(lane_pid_path(run, dir))
    if not rec or not rec.get("pid"):
        return None
    if rec.get("boot") and rec["boot"] != _boot_id():
        return False               # written before a reboot: certainly dead
    proc = f"/proc/{int(rec['pid'])}"
    if not os.path.isdir(proc):
        return False
    hint = str(rec.get("cmd") or "")
    if hint:
        try:
            with open(f"{proc}/cmdline", "rb") as f:
                cmdline = f.read().decode("utf-8", "replace")
            if hint not in cmdline:
                return False       # pid was recycled by something unrelated
        except OSError:
            return False
    return True


# ---------------------------------------------------------------------------
# Single-writer lease (task #477)
# ---------------------------------------------------------------------------
# The bigger-base pilot briefly had TWO complete campaign process trees alive
# at once (a launcher restart while the old tree still ran). Both wrote the
# same run docs, the same per-game bench caches and the same rung log, each
# logging plausible progress -- only a manual process count caught it. The
# lease makes ownership explicit: creating a RunStatus (or calling
# acquire_lease directly) claims the run's lane-pid record; a second process
# that finds a LIVE owner gets a LeaseHeldError instead of silently
# interleaving, while a dead owner (reboot, reap, crash) is taken over so
# restart-resume keeps working exactly as before.


class LeaseHeldError(RuntimeError):
    """Another live process already owns this run's writer lease."""


def _default_cmd_hint() -> str:
    """A token that VERIFIABLY appears in this process's /proc cmdline (module
    or script basename), so a recycled pid is never mistaken for the owner.
    A hint that does not appear in our own cmdline would make the liveness
    check call US dead (e.g. ``python -m pkg`` sets argv[0] to a __main__.py
    path that never shows in the cmdline) -- return "" instead: no hint is a
    weaker check, a wrong hint is a broken one."""
    base = os.path.basename(sys.argv[0] or "")
    if base.endswith(".py"):
        base = base[:-3]
    if not base:
        return ""
    try:
        with open(f"/proc/{os.getpid()}/cmdline", "rb") as f:
            cmdline = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return base if base in cmdline else ""


def _is_self_or_ancestor(pid: int) -> bool:
    """Is ``pid`` this process or one of its ancestors?

    A campaign orchestrator holds the lease while its child trainers and
    bench subprocesses write the caches -- the whole tree is ONE writer.
    """
    if pid <= 0:
        return False
    cur = os.getpid()
    for _ in range(64):
        if cur == pid:
            return True
        if cur <= 1:
            return False
        try:
            with open(f"/proc/{cur}/status") as f:
                for line in f:
                    if line.startswith("PPid:"):
                        cur = int(line.split()[1])
                        break
                else:
                    return False
        except (OSError, ValueError):
            return False
    return False


def lease_info(run: str, dir: str | None = None) -> dict | None:
    """The current lease record enriched with liveness, for the status CLI:
    ``{pid, boot, cmd, host, acquired_at, alive, age_secs}`` or None."""
    path = lane_pid_path(run, dir)
    rec = _read_json(path)
    if not rec or not rec.get("pid"):
        return None
    rec = dict(rec)
    rec["alive"] = lane_pid_alive(run, dir)
    try:
        rec["age_secs"] = round(time.time() - os.path.getmtime(path), 1)
    except OSError:
        rec["age_secs"] = None
    return rec


def _lease_held_by_other(run: str, dir: str | None = None) -> dict | None:
    """The live foreign owner's lease record, or None when this process (or
    its ancestry) may write. Shared by acquire_lease / assert_lease_owner."""
    if lane_pid_alive(run, dir) is not True:
        return None  # no record, dead owner, or unknowable -> not a blocker
    rec = _read_json(lane_pid_path(run, dir)) or {}
    pid = int(rec.get("pid") or 0)
    if _is_self_or_ancestor(pid):
        return None
    return rec


def _lease_msg(run: str, rec: dict, dir: str | None = None) -> str:
    return (
        f"run {run!r} already has a LIVE writer: pid {rec.get('pid')} "
        f"({rec.get('cmd') or '?'}) on {rec.get('host') or '?'} since "
        f"{rec.get('acquired_at') or '?'}. A second writer would interleave "
        "results and corrupt the run. Stop that process first (or wait for "
        f"it to exit); a dead owner is taken over automatically. Lease file: "
        f"{lane_pid_path(run, dir)}"
    )


def acquire_lease(run: str, cmd_hint: str | None = None,
                  dir: str | None = None) -> dict:
    """Claim the single-writer lease for ``run``.

    * live foreign owner  -> raise :class:`LeaseHeldError` (clear message)
    * owner is this process or an ancestor -> keep the existing lease
      (the tree already owns the run; don't demote the root owner)
    * dead / absent owner -> take over (loudly when there was a corpse),
      writing pid + boot id + cmd hint + hostname

    The check-and-claim is ATOMIC: it runs under an exclusive flock on a
    sidecar ``<lease>.lock`` file, so two processes launched simultaneously
    against a free/dead lease serialize -- the first writes its pid, the
    second re-reads, finds a LIVE foreign owner and gets LeaseHeldError.
    Without the lock both would pass the check and both would write (the
    classic check-then-act race this lease exists to prevent). flock is
    sufficient because contention is only meaningful on one host: a lease
    from another machine is unknowable (``lane_pid_alive`` returns None) and
    never treated as a blocker anyway. The claimed record (pid + boot id) is
    the owner token: every protected write re-reads it via
    :func:`assert_lease_owner`, and only the recorded live tree passes.
    """
    run = _slug(run)
    path = lane_pid_path(run, dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".lock", "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        other = _lease_held_by_other(run, dir)
        if other is not None:
            raise LeaseHeldError(_lease_msg(run, other, dir))
        rec = _read_json(path) or {}
        pid = int(rec.get("pid") or 0)
        if pid and pid != os.getpid() and _is_self_or_ancestor(pid) \
                and lane_pid_alive(run, dir) is True:
            return rec  # an ancestor holds it: the tree is one writer
        if pid and lane_pid_alive(run, dir) is False:
            print(
                f"[run_status] {run}: taking over a stale lease (pid {pid} on "
                f"{rec.get('host') or '?'} is dead) -- resume continues.",
                flush=True,
            )
        write_lane_pid(run, os.getpid(),
                       cmd_hint if cmd_hint is not None else _default_cmd_hint(),
                       dir)
        return _read_json(path) or {}


def handoff_lease(run: str, child_pid: int, cmd_hint: str = "",
                  dir: str | None = None) -> None:
    """Atomically hand the lease to a just-spawned child process.

    Lane schedulers spawn the real writer as a subprocess and record ITS pid.
    A bare ``write_lane_pid`` would overwrite a live foreign owner without
    checking; this variant runs under the same flock as :func:`acquire_lease`
    and refuses (``LeaseHeldError``) when a live owner outside this tree --
    and different from the child itself -- holds the run.
    """
    run = _slug(run)
    path = lane_pid_path(run, dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".lock", "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        rec = _read_json(path) or {}
        pid = int(rec.get("pid") or 0)
        if pid and pid != int(child_pid) and not _is_self_or_ancestor(pid) \
                and lane_pid_alive(run, dir) is True:
            raise LeaseHeldError(_lease_msg(run, rec, dir))
        write_lane_pid(run, int(child_pid), cmd_hint, dir)


def assert_lease_owner(run: str, dir: str | None = None) -> None:
    """Refuse an append-only write from a non-owner.

    Raises :class:`LeaseHeldError` when a live process OUTSIDE this process's
    ancestry holds the lease for ``run``: two trees appending to one rung log
    or per-game cache would silently mix two models' games into one result.
    No lease / dead owner / own tree -> allowed (resume must keep working).
    """
    run = _slug(run)
    other = _lease_held_by_other(run, dir)
    if other is not None:
        raise LeaseHeldError(
            "REFUSING append-only write: " + _lease_msg(run, other, dir))


def load_all(dir: str | None = None, include_bench: bool = True) -> list[dict]:
    d = runs_dir(dir)
    if not os.path.isdir(d):
        return []
    out = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        doc = _read_json(os.path.join(d, name))
        if not doc or doc.get("schema") != SCHEMA:
            continue
        history = load_bench(doc["run"], dir) if include_bench else []
        doc = enrich(doc, history)
        doc["lease"] = lease_info(doc["run"], dir)
        out.append(doc)
    return out


def enrich(doc: dict, history: list[dict]) -> dict:
    """Join a doc with its bench history and derive the read-side fields:
    bench, trend, next_bench_step, age_secs, stale."""
    doc = dict(doc)
    doc["bench"] = history
    doc["trend"] = bench_trend(history)
    doc["next_bench_step"] = next_bench_step(doc, history)
    doc["bench_overdue"] = bench_overdue(doc)
    ts = doc.get("updated_ts")
    age = (time.time() - float(ts)) if isinstance(ts, (int, float)) else None
    doc["age_secs"] = round(age, 1) if age is not None else None
    doc["stale"] = bool(
        doc.get("state") == "running" and age is not None and age > STALE_SECS
    )
    return doc


def _rate(row: dict, key: str) -> float | None:
    m = row.get(key)
    if isinstance(m, dict) and isinstance(m.get("completion_rate"), (int, float)):
        return float(m["completion_rate"])
    return None


def bench_trend(history: list[dict]) -> str:
    """Trend of the primary strength signal over recent bench points.

    Primary = sampled completion (the policy the app ships) when the latest
    point has it, else greedy. Labels: "improving" / "flat" / "dipping"
    (one decline -- could be noise) / "degrading" (2+ consecutive declines --
    the standard stop-the-run signal) / "n/a" (fewer than 2 points).

    Suspect points (see :func:`annotate_suspect`) are excluded: a corrupted
    eval must not fake a "degrading" trend or mask a real one.
    """
    history = [r for r in history if not r.get("suspect")]
    if not history:
        return "n/a"
    key = "sampled" if _rate(history[-1], "sampled") is not None else "greedy"
    vals = [v for r in history if (v := _rate(r, key)) is not None]
    if len(vals) < 2:
        return "n/a"
    eps = 1e-9
    declines, i = 0, len(vals) - 1
    while i > 0 and vals[i] < vals[i - 1] - eps:
        declines += 1
        i -= 1
    if declines >= 2:
        return "degrading"
    if declines == 1:
        return "dipping"
    if vals[-1] > vals[-2] + eps:
        return "improving"
    return "flat"


def next_bench_step(doc: dict, history: list[dict]) -> int | None:
    """The next step at which this run is due a benchmark, or None (no in-run
    benches configured, run not running, or nothing left before the final
    end-of-run benchmark)."""
    every = int(doc.get("bench_every") or 0)
    if every <= 0 or doc.get("state") != "running":
        return None
    benched = [int(r["step"]) for r in history if isinstance(r.get("step"), int)]
    if not benched:
        return int(doc.get("step") or 0)  # never benched: due now
    nxt = max(benched) + every
    total = doc.get("total_steps")
    if isinstance(total, int) and total > 0 and nxt > total:
        return None
    return nxt


# How many bench strides a run may advance past its due point before readers
# flag the watcher as probably dead. One stride late is normal (a point takes
# minutes and the trainer keeps stepping); >2 strides means benches stopped
# landing while training advanced -- the dual of the stale-"failed" failure:
# the run is fine, the *watcher* silently died (reaped, container restart).
BENCH_OVERDUE_STRIDES = 2


def bench_overdue(doc: dict) -> str | None:
    """Return a human-readable warning when a running run's step has passed
    ``next_bench_step`` by more than ``BENCH_OVERDUE_STRIDES`` x bench_every
    (benches should be landing but are not), else None. Requires an enriched
    ``next_bench_step`` on the doc (call after :func:`next_bench_step`)."""
    if doc.get("state") != "running":
        return None
    every = int(doc.get("bench_every") or 0)
    nxt, step = doc.get("next_bench_step"), doc.get("step")
    if every <= 0 or not isinstance(nxt, int) or not isinstance(step, int):
        return None
    if not doc.get("bench"):
        # Never benched: next_bench_step is defined as the *current* step
        # ("due now"), so the run can never fall "behind" it -- a watcher that
        # died before the very first point would otherwise stay silent for the
        # whole run. Flag once the run is well past where the first point
        # should have landed (~first stride + the usual overdue allowance).
        if step <= (BENCH_OVERDUE_STRIDES + 1) * every:
            return None  # freshly started: the first bench is simply due now
        return (
            f"benches overdue: step {step:,} but NO bench has ever landed "
            f"(first was due by @{every:,}, bench_every={every:,}) "
            "-- is the watcher running?"
        )
    behind = step - nxt
    if behind <= BENCH_OVERDUE_STRIDES * every:
        return None
    return (
        f"benches overdue: step {step:,} is {behind:,} steps past the next "
        f"bench due @{nxt:,} (> {BENCH_OVERDUE_STRIDES}x bench_every={every:,}) "
        "-- is the watcher running?"
    )
