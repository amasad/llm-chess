"""
campaign_resume -- reboot-proof resume shared by chunked training campaigns
===========================================================================

Workflow reboots (any package install restarts ALL workflows) killed the
R1-Zero campaign 5+ times mid-run. Two fixes saved it, and they belong to
every chunked campaign, not just that one:

1. **Step-level resume**: a ``steps_done`` counter in the campaign's JSON
   state sidecar, advanced only when a *training checkpoint actually exists*
   for that step. A rebooted campaign resumes at the first un-checkpointed
   step instead of redoing the whole chunk.

   Orchestrators that drive a trainer subprocess-style (``vote_campaign``
   calling :func:`rl_train.main`) export :data:`STATE_FILE_ENV` so the trainer
   can bump the shared sidecar via :func:`record_steps_done` at each
   checkpoint save; orchestrators that own their step loop
   (``r1zero_campaign``) update the sidecar directly.

2. **Greedy bench-half caching**: a 50+50 wide bench takes 1-2 hours; a
   reboot between the greedy and sampled halves used to redo both. The
   finished greedy half is cached to disk keyed by the *trailing checkpoint
   name* -- every resumed session re-saves sampler checkpoints under a fresh
   session UUID (River) or a fresh random suffix (Tinker), so the full URI is
   NOT a stable key, but the name of the same trained weights is stable
   within an attempt.

All sidecar writes are atomic (tmp + ``os.replace``) -- pointer-file torn
writes have reached git before (see memory: pointer-file-torn-writes).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict

from chess_trainer.pointer_file import write_json_atomic

# Exported by an orchestrator so the trainer it drives (in-process or child)
# can bump ``steps_done`` in the shared campaign sidecar at checkpoint saves.
STATE_FILE_ENV = "CAMPAIGN_STATE_FILE"


# ---------------------------------------------------------------------------
# Campaign state sidecar (steps_done + arbitrary campaign bookkeeping)
# ---------------------------------------------------------------------------
def load_state(path: str) -> dict:
    """Load the campaign sidecar; missing or unreadable => fresh ``{}``.

    A corrupt sidecar (torn write that somehow survived the atomic replace,
    e.g. a hand edit) must not brick the campaign: a valid-prefix-plus-garbage
    file is recovered with a loud warning; anything worse degrades to a fresh
    start, loudly."""
    if os.path.exists(path):
        try:
            with open(path) as f:
                text = f.read()
        except OSError as e:
            print(f"[campaign_resume] WARNING: unreadable state sidecar {path} "
                  f"({type(e).__name__}: {e}) -- starting fresh")
            return {}
        try:
            return json.loads(text)
        except ValueError:
            pass
        try:
            obj, end = json.JSONDecoder().raw_decode(text)
        except ValueError as e:
            print(f"[campaign_resume] WARNING: unreadable state sidecar {path} "
                  f"({type(e).__name__}: {e}) -- starting fresh")
            return {}
        print(f"[campaign_resume] WARNING: state sidecar {path} had "
              f"{len(text) - end} bytes of trailing garbage after a valid JSON "
              "document -- recovered the valid prefix")
        return obj if isinstance(obj, dict) else {}
    return {}


def save_state(path: str, state: dict) -> None:
    """Atomically write the campaign sidecar (unique tmp + fsync + rename)."""
    write_json_atomic(path, state)


def record_steps_done(steps_done: int, path: str | None = None) -> None:
    """Advance ``steps_done`` in the campaign sidecar (monotonic, never back).

    Call this from a trainer *right after* a training checkpoint for the step
    is durably saved -- the counter's contract is "this many steps are
    resumable", not "this many steps were attempted". No-op when no sidecar
    is configured (standalone trainer runs).
    """
    path = path or os.environ.get(STATE_FILE_ENV, "")
    if not path:
        return
    state = load_state(path)
    if steps_done > int(state.get("steps_done", 0)):
        state["steps_done"] = steps_done
        save_state(path, state)


def first_step(steps_done: int, chunk_idx: int, chunk_steps: int) -> int:
    """Steps of chunk ``chunk_idx`` (0-based) already trained before a reboot.

    Returns 0..chunk_steps: how far into this chunk the resumable frontier
    sits, so the campaign continues at the first missing step instead of
    redoing the chunk."""
    return min(chunk_steps, max(0, int(steps_done) - chunk_idx * chunk_steps))


# ---------------------------------------------------------------------------
# Greedy bench-half disk cache (keyed by trailing checkpoint NAME)
# ---------------------------------------------------------------------------
def _ckpt_name(ckpt: str | None) -> str:
    """The stable trailing name of a checkpoint URI (session UUIDs / random
    sampler suffixes change on every resume; the name of the same trained
    weights does not)."""
    return (ckpt or "BASE").rstrip("/").rsplit("/", 1)[-1]


def load_bench_half(cache_path: str, ckpt: str | None) -> dict | None:
    """The cached finished bench half for ``ckpt``, or None on miss/mismatch."""
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path) as f:
            cached = json.load(f)
    except (OSError, ValueError):
        return None
    if _ckpt_name(str(cached.get("ckpt", ""))) != _ckpt_name(ckpt):
        return None
    return cached


def save_bench_half(cache_path: str, ckpt: str | None, payload: dict) -> None:
    """Persist a finished bench half (atomic), keyed by checkpoint."""
    write_json_atomic(cache_path, {"ckpt": ckpt or "BASE", **payload})


def clear_bench_half(cache_path: str) -> None:
    """Consume the cache once the full bench pair has landed."""
    try:
        os.remove(cache_path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Per-game bench cache (append-only JSONL, keyed by trailing checkpoint NAME)
# ---------------------------------------------------------------------------
# The whole-half cache above only lands when a full 50-game half finishes; a
# platform restart at game 23/50 used to throw away ~1 hour of inference and
# restart the half from game 1. These helpers persist each finished game as
# one JSONL line so a rebooted bench resumes at the first *unplayed* game.
#
# File layout: line 1 is a header ``{"ckpt": <name>}``; each following line is
# one finished game's JSON-safe record. A ckpt-name mismatch or an unreadable
# header is a miss (fresh start); a torn trailing line (the reboot hit mid-
# append) is dropped and every valid line before it is kept.
def load_bench_games(path: str, ckpt: str | None) -> list[dict]:
    """Finished-game records cached for ``ckpt``, oldest first ([] on miss)."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    if not lines:
        return []
    try:
        header = json.loads(lines[0])
    except ValueError:
        return []
    if not isinstance(header, dict) or (
            _ckpt_name(str(header.get("ckpt", ""))) != _ckpt_name(ckpt)):
        return []
    games: list[dict] = []
    for line in lines[1:]:
        try:
            rec = json.loads(line)
        except ValueError:
            print(f"[campaign_resume] WARNING: dropped a torn trailing game "
                  f"record in {path} (kept {len(games)} valid games)")
            break
        if isinstance(rec, dict):
            games.append(rec)
    return games


def rewrite_bench_games(path: str, ckpt: str | None, games: list[dict]) -> None:
    """Atomically rewrite the per-game cache to exactly ``games``.

    The lockstep bench resumes at the last complete *wave* boundary, so a
    reboot that landed mid-wave leaves stale trailing records in the file.
    Without truncating them, the resumed run appends the replayed wave *after*
    the stale records, and a second restart would replay the stale ones and
    shift every later game (wrong outcomes restored). Rewriting to the
    validated prefix before continuing keeps the file == accepted records.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps({"ckpt": ckpt or "BASE"}) + "\n")
        for rec in games:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_bench_game(path: str, ckpt: str | None, game: dict,
                      owner_run: str | None = None) -> None:
    """Append one finished game's record (writes the ckpt header first when
    the file is new; each append is flushed + fsynced so at most the game in
    flight is lost to a reboot).

    ``owner_run``: when given, the append is refused (LeaseHeldError) if a
    LIVE process outside this process's ancestry holds that run's writer
    lease -- two process trees appending to one per-game cache or rung log
    would silently mix two models' games into one result (task #477).
    """
    if owner_run:
        from chess_trainer import run_status

        run_status.assert_lease_owner(owner_run)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write(json.dumps({"ckpt": ckpt or "BASE"}) + "\n")
        f.write(json.dumps(game) + "\n")
        f.flush()
        os.fsync(f.fileno())


def clear_bench_games(path: str) -> None:
    """Consume the per-game cache (half finished, or the whole pair landed)."""
    try:
        os.remove(path)
    except OSError:
        pass


def bench_games_archive_path(path: str) -> str:
    """The archive twin of a per-game cache path.

    ``<x>.games.jsonl`` -> ``<x>.games.archive.jsonl`` (any other name gets a
    plain ``.archive.jsonl`` suffix). The archive lives next to the run's
    bench artifacts and is never read by the resume path -- load_bench_games
    only ever sees the live file."""
    suffix = ".games.jsonl"
    if path.endswith(suffix):
        return path[: -len(suffix)] + ".games.archive.jsonl"
    return path + ".archive.jsonl"


def _read_games_file(path: str) -> tuple[str | None, list[dict]]:
    """(header ckpt name or None, valid game records) of a games JSONL.
    Torn trailing lines are dropped; a missing/unreadable file is (None, [])."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return None, []
    if not lines:
        return None, []
    try:
        header = json.loads(lines[0])
    except ValueError:
        return None, []
    if not isinstance(header, dict):
        return None, []
    recs: list[dict] = []
    for line in lines[1:]:
        try:
            rec = json.loads(line)
        except ValueError:
            break  # torn trailing line
        if isinstance(rec, dict):
            recs.append(rec)
    return str(header.get("ckpt", "")), recs


def archive_bench_games(path: str) -> None:
    """Retire the per-game cache into its archive instead of deleting it
    (task #380: bench draws/losses must stay explainable after the run).

    Task #400: the archive is **merged, not replaced**. A reaped-and-resumed
    bench archives more than once for the same checkpoint (or resumes with
    only post-restart games in the live cache); a plain ``os.replace`` threw
    away every game archived before the restart -- the hang-arm bench of task
    #386 finished 50 games but its archive held 1, so ``bench_forensics``
    could not tally conversion for that arm. Records are now deduped by
    ``game_index`` (falling back to file position for pre-#400 records), the
    live cache winning ties, so the final archive covers every game of the
    run. An archive for a *different* checkpoint name is still replaced --
    stale games must never mix into a new bench's forensics.

    Resume semantics are identical to :func:`clear_bench_games`: the live
    cache is gone afterwards and can never leak into a future bench. No-op
    when the live cache does not exist (e.g. a half restored entirely from
    the whole-half cache never wrote per-game records)."""
    if not os.path.exists(path):
        return
    dest = bench_games_archive_path(path)
    try:
        live_ckpt, live = _read_games_file(path)
        if live_ckpt is None:
            live_ckpt, live = "", []
        merged: dict[int, dict] = {}
        if os.path.exists(dest):
            old_ckpt, old = _read_games_file(dest)
            if old_ckpt is not None and _ckpt_name(old_ckpt) == _ckpt_name(live_ckpt):
                for pos, rec in enumerate(old):
                    merged[int(rec.get("game_index", pos))] = rec
        kept_prior = len(merged)
        for pos, rec in enumerate(live):
            merged[int(rec.get("game_index", pos))] = rec
        games = [merged[i] for i in sorted(merged)]
        tmp = dest + ".tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps({"ckpt": live_ckpt or "BASE"}) + "\n")
            for rec in games:
                f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        os.remove(path)
        note = (f" (merged with {kept_prior} previously archived game(s))"
                if kept_prior else "")
        print(f"[campaign_resume] archived {len(games)} per-game bench "
              f"record(s) -> {dest}{note}")
    except OSError as e:
        # Archiving is best-effort bookkeeping; never let it fail a finished
        # bench. Fall back to the old consume-on-success behavior, loudly.
        print(f"[campaign_resume] WARNING: could not archive {path} -> {dest} "
              f"({type(e).__name__}: {e}) -- clearing instead")
        clear_bench_games(path)


def report_to_cache(report) -> dict:
    """A CompletionReport as a JSON-safe payload (see :func:`report_from_cache`)."""
    return {"report": asdict(report)}


def report_from_cache(cached: dict):
    """Rehydrate the CompletionReport stored by :func:`report_to_cache`."""
    from chess_trainer.completion_benchmark import CompletionReport

    return CompletionReport(**cached["report"])
