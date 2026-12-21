"""
status -- the one command that answers "where are my training runs?"
=====================================================================

::

    PYTHONPATH=chess-trainer python -m chess_trainer.status              # all runs
    PYTHONPATH=chess-trainer python -m chess_trainer.status --run NAME   # detail + bench history
    PYTHONPATH=chess-trainer python -m chess_trainer.status --watch 60 --for 280
    PYTHONPATH=chess-trainer python -m chess_trainer.status --json

Reads the standard run docs + bench histories written via :mod:`run_status`
(see that module for the contract) and shows, per run:

* state (RUNNING / DONE / FAILED, or STALE? when a "running" doc has not
  been written recently -- usually a reaped process),
* progress -- ``step X/Y (pct%)`` -- plus ETA and freshness of the last write,
* the trainer's latest metrics (loss / legal_rate / ...),
* the latest benchmark (greedy + sampled completion), the trend over recent
  bench points, and the next step a benchmark is due,
* and, for a parallel A/B campaign, every one of its live LANES -- the arms
  training, benching and being rated -- folded under the campaign that owns
  them (a run doc gets a ``campaign``/``lane`` tag from the scheduler that
  launched it).

Monitoring etiquette (for agents): poll THIS command -- at most one call per
~5 minutes, using ``--watch 60 --for 280`` so a single shell invocation
streams a few frames -- instead of ad-hoc one-liners against raw JSON files.
"""

from __future__ import annotations

import argparse
import json
import time

from chess_trainer import run_status


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_age(secs: float | None) -> str:
    if secs is None:
        return "?"
    if secs < 90:
        return f"{secs:.0f}s"
    if secs < 5400:
        return f"{secs / 60:.0f}m"
    return f"{secs / 3600:.1f}h"


def _fmt_eta(hours: float | None) -> str:
    if hours is None:
        return "?"
    if hours < 1:
        return f"{hours * 60:.0f}m"
    if hours < 48:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def _fmt_rate(x) -> str:
    return f"{x:.0%}" if isinstance(x, (int, float)) else "-"


def _bench_cell(m) -> str | None:
    """One policy's bench metrics as 'NN% score S.SS mfp P'."""
    if not isinstance(m, dict):
        return None
    bits = [_fmt_rate(m.get("completion_rate"))]
    if isinstance(m.get("match_score"), (int, float)):
        bits.append(f"score {m['match_score']:.2f}")
    if isinstance(m.get("median_forfeit_ply"), (int, float)):
        bits.append(f"mfp {m['median_forfeit_ply']:g}")
    if isinstance(m.get("blunder_rate"), (int, float)):
        sev = m.get("severe_blunder_rate")
        sev_s = f"/{sev:.0%}" if isinstance(sev, (int, float)) else ""
        bits.append(f"bl {m['blunder_rate']:.0%}{sev_s}")
    return " ".join(bits)


def _lane_line(doc: dict) -> str:
    """One campaign lane on a single line, indented under its campaign.

    A parallel campaign fans out into per-arm lanes (train / bench / rate),
    each with its own run doc. Shown flat, a campaign looks dead (its own doc
    just says "train_lanes") or half-running (only some arms visible); shown
    folded, one glance answers "what is this campaign doing right now".
    """
    state = "STALE?" if doc.get("stale") else str(doc.get("state", "?")).upper()
    step, total = doc.get("step"), doc.get("total_steps")
    if isinstance(step, int) and isinstance(total, int) and total:
        prog = f"{step:,}/{total:,} ({doc.get('pct', 0.0):.0f}%)"
    elif isinstance(step, int):
        prog = f"step {step:,}"
    else:
        prog = "-"
    lane = doc.get("lane") or doc.get("run", "?")
    line = f"    - {lane:<24} {state:<7} {prog}"
    if doc.get("state") == "running":
        line += f"  eta {_fmt_eta(doc.get('eta_hours'))}"
    line += f"  upd {_fmt_age(doc.get('age_secs'))} ago"
    hist = doc.get("bench") or []
    if hist:
        cell = _bench_cell(hist[-1].get("sampled")) or _bench_cell(
            hist[-1].get("greedy"))
        if cell:
            line += f"  | bench @{hist[-1].get('step', 0):,}: {cell}"
    if doc.get("error"):
        line += f"  | error: {str(doc['error'])[:60]}"
    return line


def format_run(doc: dict, verbose: bool = False,
               lanes: list[dict] | None = None) -> list[str]:
    state = str(doc.get("state", "?")).upper()
    if doc.get("stale"):
        state = "STALE?"
    step, total = doc.get("step"), doc.get("total_steps")
    if isinstance(step, int) and isinstance(total, int) and total:
        prog = f"step {step:,}/{total:,} ({doc.get('pct', 0.0):.1f}%)"
    elif isinstance(step, int):
        prog = f"step {step:,}"
    else:
        prog = "step ?"

    line = f"{doc.get('run', '?'):<20} {doc.get('kind', '?'):<5} {state:<8} {prog}"
    if doc.get("state") == "running":
        line += f"  eta {_fmt_eta(doc.get('eta_hours'))}"
        # Throughput in batch-size-independent units (steps/hour misleads when
        # the batch size changes between runs).
        m = doc.get("metrics") or {}
        if isinstance(m.get("examples_per_hour"), (int, float)):
            line += f"  {m['examples_per_hour']:,.0f} ex/h"
        if isinstance(m.get("tokens_per_hour"), (int, float)):
            line += f"  {m['tokens_per_hour']:,.0f} tok/h"
    line += f"  upd {_fmt_age(doc.get('age_secs'))} ago"
    if doc.get("phase"):
        line += f"  [{doc['phase']}]"
    lines = [line]

    # Single-writer lease: answers "is something else already writing this?"
    # without ps. Only worth a line when it says something non-obvious --
    # a live owner (with who), or a dead owner on a still-"running" doc.
    lease = doc.get("lease")
    if isinstance(lease, dict):
        if lease.get("alive") is True:
            lines.append(
                f"  writer: pid {lease.get('pid')} ({lease.get('cmd') or '?'}) "
                f"on {lease.get('host') or '?'} LIVE "
                f"since {lease.get('acquired_at') or '?'}"
            )
        elif lease.get("alive") is False and doc.get("state") == "running":
            lines.append(
                f"  writer: pid {lease.get('pid')} ({lease.get('cmd') or '?'}) "
                "DEAD -- lease is stale; a restart will take it over"
            )

    metrics = doc.get("metrics") or {}
    if metrics:
        kv = "  ".join(f"{k}={v}" for k, v in list(metrics.items())[:6])
        if isinstance(doc.get("sessions"), int) and doc["sessions"] > 1:
            kv += f"  sessions={doc['sessions']}"
        lines.append(f"  {kv}")

    hist = doc.get("bench") or []
    if hist:
        last = hist[-1]
        parts = [f"bench @{last.get('step', 0):,}:"]
        g, s = _bench_cell(last.get("greedy")), _bench_cell(last.get("sampled"))
        if g:
            parts.append(f"greedy {g}")
        if s:
            parts.append(f"| sampled {s}" if g else f"sampled {s}")
        # Harness-assisted rows (value-argmax lane) are a separate policy
        # class: label them so they never read as raw-legality numbers.
        v = _bench_cell(last.get("value_argmax"))
        if v:
            pc = last.get("policy_class") or "harness-assisted"
            parts.append(f"| [{pc}] {v}")
        if last.get("suspect"):
            parts.append("| !! SUSPECT")
        parts.append(f"| trend {doc.get('trend', 'n/a')}")
        if doc.get("state") == "running":
            nb = doc.get("next_bench_step")
            if nb is not None:
                due = isinstance(step, int) and step >= nb
                parts.append(f"| next @{nb:,}" + (" (due)" if due else ""))
            elif doc.get("bench_every"):
                parts.append("| next: at end of run")
        lines.append("  " + " ".join(parts))
        if last.get("suspect"):
            lines.append(f"  !! SUSPECT bench: {last.get('suspect_reason', 'no reason recorded')}")
    elif doc.get("state") == "running":
        every = doc.get("bench_every") or 0
        if every:
            lines.append(f"  bench: none yet (every {every:,} steps; first is due now)")
        else:
            lines.append("  bench: none in-run (bench_every=0 -- end-of-run bench only)")

    if doc.get("bench_overdue"):
        lines.append(f"  !! {doc['bench_overdue']}")

    if doc.get("error"):
        lines.append(f"  error: {doc['error']}")

    if verbose:
        for key in ("started_at", "finished_at", "sessions", "bench_every",
                    "state_path", "sampler_path", "checkpoint_id", "note"):
            if doc.get(key) is not None:
                lines.append(f"  {key}: {doc[key]}")
        if hist:
            lines.append("  bench history (last 12):")
            for r in hist[-12:]:
                g = _bench_cell(r.get("greedy")) or "-"
                s = _bench_cell(r.get("sampled")) or "-"
                extra = ""
                v = _bench_cell(r.get("value_argmax"))
                if v:
                    extra = f" [{r.get('policy_class', 'harness-assisted')}] {v}"
                lines.append(
                    f"    step {r.get('step', 0):>8,}  greedy {g:<26} "
                    f"sampled {s:<26} [{r.get('source', '?')}] {r.get('ts', '')}{extra}"
                )
                if r.get("suspect"):
                    lines.append(
                        f"      !! SUSPECT: {r.get('suspect_reason', 'no reason recorded')}"
                    )

    if lanes:
        live = sum(1 for d in lanes if d.get("state") == "running"
                   and not d.get("stale"))
        done = sum(1 for d in lanes if d.get("state") == "done")
        bad = sum(1 for d in lanes if d.get("state") == "failed"
                  or d.get("stale"))
        lines.append(f"  lanes: {live} running, {done} done"
                     + (f", {bad} failed/stale" if bad else "")
                     + f" (of {len(lanes)})")
        lines.extend(_lane_line(d) for d in lanes)
    return lines


def split_lanes(docs: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Split run docs into top-level runs and ``{campaign: [lane docs]}``.

    A lane doc carries ``campaign`` (set from ``RUN_CAMPAIGN`` by whichever
    scheduler launched it). Lanes only fold away when their campaign's own doc
    is present -- an orphan lane stays top-level, because hiding a running run
    is strictly worse than showing it twice.
    """
    known = {d.get("run") for d in docs}
    lanes: dict[str, list[dict]] = {}
    folded: set[int] = set()
    for d in docs:
        c = (d.get("campaign") or "").strip()
        if c and c != d.get("run") and c in known:
            lanes.setdefault(c, []).append(d)
            folded.add(id(d))
    for group in lanes.values():
        group.sort(key=lambda d: str(d.get("lane") or d.get("run") or ""))
    return [d for d in docs if id(d) not in folded], lanes


def render(args) -> str:
    all_docs = run_status.load_all(args.dir)
    docs, lanes = split_lanes(all_docs)
    if args.run:
        docs = [d for d in docs if d.get("run") == args.run]
        if not docs:
            # The named run may itself be one of a campaign's lanes.
            docs = [d for d in all_docs if d.get("run") == args.run]
            lanes = {}
        if not docs:
            return (
                f"No run named {args.run!r} in {run_status.runs_dir(args.dir)}\n"
                "Runs present: "
                + (", ".join(d["run"] for d in all_docs) or "(none)")
            )

    def live(d: dict) -> bool:
        # A campaign whose own doc is parked in a scheduler loop is still very
        # much alive if any of its lanes is running.
        return (d.get("state") == "running"
                or any(x.get("state") == "running"
                       for x in lanes.get(d.get("run", ""), [])))

    active = [d for d in docs if live(d)]
    rest = [d for d in docs if not live(d)]
    key = lambda d: -(d.get("updated_ts") or 0)  # noqa: E731
    active.sort(key=key)
    rest.sort(key=key)
    if not (args.all or args.run):
        rest = rest[:4]  # recent history only; --all for everything

    header = (
        f"Training runs -- {run_status.runs_dir(args.dir)} -- "
        f"{time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}"
    )
    if not docs:
        return header + "\n  (no standardized runs found -- trainers report here once started)"
    blocks = ["\n".join(format_run(d, verbose=bool(args.run),
                                   lanes=lanes.get(d.get("run", ""))))
              for d in active + rest]
    hidden = len(docs) - len(active) - len(rest)
    if hidden > 0:
        blocks.append(f"(+{hidden} older finished run(s) -- use --all)")
    return header + "\n\n" + "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m chess_trainer.status",
        description="Standardized training-run status (see chess_trainer/run_status.py).",
    )
    p.add_argument("--run", help="show one run in detail (with bench history)")
    p.add_argument("--dir", help="override the runs directory (default: RUN_STATUS_DIR or standard)")
    p.add_argument("--json", action="store_true", help="machine-readable dump of the joined docs")
    p.add_argument("--all", action="store_true", help="include all finished runs, not just recent ones")
    p.add_argument("--watch", type=float, metavar="SECS", help="reprint every SECS seconds")
    p.add_argument("--for", dest="for_secs", type=float, metavar="SECS",
                   help="with --watch: exit after this many seconds (fits one shell call)")
    args = p.parse_args(argv)

    def emit() -> None:
        if args.json:
            docs = run_status.load_all(args.dir)
            if args.run:
                docs = [d for d in docs if d.get("run") == args.run]
            print(json.dumps(docs, indent=2), flush=True)
        else:
            print(render(args), flush=True)

    if args.watch:
        deadline = time.time() + args.for_secs if args.for_secs else None
        while True:
            emit()
            if deadline is not None and time.time() + args.watch > deadline:
                return 0
            try:
                time.sleep(args.watch)
            except KeyboardInterrupt:
                return 0
            print("-" * 72, flush=True)
    else:
        emit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
