"""
conversion_verdict -- decide the conversion-RL lane the way promotion is decided
=================================================================================

Task #411's chunk is judged on *finishing*, not on the wide bench's greedy or
sampled completion axes. This script assembles the comparison for two
checkpoints (the RL child and its SFT parent) from artifacts that already
exist, so the verdict is reproducible and nothing is measured twice:

1. **Always-score wide bench headline** -- read from each checkpoint's
   ``widebench_argmax*`` run doc (the policy the app actually ships).
2. **Conversion metrics** -- ``bench_forensics.conversion_stats`` replayed over
   the bench's archived games: engine-free, one shared primitive with the audit
   (never a second conversion counter).
3. **Blunder rate by pre-move eval bucket** -- the Stockfish half, via the audit
   pipeline: bench games are reshaped into audit games
   (``conversion_corpus.games_from_archives``), analysed with the audit's cached
   depth-N pass, and summarised with ``lichess_audit.game_facts`` /
   ``summarise``. This is the "worst when crushing" number the lane targets.

Usage::

    PYTHONPATH=chess-trainer python chess-trainer/scripts/conversion_verdict.py \
        --parent commscale5_sft-3e25da17 --child convrl_rl-xxxxxxxx [--arm guards]

Writes ``artifacts/runs/conversion_verdict.json`` and prints the table. It is
read-only with respect to every input (archives, run docs, analysis cache).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chess_trainer import bench_forensics, conversion_corpus, lichess_audit  # noqa: E402

ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
RUNS = os.path.join(ART, "runs")
OUT = os.path.join(RUNS, "conversion_verdict.json")


def _archive(ckpt: str, arm: str) -> str | None:
    """The always-score bench's archived games for one checkpoint."""
    for pattern in (
        f"widebench_argmax{'_' + arm if arm else ''}_{ckpt}.greedy.json.games.archive.jsonl",
        f"widebench_argmax*_{ckpt}.greedy.json.games.archive.jsonl",
    ):
        hits = sorted(glob.glob(os.path.join(RUNS, pattern)))
        if hits:
            return hits[-1]
    return None


def _run_doc(ckpt: str, arm: str) -> dict | None:
    for pattern in (
        f"widebench_argmax{'_' + arm if arm else ''}_{ckpt}.json",
        f"widebench_argmax*_{ckpt}.json",
    ):
        hits = sorted(glob.glob(os.path.join(RUNS, pattern)))
        if hits:
            with open(hits[-1]) as f:
                return json.load(f)
    return None


def _headline(doc: dict | None) -> dict:
    """The wide bench's own summary line (recorded, but not what decides)."""
    if not doc:
        return {}
    bench = doc.get("last_bench") or {}
    out = {"run": doc.get("run"), "note": doc.get("note")}
    for axis in ("greedy", "sampled"):
        half = bench.get(axis) or {}
        if half:
            out[axis] = {
                "completion_rate": half.get("completion_rate"),
                "match_score": half.get("match_score"),
                "games": half.get("games"),
                "blunder_rate": half.get("blunder_rate"),
                "severe_blunder_rate": half.get("severe_blunder_rate"),
            }
    return out


def _eval_buckets(archive: str, depth: int, workers: int) -> dict:
    """Stockfish blunder rates per pre-move eval bucket, audit-shared code."""
    games = conversion_corpus.games_from_archives(archive)
    if not games:
        return {}
    evals = lichess_audit.analyse_games(games, depth, workers, progress=True)
    facts = [lichess_audit.game_facts(g, evals[g["game_id"]])
             for g in games if g["game_id"] in evals]
    summary = lichess_audit.summarise(facts)
    blunders = dict(summary.get("blunders") or {})
    return {
        "games_analysed": len(facts),
        "depth": depth,
        "record": {k: summary.get(k) for k in ("games", "wins", "losses", "draws")},
        "by_bucket": blunders.pop("by_position", None),
        "conversion": summary.get("conversion"),
        "mate_in_one": summary.get("mate_in_one"),
        "blunders": blunders,
        "severe_taxonomy": summary.get("severe_taxonomy"),
    }


def side(ckpt: str, arm: str, depth: int, workers: int, engine: bool) -> dict:
    archive = _archive(ckpt, arm)
    out: dict = {"checkpoint": ckpt, "archive": archive}
    if not archive:
        out["error"] = "no always-score bench archive found -- run the wide bench first"
        return out
    _, recs = bench_forensics.load_records(archive)
    out["wide_bench"] = _headline(_run_doc(ckpt, arm))
    out["conversion_stats"] = bench_forensics.conversion_stats(recs)
    if engine:
        out["stockfish"] = _eval_buckets(archive, depth, workers)
    return out


def _delta(a, b):
    if a is None or b is None:
        return None
    return round(b - a, 4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="conversion_verdict")
    ap.add_argument("--parent", required=True)
    ap.add_argument("--child", required=True)
    ap.add_argument("--arm", default="guards", help="wide-bench guard arm (default: guards)")
    ap.add_argument("--depth", type=int, default=lichess_audit.DEFAULT_DEPTH)
    ap.add_argument("--workers", type=int, default=lichess_audit.DEFAULT_WORKERS)
    ap.add_argument("--no-engine", action="store_true",
                    help="skip the Stockfish bucket pass (conversion tallies only)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    engine = not args.no_engine
    parent = side(args.parent, args.arm, args.depth, args.workers, engine)
    child = side(args.child, args.arm, args.depth, args.workers, engine)

    pc, cc = parent.get("conversion_stats", {}), child.get("conversion_stats", {})
    doc = {
        "task": 411,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": args.arm,
        "parent": parent,
        "child": child,
        "deltas": {
            "conversion_rate": _delta(pc.get("conversion_rate"), cc.get("conversion_rate")),
            "mate_in_one_rate": _delta(pc.get("mate_in_one_rate"), cc.get("mate_in_one_rate")),
            "draws_while_winning": _delta(pc.get("draws_while_winning"),
                                          cc.get("draws_while_winning")),
        },
    }
    if engine:
        ps = parent.get("stockfish", {}).get("blunders") or {}
        cs = child.get("stockfish", {}).get("blunders") or {}
        doc["deltas"]["severe_blunder_rate"] = _delta(
            ps.get("severe_blunder_rate"), cs.get("severe_blunder_rate"))
        pb = (parent.get("stockfish", {}).get("by_bucket") or {}).get("crushing") or {}
        cb = (child.get("stockfish", {}).get("by_bucket") or {}).get("crushing") or {}
        doc["deltas"]["crushing_severe_rate"] = _delta(
            pb.get("severe_rate"), cb.get("severe_rate"))
        pcv = (parent.get("stockfish", {}).get("conversion") or {})
        ccv = (child.get("stockfish", {}).get("conversion") or {})
        doc["deltas"]["cp_conversion_rate"] = _delta(
            pcv.get("conversion_rate"), ccv.get("conversion_rate"))
        doc["deltas"]["cp_crushing_conversion_rate"] = _delta(
            pcv.get("crushing_conversion_rate"), ccv.get("crushing_conversion_rate"))

    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)

    def _row(name, p, c):
        fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        print(f"  {name:<28} {fmt(p):>10} {fmt(c):>10}")

    print(f"\n== conversion verdict (arm {args.arm}) ==")
    print(f"  {'metric':<28} {'parent':>10} {'child':>10}")
    _row("games replayed", pc.get("replayed_games"), cc.get("replayed_games"))
    _row("reached winning", pc.get("reached_winning"), cc.get("reached_winning"))
    _row("conversion rate", pc.get("conversion_rate"), cc.get("conversion_rate"))
    _row("draws while winning", pc.get("draws_while_winning"), cc.get("draws_while_winning"))
    _row("mate-in-1 rate", pc.get("mate_in_one_rate"), cc.get("mate_in_one_rate"))
    if engine:
        pcv = parent.get("stockfish", {}).get("conversion") or {}
        ccv = child.get("stockfish", {}).get("conversion") or {}
        _row("cp conversion rate", pcv.get("conversion_rate"), ccv.get("conversion_rate"))
        _row("cp crushing conversion",
             pcv.get("crushing_conversion_rate"), ccv.get("crushing_conversion_rate"))
        for name, _lo, _hi in lichess_audit.BUCKETS:
            pb = (parent.get("stockfish", {}).get("by_bucket") or {}).get(name) or {}
            cb = (child.get("stockfish", {}).get("by_bucket") or {}).get(name) or {}
            _row(f"severe rate [{name}]", pb.get("severe_rate"), cb.get("severe_rate"))
    print(f"\n  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
