"""
ensemble_probe -- Stage-0: do our lineages actually make different mistakes?
============================================================================

Task #440, step 1. Averaging decorrelated scorers is free strength; averaging
*correlated* ones is 4x the inference for nothing. So the lane gets a cheap
offline probe with a **pre-registered floor** before any serving code is
trusted with a game.

Pre-registration lives in ``docs/research/ENSEMBLE_DESIGN.md`` section 4 and is
restated in :data:`GATES` below. It was written before this ran.

What it measures, on the frozen eval pack (``r1z2_evalpack_v1``: every legal
move's mover-view centipawn eval cached at Stockfish depth 12), with the
finishing guards applied first so it grades the candidate list serving really
chooses from:

1. **Per-member quality** -- best-move rate, mean *and median* regret, blunder
   rate, for each member on identical positions.
2. **Pairwise disagreement** -- how often two members' argmax picks differ, and
   the mean Spearman correlation of their normalised score vectors. This is the
   headline number: if lineages we believe are different agree everywhere, the
   finding is about our composition A/Bs, not about ensembling.
3. **Offline combination gain** -- for every pre-registered rule and every
   member subset containing the anchor, what the combined argmax would have
   picked, scored against the *anchor* (the strongest single member) with a
   paired position bootstrap, a median, and the better/worse split of the
   decisions it actually changed.

Only the model scoring costs anything, and it is cached: per-(position, member)
score vectors append to a JSONL sidecar, so an interrupted run replays nothing
and re-aggregation is free::

    PYTHONPATH=chess-trainer python -m chess_trainer.ensemble_probe
    # interrupted? just run it again -- it resumes and re-aggregates.

Env:
  ENSEMBLE_PROBE_ANCHOR     anchor / strongest single member (default: the
                            pinned default checkpoint)
  ENSEMBLE_PROBE_MEMBERS    comma list of the other members
                            (default: ``ensemble.DEFAULT_MEMBERS``)
  ENSEMBLE_PROBE_PACK       "v1" (default, the published 200-position pack) or
                            "v2" (the >=1000-position wide pack, task #459 --
                            opt-in, results land in a separate _v2 file)
  ENSEMBLE_PROBE_POSITIONS  pack positions to use (default 0 = all)
  ENSEMBLE_PROBE_WORKERS    positions scored concurrently (default 4)
  RUN_ID                    run-status doc (default ensemble_probe[_v2])

Outputs:
  artifacts/runs/ensemble_probe.jsonl              per (position, member) scores
                                                   (shared across packs: keyed by
                                                   fen, so v1 scores are reused)
  docs/research/ensemble_probe_results.json        aggregated metrics + gate calls
  docs/research/ensemble_probe_results_v2.json     the wide-pack rerun
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor

import chess

from chess_trainer import checkpoints, ensemble, frozen_eval
from chess_trainer.run_status import RunStatus

ART = os.path.join("chess-trainer", "artifacts")
RUNS = os.path.join(ART, "runs")
RECORDS_PATH = os.path.join(RUNS, "ensemble_probe.jsonl")
RESULTS_PATH = os.path.join("chess-trainer", "docs", "research",
                            "ensemble_probe_results.json")

# Same clip as the search probe: the pack scores a forced mate at +/-10,000cp
# and one mate would otherwise own the mean. 1000cp is "already lost".
REGRET_CLIP_CP = 1000
BLUNDER_CP = 100

# --------------------------------------------------------------------------- #
# PRE-REGISTERED FLOORS (design doc section 4 -- written before the run)
# --------------------------------------------------------------------------- #
GATES = {
    # Gate 1: four supposedly-different lineages must disagree on at least a
    # fifth of positions, or there is nothing to average.
    "gate1_min_mean_pairwise_disagreement": 0.20,
    # Gate 2: where the ensemble overrules the anchor it must be right more
    # often than wrong, and the paired regret delta must clear noise.
    "gate2_min_better_worse_ratio": 1.5,
    "gate2_max_mean_regret_delta_cp": -10.0,
    # Gate 3: never ship a combination that ranks the pack worse than its own
    # best member.
    "gate3_best_move_rate_non_inferior": True,
}


# --------------------------------------------------------------------------- #
# Cached per-(position, member) score vectors
# --------------------------------------------------------------------------- #
_WRITE_LOCK = threading.Lock()


def _load_records() -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if not os.path.exists(RECORDS_PATH):
        return out
    with open(RECORDS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn tail from a reaped run: rescore it
            out[(rec["fen"], rec["member"])] = rec
    return out


def _append_record(rec: dict) -> None:
    os.makedirs(RUNS, exist_ok=True)
    with _WRITE_LOCK:
        with open(RECORDS_PATH, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _regret(labels: dict[str, int], uci: str) -> float:
    best = max(labels.values())
    return min(max(0.0, float(best - labels[uci])), float(REGRET_CLIP_CP))


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def _median(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = ensemble.average_ranks(a), ensemble.average_ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra)
                    * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def _paired_bootstrap_ci(deltas: list[float], *, seed: int = 0,
                         rounds: int = 2000) -> tuple[float, float]:
    """Percentile bootstrap over positions (the unit of independence). Paired:
    both arms answered the same positions, which is what makes a 20cp
    difference readable at all."""
    if not deltas:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(rounds):
        means.append(statistics.fmean(deltas[rng.randrange(n)] for _ in range(n)))
    means.sort()
    return (means[int(0.025 * rounds)], means[int(0.975 * rounds)])


def _argmax(scores: list[float]) -> int:
    return max(range(len(scores)), key=scores.__getitem__)


def quality(picks: list[tuple[dict, str]]) -> dict:
    """Ranking quality of one scorer over the probed positions.

    ``picks`` is ``[(labels, chosen_uci), ...]``. Mean *and* median regret are
    both reported: the mean over a static pack is dominated by a handful of
    already-lost positions and does not predict games (the lesson of
    ``SEARCH_TWO_PLY_VERDICT.md``)."""
    regrets = [_regret(labels, uci) for labels, uci in picks]
    n = max(1, len(picks))
    best = 0
    top3 = 0
    for labels, uci in picks:
        ranked = sorted(labels, key=lambda u: -labels[u])
        best += uci == ranked[0]
        top3 += uci in ranked[:3]
    return {
        "positions": len(picks),
        "best_move_rate": best / n,
        "top3_rate": top3 / n,
        "mean_regret_cp": _mean(regrets),
        "median_regret_cp": _median(regrets),
        "blunder_rate": sum(r >= BLUNDER_CP for r in regrets) / n,
    }


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _combo_picks(rows: list[dict], members: list[str], rule: str
                 ) -> list[tuple[dict, str]]:
    """What the combination of ``members`` would have played, per position."""
    out = []
    for row in rows:
        vectors = [row["scores"][m] for m in members]
        combined = ensemble.combine(vectors, rule)
        out.append((row["labels"], row["candidates"][_argmax(combined)]))
    return out


def compare_to_anchor(rows: list[dict], anchor: str, members: list[str],
                      rule: str) -> dict:
    """The combination vs the anchor, position-paired.

    Leads with the **changed-decision split** -- of the positions where the
    ensemble overruled the anchor, how many did it improve and how many did it
    spoil -- because a mean regret delta over a static pack has already been
    shown once (task #439) to pass every offline gate and buy 0 Elo."""
    combo = _combo_picks(rows, members, rule)
    anchor_picks = [(row["labels"], row["candidates"][_argmax(row["scores"][anchor])])
                    for row in rows]

    deltas, changed, better, worse, tied = [], 0, 0, 0, 0
    changed_deltas = []
    for (labels, cu), (_, au) in zip(combo, anchor_picks):
        cr, ar = _regret(labels, cu), _regret(labels, au)
        deltas.append(cr - ar)
        if cu != au:
            changed += 1
            changed_deltas.append(cr - ar)
            if cr < ar:
                better += 1
            elif cr > ar:
                worse += 1
            else:
                tied += 1
    lo, hi = _paired_bootstrap_ci(deltas)
    n = max(1, len(rows))
    return {
        "rule": rule,
        "members": members,
        "size": len(members),
        "positions": len(rows),
        "ensemble": quality(combo),
        "anchor": quality(anchor_picks),
        "mean_regret_delta_cp": _mean(deltas),
        "median_regret_delta_cp": _median(deltas),
        "delta_ci_low": lo,
        "delta_ci_high": hi,
        "changed_decisions": changed,
        "changed_rate": changed / n,
        "changed_better": better,
        "changed_worse": worse,
        "changed_tied": tied,
        "better_worse_ratio": (better / worse if worse
                               else (float("inf") if better else None)),
        "changed_mean_regret_delta_cp": _mean(changed_deltas),
        "changed_median_regret_delta_cp": _median(changed_deltas),
    }


def pairwise_disagreement(rows: list[dict], names: list[str]) -> dict:
    """How independent are these lineages, really?"""
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        differ = 0
        spearmans = []
        for row in rows:
            sa, sb = row["scores"][a], row["scores"][b]
            differ += _argmax(sa) != _argmax(sb)
            spearmans.append(_spearman(sa, sb))
        pairs[f"{a}|{b}"] = {
            "top1_disagreement": differ / max(1, len(rows)),
            "mean_spearman": _mean(spearmans),
        }
    return {
        "pairs": pairs,
        "mean_top1_disagreement": _mean(
            [p["top1_disagreement"] for p in pairs.values()]),
        "mean_spearman": _mean([p["mean_spearman"] for p in pairs.values()]),
        "unanimous_rate": (
            sum(len({_argmax(row["scores"][n]) for n in names}) == 1 for row in rows)
            / max(1, len(rows))
        ),
    }


def aggregate(rows: list[dict], anchor: str, others: list[str]) -> dict:
    names = [anchor] + others
    per_member = {
        m: quality([(row["labels"], row["candidates"][_argmax(row["scores"][m])])
                    for row in rows])
        for m in names
    }
    disagreement = pairwise_disagreement(rows, names)

    # Every subset that contains the anchor (the anchor alone is the null arm
    # and is already reported as per_member), for both rules.
    combos = []
    for r in range(1, len(others) + 1):
        for subset in itertools.combinations(others, r):
            for rule in ensemble.RULES:
                combos.append(compare_to_anchor(
                    rows, anchor, [anchor, *subset], rule))
    # Rank by the criterion the gate is written against, not by the mean.
    combos.sort(key=lambda c: (-(c["better_worse_ratio"] or 0.0),
                               c["mean_regret_delta_cp"]))
    best = combos[0] if combos else None

    out = {
        "positions": len(rows),
        "anchor": anchor,
        "members": others,
        "per_member": per_member,
        "disagreement": disagreement,
        "combinations": combos,
        "best_combination": best,
    }

    g1_value = disagreement["mean_top1_disagreement"]
    g1 = g1_value >= GATES["gate1_min_mean_pairwise_disagreement"]
    g2a = g2b = g3 = False
    if best:
        ratio = best["better_worse_ratio"]
        g2a = ratio is not None and ratio >= GATES["gate2_min_better_worse_ratio"]
        g2b = (best["mean_regret_delta_cp"] <= GATES["gate2_max_mean_regret_delta_cp"]
               and best["delta_ci_high"] < 0)
        g3 = (best["ensemble"]["best_move_rate"]
              >= best["anchor"]["best_move_rate"])
    out["gates"] = {
        "gate1_mean_pairwise_disagreement": {
            "value": g1_value,
            "floor": GATES["gate1_min_mean_pairwise_disagreement"],
            "pass": bool(g1),
        },
        "gate2_better_worse_ratio": {
            # A ratio of infinity (nothing got worse) survives the gate logic
            # but JSON-nulls on the way out, so the counts are carried too.
            "value": best["better_worse_ratio"] if best else None,
            "changed_better": best["changed_better"] if best else None,
            "changed_worse": best["changed_worse"] if best else None,
            "floor": GATES["gate2_min_better_worse_ratio"],
            "pass": bool(g2a),
        },
        "gate2_mean_regret_delta_cp": {
            "value": best["mean_regret_delta_cp"] if best else None,
            "ci_high": best["delta_ci_high"] if best else None,
            "floor": GATES["gate2_max_mean_regret_delta_cp"],
            "pass": bool(g2b),
        },
        "gate3_best_move_rate_non_inferior": {
            "value": best["ensemble"]["best_move_rate"] if best else None,
            "floor": best["anchor"]["best_move_rate"] if best else None,
            "pass": bool(g3),
        },
        "all_pass": bool(g1 and g2a and g2b and g3),
    }
    return out


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _json_safe(o):
    """Recursively replace NaN/Infinity with null: ``json.dumps`` emits *bare*
    ``NaN``, which ``JSON.parse`` rejects, and every reader that swallows a
    parse error then reports "no data" instead of crashing."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


def main() -> None:
    anchor = (os.environ.get("ENSEMBLE_PROBE_ANCHOR", "").strip()
              or checkpoints.get_default_id())
    if not anchor:
        raise SystemExit("no anchor checkpoint (registry has no default)")
    raw = os.environ.get("ENSEMBLE_PROBE_MEMBERS")
    others = ([m.strip() for m in raw.split(",") if m.strip()] if raw
              else list(ensemble.DEFAULT_MEMBERS))
    names = [anchor] + others
    n_positions = int(os.environ.get("ENSEMBLE_PROBE_POSITIONS", "0"))
    workers = int(os.environ.get("ENSEMBLE_PROBE_WORKERS", "4"))
    pack_ver = os.environ.get("ENSEMBLE_PROBE_PACK", "v1").strip().lower()
    if pack_ver not in ("v1", "v2"):
        raise SystemExit(f"unknown ENSEMBLE_PROBE_PACK {pack_ver!r} (v1|v2)")
    run_id = os.environ.get("RUN_ID") or (
        "ensemble_probe" if pack_ver == "v1" else "ensemble_probe_v2")
    results_path = (RESULTS_PATH if pack_ver == "v1"
                    else RESULTS_PATH.replace(".json", "_v2.json"))

    pack_path = (frozen_eval.build_pack() if pack_ver == "v1"
                 else frozen_eval.build_pack_v2())
    pack = frozen_eval.load_pack(pack_path)
    if n_positions:
        pack = pack[:n_positions]
    print(f"[ensemble_probe] pack {pack_ver} "
          f"({frozen_eval.PACK_VERSION if pack_ver == 'v1' else frozen_eval.PACK_V2_VERSION})")
    print(f"[ensemble_probe] anchor {anchor}")
    print(f"[ensemble_probe] members {others}")
    print(f"[ensemble_probe] {len(pack)} pack positions, rules {ensemble.RULES}")
    print(f"[ensemble_probe] pre-registered gates: {json.dumps(GATES)}")

    cached = _load_records()
    todo = [(row, m) for row in pack for m in names
            if (row["fen"], m) not in cached]
    if cached:
        print(f"[ensemble_probe] resumed: {len(cached)} (position, member) "
              "score vectors already recorded")

    rs = RunStatus(run_id, kind="bench", total_steps=max(1, len(pack) * len(names)))
    try:
        if todo:
            from chess_trainer.evaluate import finishing_guard_keep, score_legal_moves

            def _one(job) -> dict:
                row, member = job
                board = chess.Board(row["fen"])
                m = ensemble.member_client(member)
                ucis, scores = score_legal_moves(m["client"], board, m["tokenizer"])
                # Serving narrows the set with the finishing guards before
                # anything ranks it, so the probe grades the same list. The
                # guards depend only on the board and the candidate list, so
                # every member is graded on an identical set.
                keep = finishing_guard_keep(board, ucis)
                if keep is not None:
                    ucis = [ucis[i] for i in keep]
                    scores = [scores[i] for i in keep]
                rec = {"fen": row["fen"], "member": member,
                       "stratum": row.get("stratum"),
                       "candidates": ucis, "scores": scores}
                _append_record(rec)
                return rec

            done = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_one, todo):
                    cached[(rec["fen"], rec["member"])] = rec
                    done += 1
                    if done % 25 == 0 or done == len(todo):
                        print(f"  {done}/{len(todo)} (position, member) scored")
                    rs.update(step=len(cached),
                              metrics={"scored": len(cached)})

        # Only positions every member scored, and only where they agree on the
        # candidate list (they share a tokenizer, so a mismatch is a bug worth
        # dropping loudly rather than combining across different moves).
        rows, skipped = [], 0
        for row in pack:
            recs = [cached.get((row["fen"], m)) for m in names]
            if any(r is None for r in recs):
                skipped += 1
                continue
            ucis = recs[0]["candidates"]
            if any(r["candidates"] != ucis for r in recs) or len(ucis) < 2:
                skipped += 1
                continue
            rows.append({
                "fen": row["fen"],
                "stratum": row.get("stratum"),
                "candidates": ucis,
                "labels": {u: row["moves"][u] for u in ucis},
                "scores": {m: r["scores"] for m, r in zip(names, recs)},
            })
        if skipped:
            print(f"[ensemble_probe] skipped {skipped} position(s): incomplete "
                  "member coverage or a single candidate")
        if not rows:
            raise SystemExit("no fully-scored positions to aggregate")

        result = aggregate(rows, anchor, others)
        result["gates_preregistered"] = GATES
        result["pack"] = (frozen_eval.PACK_VERSION if pack_ver == "v1"
                          else frozen_eval.PACK_V2_VERSION)
        result = _json_safe(result)
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")

        print(json.dumps({
            "per_member": result["per_member"],
            "disagreement": result["disagreement"],
            "best_combination": result["best_combination"],
            "gates": result["gates"],
        }, indent=2))
        print(f"[ensemble_probe] wrote {results_path}")
        rs.finish(note=("stage-0 PASS -- proceed to the ladder A/B"
                        if result["gates"]["all_pass"]
                        else "stage-0 FAIL -- lane closes at Stage 0"))
    except BaseException as e:
        rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
