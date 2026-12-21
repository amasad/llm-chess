"""
bench_elo_fit -- do our wide-bench numbers actually predict ladder Elo?
======================================================================

Every composition decision for months has been gated on a wide bench (match
score, blunder rate, completion). The number we actually care about is the
:mod:`elo_ladder` rating. This module is the **instrument check**: it joins
the two, checkpoint by checkpoint, and reports how well the cheap measurement
predicts the expensive one.

It reads only what past runs already wrote -- the checkpoint registry
(``artifacts/checkpoints.json``) and the per-run bench histories
(``artifacts/runs/*.bench.jsonl``) -- so it costs nothing to re-run and stays
live as new runs land::

    PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit
    PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit --write
    PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit --json

``--write`` regenerates the data block in ``docs/research/BENCH_VS_ELO.md``
and the machine-readable ``docs/research/bench_vs_elo.json`` beside it.

Why the join is not trivial
---------------------------
A rating and a bench are only comparable when **the same policy played both**.
The ladder records the policy it measured as a free-text label; the bench
records which arm it ran (``wide_bench_argmax``, ``..._guards``, ...) plus, for
guard arms, the live guard flags. Both vocabularies changed over time -- the
guard suffix only exists after the finishing-guard work landed -- so neither
string can be compared literally. :func:`canon_policy` and
:func:`bench_policy` reduce both sides to the same canonical
``(family, guards)`` pair, and only equal pairs are counted as an exact match.

Three grades of pair come out of that, and they are reported separately:

* **exact** -- the bench arm and the rated policy are the same policy.
* **approx** -- same decoding, different last-resort fallback. The sampled
  bench half forfeits when all N samples are illegal; the vote ladder plays a
  random legal move instead. Directionally comparable, not interchangeable.
* **proxy** -- an outright policy mismatch, kept *because it is the
  configuration most A/B decisions were actually gated on*: the plain
  ``wide_bench`` (unassisted greedy / sampled vote) against a rating earned
  under the shipped always-score policy. Flagged everywhere it appears.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, field, asdict

from chess_trainer import checkpoints, run_status
from chess_trainer.config import CONFIG

DOC_PATH = "chess-trainer/docs/research/BENCH_VS_ELO.md"
JSON_PATH = "chess-trainer/docs/research/bench_vs_elo.json"
BEGIN_MARK = "<!-- generated:bench-vs-elo -->"
END_MARK = "<!-- /generated:bench-vs-elo -->"


# --------------------------------------------------------------------------- #
# Policy canonicalisation -- the join key
# --------------------------------------------------------------------------- #
#: Policy families, in the order they became the shipped policy.
FAMILIES = ("vote", "rescue", "argmax")


def canon_policy(label: str | None) -> tuple[str, frozenset] | None:
    """Reduce a stored ladder ``policy`` label to ``(family, guards)``.

    The stored strings are historically versioned: ratings earned before the
    finishing guards existed carry no guard suffix at all, and "no suffix"
    means "no guards" (they could not fire -- they did not exist yet), which
    is exactly what an explicit ``+ finishing guards (none)`` would mean. So a
    missing suffix canonicalises to the empty guard set rather than to
    "unknown", and a 2026-07 always-score rating pairs correctly with a
    no-guard always-score bench.

    Returns ``None`` for a label this module does not recognise, which is a
    reason to exclude the row, never to guess.
    """
    if not label:
        return None
    text = label.strip()
    guards: frozenset = frozenset()
    if " + finishing guards (" in text:
        head, _, tail = text.partition(" + finishing guards (")
        inner = tail.rstrip(")").strip()
        if inner and inner != "none":
            guards = frozenset(g.strip() for g in inner.split(",") if g.strip())
        text = head
    low = text.lower()
    if "always-score" in low or "argmax-legal on every move" in low:
        return ("argmax", guards)
    if "rescue" in low and "greedy" in low:
        return ("rescue", guards)
    if "vote" in low:
        return ("vote", guards)
    return None


def _guards_from_report(report: dict | None) -> frozenset:
    """The guard set a bench ran under, from its recorded guard flags."""
    if not report:
        return frozenset()
    live = [
        name
        for name, key in (("mate", "mate_guard"), ("draw", "draw_guard"),
                          ("hang", "hang_guard"))
        if report.get(key)
    ]
    return frozenset(live)


#: Which policy each wide-bench arm's *greedy* and *sampled* half plays, and
#: how faithfully that matches a ladder policy of the same family.
#:   None            -- half absent or never rated by any ladder
#:   (family, grade) -- grade is "exact" or "approx"
BENCH_ARMS: dict[str, dict[str, tuple[str, str] | None]] = {
    # Default decision bench: unassisted greedy (forfeits on an illegal move)
    # plus the best-of-N legal vote. No ladder has ever rated unassisted
    # greedy -- it is not a serving policy -- so that half is proxy-only.
    "wide_bench": {"greedy": None, "sampled": ("vote", "approx")},
    # Greedy + constrained argmax-legal rescue: the shipped policy of task
    # #246, exactly what the "greedy + rescue" ladder rung measured.
    "wide_bench_rescue": {"greedy": ("rescue", "exact"),
                          "sampled": ("vote", "approx")},
    # Head-to-head arm: greedy+rescue vs vote+rescue. The sampled half swaps
    # the vote's random-legal fallback for the argmax-legal rescue, so it is
    # not the rated vote policy either.
    "wide_bench_h2h": {"greedy": ("rescue", "exact"),
                       "sampled": ("vote", "approx")},
    # Always-score: echo-score every legal move every ply, play the argmax.
    "wide_bench_argmax": {"greedy": ("argmax", "exact"), "sampled": None},
    "wide_bench_argmax_guards": {"greedy": ("argmax", "exact"), "sampled": None},
    "wide_bench_argmax_hang": {"greedy": ("argmax", "exact"), "sampled": None},
    # Opening variance is a serving knob no ladder has rated.
    "wide_bench_argmax_ovar": {"greedy": None, "sampled": None},
}

#: Bench metrics worth regressing, with the direction that means "stronger".
METRICS: list[tuple[str, int, str]] = [
    ("match_score", +1, "W/D/L score vs Stockfish skill 0 (win=1, draw=0.5)"),
    ("completion_rate", +1, "games finished without forfeiting"),
    ("blunder_rate", -1, "played legal moves >=100cp worse than best"),
    ("severe_blunder_rate", -1, "played legal moves >=300cp worse than best"),
    ("fallback_move_rate", -1, "played moves the harness had to rescue"),
]


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class Rating:
    checkpoint_id: str
    policy: str
    family: str
    guards: list
    elo: float
    ci_low: float | None
    ci_high: float | None
    below_floor: bool
    levels: int
    games: int
    ts: str | None
    source: str

    @property
    def se(self) -> float | None:
        """Standard error implied by the profile-likelihood 95% CI."""
        if self.ci_low is None or self.ci_high is None:
            return None
        return (self.ci_high - self.ci_low) / (2 * 1.96)


@dataclass
class Bench:
    checkpoint_id: str
    key: str
    half: str
    family: str | None
    guards: list
    grade: str | None
    games: int
    metrics: dict
    ts: str | None
    source: str


@dataclass
class Pair:
    checkpoint_id: str
    grade: str
    policy: str
    bench_key: str
    bench_half: str
    bench_games: int
    elo: float
    elo_ci: list
    elo_se: float | None
    elo_games: int
    below_floor: bool
    metrics: dict
    provenance: dict
    flags: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def _reg_entries() -> list[dict]:
    return checkpoints.list_checkpoints(include_archived=True)


def _elo_from_metrics(m: dict) -> dict:
    """``{annotation key: ladder dict}`` for every ladder metric on an entry."""
    return {k: v for k, v in (m or {}).items()
            if k.startswith("elo_ladder") and isinstance(v, dict)}


def _mk_rating(cid: str, ladder: dict, source: str, ts: str | None) -> Rating | None:
    canon = canon_policy(ladder.get("policy"))
    fit = ladder.get("elo") or {}
    if canon is None or fit.get("elo") is None:
        return None
    levels = ladder.get("levels") or []
    return Rating(
        checkpoint_id=cid,
        policy=ladder.get("policy") or "",
        family=canon[0],
        guards=sorted(canon[1]),
        elo=float(fit["elo"]),
        ci_low=fit.get("ci_low"),
        ci_high=fit.get("ci_high"),
        below_floor=bool(fit.get("below_floor")),
        levels=len(levels),
        games=sum(int(l.get("games") or 0) for l in levels),
        ts=ts,
        source=source,
    )


def collect_ratings() -> tuple[dict[tuple[str, str, frozenset], Rating], list[dict]]:
    """Every ladder rating we can find, keyed by (checkpoint, family, guards).

    Both the registry and the run bench logs are read. The registry keeps only
    the newest rating per annotation key, so the logs are where superseded
    ratings under *other* policies survive -- most of the paired set lives
    there. When two records describe the same (checkpoint, policy), the one
    that played more rungs wins, then the later one.
    """
    out: dict[tuple[str, str, frozenset], Rating] = {}
    dropped: list[dict] = []

    def offer(r: Rating | None, why_src: str) -> None:
        if r is None:
            return
        key = (r.checkpoint_id, r.family, frozenset(r.guards))
        cur = out.get(key)
        if cur is None or (r.levels, r.ts or "") > (cur.levels, cur.ts or ""):
            if cur is not None:
                dropped.append({
                    "checkpoint": cur.checkpoint_id, "kind": "rating superseded",
                    "reason": f"{cur.levels}-rung {cur.source} replaced by "
                              f"{r.levels}-rung {why_src}",
                })
            out[key] = r
        else:
            dropped.append({
                "checkpoint": r.checkpoint_id, "kind": "rating superseded",
                "reason": f"{r.levels}-rung {why_src} kept out; "
                          f"{cur.levels}-rung {cur.source} is more complete",
            })

    for e in _reg_entries():
        for key, ladder in _elo_from_metrics(e.get("metrics") or {}).items():
            src = f"registry:{e['id']}.metrics.{key}"
            offer(_mk_rating(e["id"], ladder, src, None), src)

    for doc in run_status.load_all(include_bench=True):
        run = doc.get("run") or ""
        if not run.startswith("elo_"):
            continue
        for row in doc.get("bench") or []:
            ladder = row.get("elo_ladder")
            if not isinstance(ladder, dict):
                continue
            cid = _ckpt_for_run(run, row)
            if not cid:
                dropped.append({"checkpoint": run, "kind": "rating unmatched",
                                "reason": "run doc has no resolvable checkpoint id"})
                continue
            src = f"runs/{run}.bench.jsonl@{row.get('ts')}"
            offer(_mk_rating(cid, ladder, src, row.get("ts")), src)
    return out, dropped


def _ckpt_for_run(run: str, row: dict) -> str | None:
    """The registry id a run doc belongs to.

    Run ids are ``elo_<checkpoint id>[_<guard arm>]`` / ``widebench_<arm
    prefix>_<checkpoint id>``. Rather than parse that, match the recorded
    ``sampler_path`` back to the registry (exact, survives renames), and only
    fall back to the longest registry id the run name contains.
    """
    path = row.get("sampler_path")
    if path:
        for e in _reg_entries():
            if e.get("sampler_path") == path:
                return str(e["id"])
    hits = [e["id"] for e in _reg_entries() if e["id"] in run]
    return max(hits, key=len) if hits else None


def collect_benches() -> tuple[dict[tuple[str, str, str], Bench], list[dict]]:
    """Every wide-bench half we can find, keyed by (checkpoint, key, half)."""
    out: dict[tuple[str, str, str], Bench] = {}
    dropped: list[dict] = []

    def offer(b: Bench) -> None:
        key = (b.checkpoint_id, b.key, b.half)
        cur = out.get(key)
        if cur is None or (b.games, b.ts or "") > (cur.games, cur.ts or ""):
            out[key] = b

    def rows_from(cid: str, key: str, payload: dict, source: str,
                  ts: str | None) -> None:
        if key.endswith("_smoke"):
            dropped.append({"checkpoint": cid, "kind": "bench excluded",
                            "reason": f"{key}: smoke divert, fewer games than a "
                                      "decision bench"})
            return
        arm = BENCH_ARMS.get(key)
        if arm is None:
            dropped.append({"checkpoint": cid, "kind": "bench excluded",
                            "reason": f"{key}: unknown bench arm, no policy mapping"})
            return
        guards = sorted(_guards_from_report(payload.get("guards")))
        for half in ("greedy", "sampled"):
            m = payload.get(half)
            if not isinstance(m, dict) or not m:
                continue
            mapped = arm.get(half)
            offer(Bench(
                checkpoint_id=cid, key=key, half=half,
                family=mapped[0] if mapped else None,
                guards=guards,
                grade=mapped[1] if mapped else None,
                games=int(m.get("games") or payload.get("games") or 0),
                metrics={k: m.get(k) for k, _, _ in METRICS} | {
                    "scored_moves": m.get("scored_moves"),
                    # Continuous, per-game shape numbers. They are never
                    # regressed, but they make a bench's fingerprint unique,
                    # which is what _drop_copied_annotations keys on.
                    "median_forfeit_ply": m.get("median_forfeit_ply"),
                    "avg_game_plies": m.get("avg_game_plies"),
                },
                ts=ts, source=source,
            ))

    for e in _reg_entries():
        for key, payload in (e.get("metrics") or {}).items():
            if key.startswith("wide_bench") and isinstance(payload, dict):
                rows_from(e["id"], key, payload,
                          f"registry:{e['id']}.metrics.{key}", None)

    for doc in run_status.load_all(include_bench=True):
        run = doc.get("run") or ""
        if not run.startswith("widebench"):
            continue
        for row in doc.get("bench") or []:
            src_key = row.get("source")
            if not src_key or not src_key.startswith("wide_bench"):
                continue
            cid = _ckpt_for_run(run, row)
            if not cid:
                continue
            if row.get("superseded"):
                dropped.append({"checkpoint": cid, "kind": "bench excluded",
                                "reason": f"{run}: run doc marks the row superseded"})
                continue
            rows_from(cid, src_key, row, f"runs/{run}.bench.jsonl@{row.get('ts')}",
                      row.get("ts"))

    _drop_copied_annotations(out, dropped)
    return out, dropped


def _drop_copied_annotations(out: dict[tuple[str, str, str], Bench],
                             dropped: list[dict]) -> None:
    """Remove registry annotations that are copies of another checkpoint's bench.

    A checkpoint that was exported to a second provider sometimes inherited its
    twin's bench numbers by annotation instead of being benched itself. Those
    rows are not measurements of the weights they are attached to, and they
    would enter the regression as a free duplicate point. The tell is exact:
    identical metrics under the same arm, with no run artifact of its own.
    """
    def _sig(b: Bench) -> tuple:
        # Coerce every number to a rounded float: the same measurement stored
        # in the registry and in a run log round-trips as 61 and 61.0, which
        # would otherwise fingerprint as two different benches.
        norm = {k: (float(round(v, 6))
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else v)
                for k, v in b.metrics.items()}
        return (b.key, b.half, json.dumps(norm, sort_keys=True, default=str))

    groups: dict[tuple, list] = {}
    for key in sorted(out):
        groups.setdefault(_sig(out[key]), []).append(key)
    for sig, keys in groups.items():
        if len(keys) < 2:
            continue
        # The run-artifact-backed row is the measurement; registry-only twins
        # of it are annotations copied onto other weights.
        keys.sort(key=lambda k: (out[k].source.startswith("registry:"), k))
        keep = out[keys[0]]
        for k in keys[1:]:
            b = out[k]
            dropped.append({
                "checkpoint": b.checkpoint_id, "kind": "bench excluded",
                "reason": f"{b.key}/{b.half}: byte-identical to `{keep.checkpoint_id}`'s "
                          f"bench ({keep.source}) and has no run artifact of its own "
                          "-- a copied annotation, not a measurement of these weights",
            })
            del out[k]


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def build_pairs() -> tuple[list[Pair], list[dict]]:
    """Join benches to ratings. Returns (pairs, exclusions)."""
    ratings, excl = collect_ratings()
    benches, bex = collect_benches()
    excl = excl + bex
    pairs: list[Pair] = []

    for (cid, key, half), b in sorted(benches.items()):
        if b.family is None:
            # Not a served policy (unassisted greedy, opening variance). It
            # can still be paired as an explicitly-flagged proxy below.
            continue
        rating = ratings.get((cid, b.family, frozenset(b.guards)))
        if rating is None:
            other = [r for (c, f, _g), r in ratings.items() if c == cid]
            excl.append({
                "checkpoint": cid, "kind": "unpaired bench",
                "reason": f"{key}/{half} plays {b.family}{sorted(b.guards) or ''} "
                          f"but no ladder rated that policy"
                          + (f" (rated: {', '.join(sorted({r.family for r in other}))})"
                             if other else " (never rated)"),
            })
            continue
        pairs.append(_mk_pair(b, rating, b.grade or "approx"))

    # Flagged proxy panel: the plain wide bench -- the arm nearly every A/B was
    # gated on -- against the shipped always-score rating of the same weights.
    for (cid, key, half), b in sorted(benches.items()):
        if key != "wide_bench":
            continue
        rating = ratings.get((cid, "argmax", frozenset()))
        if rating is None:
            continue
        p = _mk_pair(b, rating, "proxy")
        p.flags.append(
            f"POLICY MISMATCH: bench half is {half} under the plain wide bench; "
            "the rating is the always-score policy")
        pairs.append(p)

    for (cid, fam, guards), r in sorted(ratings.items()):
        has = any(p.checkpoint_id == cid and p.grade != "proxy" for p in pairs)
        if not has:
            excl.append({
                "checkpoint": cid, "kind": "unpaired rating",
                "reason": f"rated {r.elo:.0f} under {fam}{sorted(guards) or ''} "
                          "but no same-policy wide bench exists",
            })
    return pairs, excl


#: cost of one extra measurement, in the units the ops docs use.
LADDER_MINUTES = (40, 60)
BENCH_ARM_GAMES = 50


def gaps(pairs: list[Pair]) -> dict:
    """The cheapest measurements that would thicken the paired set.

    Three kinds, cheapest first. This is recomputed from the registry every
    run, so the "what to rate next" list cannot go stale the way a hand-written
    one would.
    """
    ratings, _ = collect_ratings()
    benches, _ = collect_benches()
    paired = {p.checkpoint_id for p in pairs if p.grade in ("exact", "approx")}

    needs_bench, needs_rating, needs_both = [], [], []
    for (cid, fam, guards), r in sorted(ratings.items()):
        if cid in paired or (cid, "wide_bench_argmax", "greedy") in benches:
            continue
        arm = "wide_bench_argmax" if fam == "argmax" else f"the retired {fam} arm"
        needs_bench.append({
            "checkpoint": cid, "have": f"rating {r.elo:.0f} ({fam})",
            "missing": f"a same-policy wide bench ({arm})",
            "cost": f"one {BENCH_ARM_GAMES}-game bench arm",
        })
    for (cid, key, half), b in sorted(benches.items()):
        if key != "wide_bench_argmax" or half != "greedy" or cid in paired:
            continue
        needs_rating.append({
            "checkpoint": cid, "have": f"argmax bench "
            f"match {_f(b.metrics.get('match_score'), '%.2f')}",
            "missing": "a ladder rating",
            "cost": f"one ladder run (~{LADDER_MINUTES[0]}-{LADDER_MINUTES[1]} min)",
        })
    rated_or_benched = paired | {g["checkpoint"] for g in needs_bench + needs_rating}
    plain = [(b.metrics.get("match_score") or 0.0, cid, b)
             for (cid, key, half), b in benches.items()
             if key == "wide_bench" and half == "sampled"
             and cid not in rated_or_benched]
    for score, cid, b in sorted(plain, reverse=True)[:6]:
        needs_both.append({
            "checkpoint": cid, "have": f"plain sampled bench match {score:.2f}",
            "missing": "an always-score bench and a rating",
            "cost": f"one bench arm + one ladder run "
                    f"(~{LADDER_MINUTES[0]}-{LADDER_MINUTES[1]} min)",
        })
    return {"needs_bench": needs_bench, "needs_rating": needs_rating,
            "needs_both": needs_both}


def _mk_pair(b: Bench, r: Rating, grade: str) -> Pair:
    p = Pair(
        checkpoint_id=b.checkpoint_id, grade=grade, policy=r.policy,
        bench_key=b.key, bench_half=b.half, bench_games=b.games,
        elo=r.elo, elo_ci=[r.ci_low, r.ci_high], elo_se=r.se,
        elo_games=r.games, below_floor=r.below_floor,
        metrics={k: v for k, v in b.metrics.items() if v is not None},
        provenance={"bench": b.source, "rating": r.source},
    )
    if r.below_floor:
        p.flags.append(f"rating is below the calibration floor ({r.levels} rung(s) "
                       "played) -- treat the point estimate as indicative only")
    if r.levels and r.levels < 4:
        p.flags.append(f"only {r.levels} ladder rung(s)")
    if b.grade == "approx":
        p.flags.append("APPROXIMATE: the bench half forfeits when every sample is "
                       "illegal; the rated policy plays a random legal move instead")
    return p


# --------------------------------------------------------------------------- #
# Statistics (stdlib only -- no scipy in this environment)
# --------------------------------------------------------------------------- #
#: two-sided 95% Student-t quantiles by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def _t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    return _T95.get(df, 1.96)


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(_ranks(xs), _ranks(ys))


def perm_p(xs: list[float], ys: list[float], stat, iters: int = 20000) -> float | None:
    """Two-sided permutation p-value for a correlation statistic."""
    obs = stat(xs, ys)
    if obs is None:
        return None
    rng = random.Random(20260804)
    shuf = list(ys)
    hits = 0
    for _ in range(iters):
        rng.shuffle(shuf)
        v = stat(xs, shuf)
        if v is not None and abs(v) >= abs(obs) - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1)


def ols(xs: list[float], ys: list[float]) -> dict | None:
    """``y = a + b x`` with a t-based 95% interval on the slope."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    df = n - 2
    if df <= 0:
        return {"slope": b, "intercept": a, "n": n, "resid_sd": None,
                "slope_se": None, "slope_ci": [None, None]}
    s2 = sum(r * r for r in resid) / df
    se = math.sqrt(s2 / sxx)
    t = _t95(df)
    return {
        "slope": b, "intercept": a, "n": n,
        "resid_sd": math.sqrt(s2),
        "slope_se": se,
        "slope_ci": [b - t * se, b + t * se],
    }


def _binom_se(p: float | None, n: int | None) -> float | None:
    if p is None or not n:
        return None
    p = min(max(float(p), 0.0), 1.0)
    return math.sqrt(max(p * (1 - p), 1e-9) / n)


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
PANELS = [
    ("argmax_exact", "Always-score argmax (exact policy match)", True,
     lambda p: p.grade == "exact" and p.bench_key == "wide_bench_argmax"),
    ("guard_arms", "Guard arms (exact pairs, mixed guard sets -- contrasts only)",
     False,
     lambda p: p.grade == "exact" and p.bench_key.startswith("wide_bench_argmax_")
     and p.bench_key != "wide_bench_argmax_ovar"),
    ("vote_approx", "Vote policy (approximate: fallback differs)", True,
     lambda p: p.grade == "approx" and p.bench_key == "wide_bench"),
    ("proxy_greedy", "Plain-bench GREEDY half vs always-score rating "
     "(POLICY MISMATCH)", True,
     lambda p: p.grade == "proxy" and p.bench_half == "greedy"),
    ("proxy_sampled", "Plain-bench SAMPLED half vs always-score rating "
     "(POLICY MISMATCH)", True,
     lambda p: p.grade == "proxy" and p.bench_half == "sampled"),
]


def analyse(pairs: list[Pair]) -> dict:
    out: dict = {}
    for pid, title, correlate, pred in PANELS:
        rows = [p for p in pairs if pred(p)]
        rows.sort(key=lambda p: p.elo)
        panel: dict = {"title": title, "n": len(rows), "correlate": correlate,
                       "metrics": {}, "rows": [asdict(p) for p in rows]}
        if not correlate:
            panel["contrasts"] = _contrasts(rows)
            out[pid] = panel
            continue
        for name, direction, _desc in METRICS:
            xs, ys, keep = [], [], []
            for p in rows:
                v = p.metrics.get(name)
                if v is None:
                    continue
                xs.append(float(v))
                ys.append(p.elo)
                keep.append(p)
            if len(xs) < 3 or len(set(xs)) < 2:
                panel["metrics"][name] = {
                    "n": len(xs),
                    "note": "no variance" if len(set(xs)) < 2 and xs
                            else "too few paired points",
                }
                continue
            fit = ols(xs, ys)
            r = pearson(xs, ys)
            rho = spearman(xs, ys)
            panel["metrics"][name] = {
                "n": len(xs), "direction": direction,
                "pearson_r": r, "pearson_p": perm_p(xs, ys, pearson),
                "spearman_rho": rho, "spearman_p": perm_p(xs, ys, spearman),
                "fit": fit,
                "r2": (r * r) if r is not None else None,
                **_disagreements(keep, name, direction),
                "bench_se_median": _median([
                    _binom_se(p.metrics.get(name),
                              p.metrics.get("scored_moves") if "blunder" in name
                              else p.bench_games)
                    for p in keep]),
                "elo_se_median": _median([p.elo_se for p in keep]),
            }
        out[pid] = panel
    return out


def _contrasts(rows: list[Pair]) -> list[dict]:
    """Every pairwise comparison in a panel too small or too mixed to regress."""
    out = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            se = math.sqrt(sum((s or 30.0) ** 2 for s in (a.elo_se, b.elo_se)))
            d_elo = b.elo - a.elo
            same_ckpt = a.checkpoint_id == b.checkpoint_id
            same_arm = a.bench_key == b.bench_key
            if same_ckpt:
                kind = "same weights, different guard arm"
            elif same_arm:
                kind = "same guard arm, different weights"
            else:
                kind = ("different weights *and* different guard arms — "
                        "not a clean contrast")
            out.append({
                "a": f"{a.checkpoint_id} [{a.bench_key}]",
                "b": f"{b.checkpoint_id} [{b.bench_key}]",
                "same_checkpoint": same_ckpt, "kind": kind,
                "match_a": a.metrics.get("match_score"),
                "match_b": b.metrics.get("match_score"),
                "elo_a": a.elo, "elo_b": b.elo,
                "elo_delta_z": (abs(d_elo) / se) if se else None,
                "agree": ((b.metrics.get("match_score", 0)
                           - a.metrics.get("match_score", 0)) > 0) == (d_elo > 0),
            })
    return out


def _median(vals) -> float | None:
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _disagreements(rows: list[Pair], metric: str, direction: int) -> dict:
    """Pairs where the bench ordering contradicts the rating ordering.

    Every inversion is counted (that is the rank-agreement statistic in plain
    terms), but only the ones where the Elo gap clears the two ratings'
    combined noise are *named*: an inversion inside the ladder's own error bars
    is not evidence against the bench, it is the ladder being imprecise.
    """
    named, inversions, pairs = [], 0, 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            va, vb = a.metrics.get(metric), b.metrics.get(metric)
            if va is None or vb is None:
                continue
            d_bench = (float(vb) - float(va)) * direction
            d_elo = b.elo - a.elo
            if d_bench == 0 or d_elo == 0:
                continue
            pairs += 1
            if (d_bench > 0) == (d_elo > 0):
                continue
            inversions += 1
            se = math.sqrt(sum((s or 30.0) ** 2 for s in (a.elo_se, b.elo_se)))
            z = (abs(d_elo) / se) if se else None
            if z and z >= 1.96:
                named.append({
                    "better_on_bench": b.checkpoint_id if d_bench > 0 else a.checkpoint_id,
                    "better_on_ladder": b.checkpoint_id if d_elo > 0 else a.checkpoint_id,
                    "bench_delta": abs(d_bench), "elo_delta": abs(d_elo),
                    "elo_delta_z": z,
                })
    named.sort(key=lambda d: -(d["elo_delta_z"] or 0))
    return {
        "pairs_compared": pairs,
        "inversions": inversions,
        "inversion_rate": (inversions / pairs) if pairs else None,
        "significant_disagreements": named,
    }


def conversion(panel: dict, metric: str = "match_score") -> dict | None:
    """Bench points per Elo point, and the delta worth spending a ladder on.

    Two independent floors have to be cleared before a bench difference can be
    confirmed by a rating:

    * the **ladder** must be able to resolve the Elo difference the bench
      delta implies -- two independent ratings differ with
      ``SE = sqrt(2) * SE_rating``, and 80% power at alpha=0.05 needs about
      ``2.8 SE``;
    * the **bench** difference must itself be real -- same arithmetic on the
      bench's own sampling error.

    The operating threshold is the larger of the two.
    """
    m = (panel.get("metrics") or {}).get(metric) or {}
    fit = m.get("fit")
    if not fit or not fit.get("slope"):
        return None
    b = fit["slope"]
    lo, hi = fit.get("slope_ci") or (None, None)
    se_elo = m.get("elo_se_median")
    se_bench = m.get("bench_se_median")
    need_elo = 2.8 * math.sqrt(2) * se_elo if se_elo else None
    ladder_side = (need_elo / b) if (need_elo and b) else None
    bench_side = 2.8 * math.sqrt(2) * se_bench if se_bench else None
    floor = max(x for x in (ladder_side, bench_side) if x is not None) \
        if (ladder_side or bench_side) else None
    games = _median([p["bench_games"] for p in panel["rows"]]) or 50
    # How many bench games a target delta needs, holding the same power.
    power = {}
    for target in (0.05, 0.10, 0.15, 0.20, 0.30):
        if se_bench:
            var = (se_bench ** 2) * games          # per-game score variance
            power[f"{target:.2f}"] = math.ceil(2 * var * (2.8 / target) ** 2)
    return {
        "metric": metric,
        "elo_per_bench_point": b,
        "elo_per_bench_point_ci": [lo, hi],
        "bench_points_per_elo": (1 / b) if b else None,
        "elo_per_001_bench": b * 0.01,
        "rating_se_median": se_elo,
        "bench_se_median": se_bench,
        "bench_games_median": games,
        "ladder_resolvable_elo": need_elo,
        "min_delta_ladder_side": ladder_side,
        "min_delta_bench_side": bench_side,
        "min_delta_worth_a_ladder_run": floor,
        "unexplained_elo_sd": fit.get("resid_sd"),
        "bench_games_needed": power,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _f(v, spec="%.3f", dash="-"):
    return dash if v is None else (spec % v)


def _pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


def render(pairs: list[Pair], panels: dict, exclusions: list[dict],
           conv: dict | None, gap: dict | None = None) -> str:
    L: list[str] = []
    add = L.append
    add(BEGIN_MARK)
    add("")
    add("_Generated by `PYTHONPATH=chess-trainer python -m "
        "chess_trainer.bench_elo_fit --write`. Do not edit this block by hand._")
    add("")

    for pid, panel in panels.items():
        rows = panel["rows"]
        add(f"### {panel['title']}  (n={panel['n']})")
        add("")
        if not rows:
            add("_No pairs._")
            add("")
            continue
        add("| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | "
            "Completion | Elo (95% CI) | Flags |")
        add("|---|---|---|---|---|---|---|---|---|")
        for p in rows:
            m = p["metrics"]
            ci = p["elo_ci"]
            ci_s = (f"{p['elo']:.0f} ({ci[0]:.0f}–{ci[1]:.0f})"
                    if ci[0] is not None else f"{p['elo']:.0f}")
            flags = "below floor" if p["below_floor"] else ""
            if p["grade"] == "proxy":
                flags = ("mismatched policy" + (f"; {flags}" if flags else ""))
            add(f"| `{p['checkpoint_id']}` | {p['bench_key']}/{p['bench_half']} "
                f"| {_f(m.get('match_score'), '%.2f')} "
                f"| {_pct(m.get('blunder_rate'))} "
                f"| {_pct(m.get('severe_blunder_rate'))} "
                f"| {_pct(m.get('fallback_move_rate'))} "
                f"| {_pct(m.get('completion_rate'))} "
                f"| {ci_s} | {flags} |")
        add("")
        if not panel.get("correlate"):
            add("_Every pair here is an exact policy match, but the panel mixes "
                "guard sets, so a correlation across it would be meaningless. "
                "The contrasts are the evidence:_")
            add("")
            for c in panel.get("contrasts", []):
                kind = c["kind"]
                verdict = "agree" if c["agree"] else "**disagree**"
                add(f"- `{c['a']}` (match {_f(c['match_a'], '%.2f')}, Elo "
                    f"{c['elo_a']:.0f}) vs `{c['b']}` (match "
                    f"{_f(c['match_b'], '%.2f')}, Elo {c['elo_b']:.0f}) — {kind}; "
                    f"bench and ladder {verdict} "
                    f"(Elo gap z={_f(c['elo_delta_z'], '%.1f')}).")
            add("")
            continue
        add("| Bench metric | n | Pearson r (p) | Spearman ρ (p) | "
            "Elo per +0.01 | R² | Ordering inversions |")
        add("|---|---|---|---|---|---|---|")
        for name, _d, _desc in METRICS:
            s = panel["metrics"].get(name) or {}
            if not s.get("pearson_r"):
                add(f"| {name} | {s.get('n', 0)} | – | – | – | – | "
                    f"{s.get('note', '–')} |")
                continue
            fit = s.get("fit") or {}
            inv = (f"{s['inversions']}/{s['pairs_compared']} "
                   f"({_pct(s.get('inversion_rate'))})")
            add(f"| {name} | {s['n']} "
                f"| {_f(s.get('pearson_r'), '%.2f')} ({_f(s.get('pearson_p'), '%.3f')}) "
                f"| {_f(s.get('spearman_rho'), '%.2f')} ({_f(s.get('spearman_p'), '%.3f')}) "
                f"| {_f((fit.get('slope') or 0) * 0.01, '%+.1f')} "
                f"| {_f(s.get('r2'), '%.2f')} | {inv} |")
        add("")
        dis = [(n, d) for n, _dd, _ in METRICS
               for d in (panel["metrics"].get(n) or {}).get(
                   "significant_disagreements", [])]
        if dis:
            add("**Ordering disagreements that clear the ladder's own noise** "
                "(z is the Elo gap in units of the two ratings' combined "
                "standard error):")
            add("")
            for name, d in dis:
                add(f"- `{name}`: **{d['better_on_bench']}** is better on the "
                    f"bench (by {d['bench_delta']:.4f}) but **{d['better_on_ladder']}** "
                    f"is better on the ladder (by {d['elo_delta']:.0f} Elo, "
                    f"z={_f(d['elo_delta_z'], '%.1f')}).")
            add("")

    if conv:
        add("### Conversion")
        add("")
        lo, hi = conv["elo_per_bench_point_ci"]
        add(f"- **{conv['elo_per_bench_point']:.0f} Elo per 1.00 "
            f"{conv['metric']}** (95% CI {_f(lo, '%.0f')}–{_f(hi, '%.0f')}), i.e. "
            f"**{conv['elo_per_001_bench']:.1f} Elo per +0.01 match**, or "
            f"{conv['bench_points_per_elo']:.4f} match points per Elo point.")
        add(f"- Rating noise: median rating SE {_f(conv['rating_se_median'], '%.0f')} "
            f"Elo → two ratings must differ by "
            f"{_f(conv['ladder_resolvable_elo'], '%.0f')} Elo before a ladder run "
            "can call it (80% power, α=0.05).")
        add(f"- Bench noise: median bench SE {_f(conv['bench_se_median'], '%.3f')} "
            f"match points at {conv['bench_games_median']:.0f} games → a bench "
            f"delta under {_f(conv['min_delta_bench_side'], '%.2f')} is not "
            "itself a real difference.")
        add(f"- **Minimum bench delta worth a ladder run: "
            f"{_f(conv['min_delta_worth_a_ladder_run'], '%.2f')} match points** "
            f"(~{LADDER_MINUTES[0]}–{LADDER_MINUTES[1]} min per checkpoint).")
        add(f"- Elo the bench cannot explain: residual SD "
            f"{_f(conv['unexplained_elo_sd'], '%.0f')} Elo.")
        add("")
        if conv.get("bench_games_needed"):
            add("Bench games per arm needed to resolve a given match-score "
                "delta at 80% power (α=0.05), for pre-powering an A/B:")
            add("")
            add("| target delta | " + " | ".join(
                f"{k}" for k in conv["bench_games_needed"]) + " |")
            add("|---|" + "---|" * len(conv["bench_games_needed"]))
            add("| games per arm | " + " | ".join(
                str(v) for v in conv["bench_games_needed"].values()) + " |")
            add("")

    if gap:
        add("### Cheapest measurements that would thicken this table")
        add("")
        titles = {
            "needs_bench": "Rated, but never benched under the policy that was rated",
            "needs_rating": "Benched under the shipped policy, but never rated",
            "needs_both": "Bench-only leaders (strongest plain benches with no rating "
                          "and no always-score bench)",
        }
        for gid, title in titles.items():
            rows = gap.get(gid) or []
            if not rows:
                continue
            add(f"**{title}**")
            add("")
            for g in rows:
                add(f"- `{g['checkpoint']}` — has {g['have']}, missing "
                    f"{g['missing']}. Cost: {g['cost']}.")
            add("")

    add("### Exclusions")
    add("")
    if not exclusions:
        add("_None._")
    else:
        by_kind: dict[str, list[str]] = {}
        for e in exclusions:
            by_kind.setdefault(e["kind"], []).append(
                f"`{e['checkpoint']}` — {e['reason']}")
        for kind in sorted(by_kind):
            add(f"**{kind}**")
            add("")
            for line in sorted(set(by_kind[kind])):
                add(f"- {line}")
            add("")
    add("")
    add(END_MARK)
    return "\n".join(L)


def print_console(pairs: list[Pair], panels: dict, conv: dict | None) -> None:
    for pid, panel in panels.items():
        print(f"\n=== {panel['title']} (n={panel['n']}) ===")
        for p in panel["rows"]:
            m = p["metrics"]
            print(f"  {p['checkpoint_id']:26s} {p['bench_key']}/{p['bench_half']:8s} "
                  f"match={_f(m.get('match_score'), '%.2f')} "
                  f"bl={_f(m.get('blunder_rate'), '%.3f')} "
                  f"elo={p['elo']:.0f}"
                  + ("  [below floor]" if p["below_floor"] else ""))
        for name, _d, _x in METRICS:
            s = panel["metrics"].get(name) or {}
            if s.get("pearson_r") is None:
                continue
            print(f"    {name:22s} n={s['n']} r={s['pearson_r']:+.2f} "
                  f"(p={_f(s.get('pearson_p'), '%.3f')})  "
                  f"rho={_f(s.get('spearman_rho'), '%+.2f')} "
                  f"(p={_f(s.get('spearman_p'), '%.3f')})")
    if conv:
        print(f"\n=== Conversion ({conv['metric']}) ===")
        print(f"  {conv['elo_per_bench_point']:.0f} Elo per 1.00 bench point "
              f"(95% CI {_f(conv['elo_per_bench_point_ci'][0], '%.0f')}-"
              f"{_f(conv['elo_per_bench_point_ci'][1], '%.0f')})")
        print(f"  minimum bench delta worth a ladder run: "
              f"{_f(conv['min_delta_worth_a_ladder_run'], '%.2f')}")


def _write_doc(body: str) -> None:
    path = DOC_PATH
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing -- the prose half of the reference "
                         "doc is hand-written; restore it before regenerating.")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if BEGIN_MARK not in text or END_MARK not in text:
        raise SystemExit(f"{path} has no {BEGIN_MARK} .. {END_MARK} block.")
    head, _, rest = text.partition(BEGIN_MARK)
    _, _, tail = rest.partition(END_MARK)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(head + body + tail)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--write", action="store_true",
                    help="regenerate the block in docs/research/BENCH_VS_ELO.md "
                         "and docs/research/bench_vs_elo.json")
    ap.add_argument("--json", action="store_true", help="print the payload as JSON")
    args = ap.parse_args()

    pairs, exclusions = build_pairs()
    panels = analyse(pairs)
    conv = conversion(panels.get("argmax_exact") or {})
    gap = gaps(pairs)
    payload = {
        "sources": {
            "registry": os.path.join(CONFIG.data_dir, "checkpoints.json"),
            "runs": run_status.runs_dir(),
        },
        "policy_families": list(FAMILIES),
        "pairs": [asdict(p) for p in pairs],
        "panels": panels,
        "conversion": conv,
        "gaps": gap,
        "exclusions": exclusions,
    }
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False, default=float))
        return
    print_console(pairs, panels, conv)
    if args.write:
        _write_doc(render(pairs, panels, exclusions, conv, gap))
        with open(JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False, default=float)
            fh.write("\n")
        print(f"wrote {JSON_PATH}")


if __name__ == "__main__":
    main()
