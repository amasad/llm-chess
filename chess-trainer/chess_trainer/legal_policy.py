"""
legal_policy -- improve the move ranking the shipped engine actually uses
============================================================================

The served terse policy does not decode one token at a time.  It teacher-forces
every legal UCI completion and plays the sequence-logprob argmax.  This module
contains the pure mathematics and statistics for teaching and evaluating that
same policy:

* a KL-regularized soft improvement target over a *complete* legal action set;
* deterministic phase/severity stratification and position-disjoint holdout;
* held-out ranking metrics under a normalized legal-action distribution; and
* game-clustered bootstrap intervals (a game, not a move, is the resampling
  unit, because moves within one game are correlated).

Provider calls, Stockfish processes, checkpointing, and Object Storage live in
``legal_policy_run.py``.  Keeping the functions here pure makes the experiment's
most important claims cheap to test exactly.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import defaultdict
from typing import Callable, Iterable, Sequence

import chess


BLUNDER_CP = 100
SEVERE_BLUNDER_CP = 300


def stable_softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Normalize finite scores without overflow.

    ``temperature`` is expressed in the same units as ``scores``.  The helper is
    intentionally strict: silently accepting NaN would poison the registered
    JSON pack and later make JavaScript readers fall back as if it were absent.
    """

    if not scores:
        raise ValueError("softmax needs at least one score")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    xs = [float(x) / temperature for x in scores]
    if not all(math.isfinite(x) for x in xs):
        raise ValueError("softmax scores must all be finite")
    peak = max(xs)
    weights = [math.exp(x - peak) for x in xs]
    total = sum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("softmax normalization failed")
    return [w / total for w in weights]


def improved_target(
    parent_log_scores: Sequence[float],
    stockfish_values_cp: Sequence[float],
    *,
    value_temperature_cp: float = 120.0,
    improvement_mix: float = 0.80,
    uniform_floor: float = 0.02,
) -> tuple[list[float], list[float]]:
    """Return ``(parent_policy, improved_target)`` over every legal action.

    The unconstrained regularized policy-improvement solution is

    ``q_kl(a) ∝ p_parent(a) * exp((V(a) - max(V)) / temperature)``.

    This maximizes expected Stockfish value while paying
    ``temperature * KL(q || p_parent)``.  We then conservatively interpolate
    with the frozen parent and a small uniform component:

    ``q = floor*Uniform + (1-floor)*((1-mix)*p + mix*q_kl)``.

    The interpolation is deliberate.  Near-equivalent moves retain probability
    mass, all legal alternatives remain represented, and a tactical outlier
    cannot turn the target into an accidental one-hot label.  The training
    objective still uses the exact soft ``q`` weights; no action-value head or
    harness policy is introduced.
    """

    if len(parent_log_scores) != len(stockfish_values_cp):
        raise ValueError(
            f"misaligned actions: {len(parent_log_scores)} parent scores vs "
            f"{len(stockfish_values_cp)} Stockfish values"
        )
    if not parent_log_scores:
        raise ValueError("target needs at least one legal action")
    if not (0.0 <= improvement_mix <= 1.0):
        raise ValueError("improvement_mix must be in [0, 1]")
    if not (0.0 <= uniform_floor < 1.0):
        raise ValueError("uniform_floor must be in [0, 1)")

    parent = stable_softmax(parent_log_scores)
    best = max(float(v) for v in stockfish_values_cp)
    tilted_logits = [
        math.log(max(p, 1e-300)) + (float(v) - best) / value_temperature_cp
        for p, v in zip(parent, stockfish_values_cp)
    ]
    improved = stable_softmax(tilted_logits)
    n = len(parent)
    target = [
        uniform_floor / n
        + (1.0 - uniform_floor)
        * ((1.0 - improvement_mix) * p + improvement_mix * q)
        for p, q in zip(parent, improved)
    ]
    # One final normalization removes floating-point accumulation error.  It
    # does not change the target construction.
    z = sum(target)
    target = [x / z for x in target]
    if not math.isclose(sum(target), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError("target probabilities did not normalize")
    if any((not math.isfinite(x)) or x <= 0 for x in target):
        raise AssertionError("target must give every legal action finite positive mass")
    return parent, target


def phase_bucket(board: chess.Board) -> str:
    """Coarse, deterministic game phase from only the FEN.

    The task-286 merge intentionally discarded game ids, but retained full FENs.
    Piece count and the FEN fullmove counter therefore provide a reproducible
    phase label without inventing unavailable provenance.
    """

    non_pawn_non_king = sum(
        len(board.pieces(pt, color))
        for color in (chess.WHITE, chess.BLACK)
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    if non_pawn_non_king <= 6 or board.fullmove_number >= 50:
        return "endgame"
    if board.fullmove_number <= 15 and non_pawn_non_king >= 10:
        return "opening"
    return "middlegame"


def severity_bucket(cp_regret: float) -> str:
    """Use the project's standard blunder thresholds for a parent top choice."""

    if cp_regret >= SEVERE_BLUNDER_CP:
        return "severe"
    if cp_regret >= BLUNDER_CP:
        return "blunder"
    return "sound"


def stable_key(seed: int, text: str) -> str:
    """A process-independent deterministic ordering key."""

    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def stratified_split(
    rows: Sequence[dict],
    *,
    total: int,
    holdout_fraction: float,
    seed: int,
    stratum_key: str = "stratum",
) -> list[dict]:
    """Round-robin strata into a fixed pack, then split each stratum by FEN.

    Sparse strata are exhausted rather than duplicated.  The remainder is
    filled round-robin from strata that still have rows, so the output is always
    exactly ``total`` when enough inputs exist.  Holdout assignment happens
    *within each selected stratum*, preventing a severity or phase bucket from
    disappearing from one side merely because its global hash happened to land
    unevenly.
    """

    if total <= 0:
        raise ValueError("total must be positive")
    if not (0.0 < holdout_fraction < 1.0):
        raise ValueError("holdout_fraction must be between 0 and 1")
    if len(rows) < total:
        raise ValueError(f"need {total} rows, only {len(rows)} available")

    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row[stratum_key])].append(dict(row))
    for bucket in buckets.values():
        bucket.sort(key=lambda r: stable_key(seed, r["fen"]))

    selected: list[dict] = []
    strata = sorted(buckets)
    cursor = {s: 0 for s in strata}
    while len(selected) < total:
        advanced = False
        for stratum in strata:
            i = cursor[stratum]
            if i >= len(buckets[stratum]):
                continue
            selected.append(buckets[stratum][i])
            cursor[stratum] += 1
            advanced = True
            if len(selected) == total:
                break
        if not advanced:
            raise AssertionError("stratified selection exhausted unexpectedly")

    chosen: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        chosen[str(row[stratum_key])].append(row)
    out: list[dict] = []
    for stratum in sorted(chosen):
        group = sorted(chosen[stratum], key=lambda r: stable_key(seed + 1, r["fen"]))
        n_holdout = max(1, round(len(group) * holdout_fraction))
        # A singleton cannot be both train and holdout.  Keep it in training;
        # the pack-level report makes sparse strata visible.
        if len(group) == 1:
            n_holdout = 0
        for i, row in enumerate(group):
            row["split"] = "holdout" if i < n_holdout else "train"
            out.append(row)
    return sorted(out, key=lambda r: (r["split"], r["stratum"], stable_key(seed, r["fen"])))


def ranking_metrics(
    rows: Sequence[dict],
    probability_fn: Callable[[dict], Sequence[float]],
    *,
    parent_probability_fn: Callable[[dict], Sequence[float]] | None = None,
) -> dict:
    """Aggregate full-action ranking quality on a frozen position pack."""

    if not rows:
        raise ValueError("ranking metrics need at least one position")
    agreements: list[float] = []
    expected_regrets: list[float] = []
    blunder_probs: list[float] = []
    severe_probs: list[float] = []
    entropies: list[float] = []
    top_changed: list[float] = []
    top_improved: list[float] = []
    top_worsened: list[float] = []
    mean_abs_changes: list[float] = []
    kl_from_parent: list[float] = []

    for row in rows:
        actions = row["actions"]
        probs = [float(x) for x in probability_fn(row)]
        if len(probs) != len(actions):
            raise ValueError("probability/action length mismatch")
        if not math.isclose(sum(probs), 1.0, abs_tol=1e-6):
            raise ValueError("action probabilities are not normalized")
        regrets = [float(a["cp_regret"]) for a in actions]
        top = max(range(len(probs)), key=probs.__getitem__)
        best = min(range(len(regrets)), key=regrets.__getitem__)
        agreements.append(float(top == best))
        expected_regrets.append(sum(p * r for p, r in zip(probs, regrets)))
        blunder_probs.append(sum(p for p, r in zip(probs, regrets) if r >= BLUNDER_CP))
        severe_probs.append(
            sum(p for p, r in zip(probs, regrets) if r >= SEVERE_BLUNDER_CP)
        )
        entropies.append(-sum(p * math.log(max(p, 1e-300)) for p in probs))

        if parent_probability_fn is not None:
            parent = [float(x) for x in parent_probability_fn(row)]
            if len(parent) != len(probs):
                raise ValueError("parent/current probability length mismatch")
            ptop = max(range(len(parent)), key=parent.__getitem__)
            top_changed.append(float(top != ptop))
            top_improved.append(float(regrets[top] < regrets[ptop]))
            top_worsened.append(float(regrets[top] > regrets[ptop]))
            mean_abs_changes.append(
                sum(abs(a - b) for a, b in zip(probs, parent)) / len(probs)
            )
            kl_from_parent.append(
                sum(
                    p * (math.log(max(p, 1e-300)) - math.log(max(q, 1e-300)))
                    for p, q in zip(probs, parent)
                )
            )

    result = {
        "positions": len(rows),
        "top_choice_agreement": statistics.fmean(agreements),
        "expected_cp_regret": statistics.fmean(expected_regrets),
        "blunder_probability": statistics.fmean(blunder_probs),
        "severe_blunder_probability": statistics.fmean(severe_probs),
        "mean_legal_entropy": statistics.fmean(entropies),
    }
    if parent_probability_fn is not None:
        result["ranking_change"] = {
            "top_choice_changed": statistics.fmean(top_changed),
            "top_choice_improved": statistics.fmean(top_improved),
            "top_choice_worsened": statistics.fmean(top_worsened),
            "mean_abs_probability_change": statistics.fmean(mean_abs_changes),
            "mean_kl_from_parent": statistics.fmean(kl_from_parent),
        }
    return result


def _record_match_score(record: dict) -> float:
    return 1.0 if record["result"] == "win" else 0.5 if record["result"] == "draw" else 0.0


def _ratio(records: Sequence[dict], numerator: str, denominator: str) -> float:
    den = sum(float(r.get(denominator, 0)) for r in records)
    return (
        sum(float(r.get(numerator, 0)) for r in records) / den
        if den
        else float("nan")
    )


def _quantile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    at = (len(vals) - 1) * q
    lo, hi = math.floor(at), math.ceil(at)
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - at) + vals[hi] * (at - lo)


def game_clustered_metrics(
    records: Sequence[dict], *, samples: int = 5000, seed: int = 0
) -> dict:
    """Point estimates and 95% CIs with whole games as bootstrap clusters."""

    records = list(records)
    if not records:
        raise ValueError("clustered metrics need at least one game")

    def estimate(rs: Sequence[dict]) -> tuple[float, float, float]:
        return (
            statistics.fmean(_record_match_score(r) for r in rs),
            _ratio(rs, "blunders", "scored_moves"),
            _ratio(rs, "severe_blunders", "scored_moves"),
        )

    point = estimate(records)
    rng = random.Random(seed)
    draws = [[], [], []]
    n = len(records)
    for _ in range(samples):
        vals = estimate([records[rng.randrange(n)] for _ in range(n)])
        for i, value in enumerate(vals):
            if math.isfinite(value):
                draws[i].append(value)
    names = ("match_score", "blunder_rate", "severe_blunder_rate")
    out = {"games": n}
    for name, value, boot in zip(names, point, draws):
        out[name] = value
        out[f"{name}_ci95"] = [_quantile(boot, 0.025), _quantile(boot, 0.975)]
    return out


def game_clustered_difference(
    treatment: Sequence[dict],
    control: Sequence[dict],
    *,
    samples: int = 5000,
    seed: int = 0,
) -> dict:
    """Bootstrap treatment-minus-control deltas, resampling games per arm."""

    treatment, control = list(treatment), list(control)
    if not treatment or not control:
        raise ValueError("difference needs games from both arms")
    rng = random.Random(seed)

    def est(rs: Sequence[dict]) -> tuple[float, float, float]:
        return (
            statistics.fmean(_record_match_score(r) for r in rs),
            _ratio(rs, "blunders", "scored_moves"),
            _ratio(rs, "severe_blunders", "scored_moves"),
        )

    t0, c0 = est(treatment), est(control)
    boot = [[], [], []]
    for _ in range(samples):
        ts = [treatment[rng.randrange(len(treatment))] for _ in treatment]
        cs = [control[rng.randrange(len(control))] for _ in control]
        delta = [a - b for a, b in zip(est(ts), est(cs))]
        for i, value in enumerate(delta):
            if math.isfinite(value):
                boot[i].append(value)
    names = ("match_score", "blunder_rate", "severe_blunder_rate")
    return {
        name: {
            "delta": t - c,
            "ci95": [_quantile(vals, 0.025), _quantile(vals, 0.975)],
            "probability_below_zero": sum(v < 0 for v in vals) / len(vals),
        }
        for name, t, c, vals in zip(names, t0, c0, boot)
    }


def count_by(rows: Iterable[dict], key: str) -> dict[str, int]:
    """Small JSON-report helper."""

    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row[key])] += 1
    return dict(sorted(counts.items()))