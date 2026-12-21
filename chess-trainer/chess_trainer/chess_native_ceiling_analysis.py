"""Offline statistical analysis for the frozen native-ceiling experiment.

Public API
==========
``analyze_ceiling(calibration_records, candidate_records, *, sealed,
bootstrap_draws=10000, bootstrap_seed=588000, plan_path=None)`` accepts two
lists of mappings and returns a JSON-serialisable dictionary.  It never starts
an engine, loads a model, uses a provider, or writes a file.

Candidate rows have ``opening_id``, ``family_id``, ``model_is_white`` (bool),
``rung`` (one of the eight UCI settings), and ``result`` (``win``, ``draw``,
or ``loss``, from the model's viewpoint).

Calibration rows have ``opening_id``, ``family_id``, and ``result`` from the
lower setting's viewpoint.  Settings may be expressed either as ``low`` and
``high`` (aliases ``low_setting``/``high_setting``) plus ``low_is_white``, or
as ``white_setting`` and ``black_setting``.  In the latter form the lower
setting is inferred.  An
optional positive ``weight`` is carried unchanged through fitting and
resampling.  Optional ``termination``/``capped`` fields are used only for the
terminal-versus-cap inventory.

The caller must pass ``sealed=True``.  Incomplete sealed tables produce an
explicit incomplete summary and no rating.  Inputs are checked against the
opening IDs/families and design in the pinned frozen plan.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA = "chess-native-ceiling-analysis/1"
RUNG_SETTINGS = (1700, 1900, 2000, 2100, 2300, 2500, 2700, 2900)
ANCHOR = 1900
TARGET = 2000
DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 588_000
_LOG10_OVER_400 = math.log(10.0) / 400.0
_HERE = Path(__file__).resolve()
DEFAULT_PLAN_PATH = (
    _HERE.parents[1]
    / "docs/research/chess_native_reference/ceiling/plan.frozen.json"
)


class CeilingAnalysisError(ValueError):
    """The supplied evidence is malformed or violates the frozen design."""


def _read_design(plan_path: str | Path | None) -> tuple[dict, dict]:
    path = Path(plan_path) if plan_path is not None else DEFAULT_PLAN_PATH
    try:
        plan_bytes = path.read_bytes()
        plan = json.loads(plan_bytes)
        ceiling_dir = path.parent
        pins = json.loads((ceiling_dir / "pins.json").read_text())
        opening_bytes = (ceiling_dir / plan["opening_protocol"]["input"]).read_bytes()
        openings = json.loads(opening_bytes)
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise CeilingAnalysisError(f"cannot read frozen ceiling design: {exc}") from exc

    pin_by_name = {Path(x["path"]).name: x["sha256"] for x in pins["files"]}
    for name, payload in (("plan.frozen.json", plan_bytes), ("openings.json", opening_bytes)):
        if hashlib.sha256(payload).hexdigest() != pin_by_name.get(name):
            raise CeilingAnalysisError(f"frozen input pin mismatch: {name}")
    if (
        tuple(plan["opponent"]["rungs_uci_elo"]) != RUNG_SETTINGS
        or plan["calibration"]["internal_anchor"] != ANCHOR
        or plan["candidate"]["max_games"] != 512
        or plan["calibration"]["total_games"] != 704
    ):
        raise CeilingAnalysisError("frozen plan does not match ceiling analysis design")
    return plan, openings


def _records(value: Any, name: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise CeilingAnalysisError(f"{name} must be a list of mappings")
    if any(not isinstance(row, Mapping) for row in value):
        raise CeilingAnalysisError(f"every {name} row must be a mapping")
    return value


def _score(value: Any) -> float:
    if value not in ("win", "draw", "loss"):
        raise CeilingAnalysisError("result must be win, draw, or loss")
    return {"win": 1.0, "draw": 0.5, "loss": 0.0}[value]


def _weight(row: Mapping[str, Any]) -> float:
    try:
        value = float(row.get("weight", 1.0))
    except (TypeError, ValueError) as exc:
        raise CeilingAnalysisError("weight must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise CeilingAnalysisError("weight must be a positive finite number")
    return value


def _is_cap(row: Mapping[str, Any]) -> bool:
    if row.get("capped") is True:
        return True
    return str(row.get("termination", "")).lower() in {
        "cap", "ply_cap", "max_plies", "max-ply-cap", "300_ply_cap"
    }


def _normalise(
    calibration: list[Mapping[str, Any]],
    candidate: list[Mapping[str, Any]],
    plan: dict,
    openings: dict,
) -> tuple[list[dict], list[dict], dict]:
    candidate_openings = {row[0]: row[2] for row in openings["candidate"]}
    calibration_openings = {row[0]: row[2] for row in openings["calibration"]}
    edges = {tuple(edge) for edge in (
        plan["calibration"]["adjacent_edges"] + plan["calibration"]["skip_edges"]
    )}
    out_cand, out_cal = [], []
    candidate_keys, calibration_keys = set(), set()

    for row in candidate:
        opening = str(row.get("opening_id", ""))
        family = str(row.get("family_id", ""))
        if opening not in candidate_openings or candidate_openings[opening] != family:
            raise CeilingAnalysisError(f"candidate opening/family is not frozen: {opening}")
        if type(row.get("model_is_white")) is not bool:
            raise CeilingAnalysisError("model_is_white must be bool")
        try:
            rung = int(row["rung"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CeilingAnalysisError("candidate rung is required") from exc
        if rung not in RUNG_SETTINGS:
            raise CeilingAnalysisError(f"unknown candidate rung: {rung}")
        key = (opening, rung, row["model_is_white"])
        if key in candidate_keys:
            raise CeilingAnalysisError(f"duplicate candidate game cell: {key}")
        candidate_keys.add(key)
        out_cand.append({
            "opening": opening, "family": family, "rung": rung,
            "white": row["model_is_white"], "score": _score(row.get("result")),
            "result": row.get("result"), "weight": _weight(row), "cap": _is_cap(row),
        })

    for row in calibration:
        opening = str(row.get("opening_id", ""))
        family = str(row.get("family_id", ""))
        if opening not in calibration_openings or calibration_openings[opening] != family:
            raise CeilingAnalysisError(f"calibration opening/family is not frozen: {opening}")
        if any(key in row for key in ("low", "high", "low_setting", "high_setting")):
            try:
                low = int(row["low"] if "low" in row else row["low_setting"])
                high = int(row["high"] if "high" in row else row["high_setting"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CeilingAnalysisError("both low and high settings are required") from exc
            if type(row.get("low_is_white")) is not bool:
                raise CeilingAnalysisError("low_is_white must be bool with low/high settings")
            low_white = row["low_is_white"]
        else:
            try:
                white, black = int(row["white_setting"]), int(row["black_setting"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CeilingAnalysisError(
                    "calibration needs low/high or white_setting/black_setting"
                ) from exc
            low, high = min(white, black), max(white, black)
            low_white = white == low
        if (low, high) not in edges:
            raise CeilingAnalysisError(f"calibration edge is not frozen: {(low, high)}")
        key = (opening, low, high, low_white)
        if key in calibration_keys:
            raise CeilingAnalysisError(f"duplicate calibration game cell: {key}")
        calibration_keys.add(key)
        out_cal.append({
            "opening": opening, "family": family, "low": low, "high": high,
            "low_white": low_white, "score": _score(row.get("result")),
            "result": row.get("result"), "weight": _weight(row), "cap": _is_cap(row),
        })

    expected_candidate = {
        (opening, rung, white)
        for opening in candidate_openings for rung in RUNG_SETTINGS for white in (False, True)
    }
    expected_calibration = {
        (opening, low, high, low_white)
        for opening in calibration_openings for low, high in edges
        for low_white in (False, True)
    }
    complete = candidate_keys == expected_candidate and calibration_keys == expected_calibration
    completeness = {
        "complete": complete,
        "candidate": {
            "observed": len(candidate_keys), "expected": len(expected_candidate),
            "missing": len(expected_candidate - candidate_keys),
        },
        "calibration": {
            "observed": len(calibration_keys), "expected": len(expected_calibration),
            "missing": len(expected_calibration - calibration_keys),
        },
    }
    return out_cal, out_cand, completeness


def _prob(a: float, b: float) -> float:
    z = max(-700.0, min(700.0, _LOG10_OVER_400 * (a - b)))
    return 1.0 / (1.0 + math.exp(-z))


def _fit_calibration(rows: Sequence[dict], multipliers: Mapping[str, int]) -> dict | None:
    free = [r for r in RUNG_SETTINGS if r != ANCHOR]
    index = {r: i for i, r in enumerate(free)}

    def objective(values: Sequence[float]) -> tuple[float, list[float]]:
        ratings = {ANCHOR: float(ANCHOR), **{r: float(values[index[r]]) for r in free}}
        loss = 0.0
        grad = [0.0] * len(free)
        for row in rows:
            weight = row["weight"] * multipliers.get(row["family"], 0)
            if not weight:
                continue
            p = _prob(ratings[row["low"]], ratings[row["high"]])
            s = row["score"]
            loss -= weight * (s * math.log(max(p, 1e-300))
                              + (1.0 - s) * math.log(max(1.0 - p, 1e-300)))
            common = weight * (p - s) * _LOG10_OVER_400
            if row["low"] != ANCHOR:
                grad[index[row["low"]]] += common
            if row["high"] != ANCHOR:
                grad[index[row["high"]]] -= common
        return loss, grad

    # A draw supplies support in both directions.  Otherwise every node must
    # still have observed directed support; optimizer/Hessian checks below
    # catch less local forms of separation.
    active = [r for r in rows if multipliers.get(r["family"], 0)]
    if not active:
        return None
    try:
        from scipy.optimize import minimize
        start = [float(r) for r in free]
        fitted = minimize(
            lambda x: objective(x)[0], start,
            jac=lambda x: objective(x)[1], method="BFGS",
            options={"gtol": 1e-8, "maxiter": 2000},
        )
        values = [float(x) for x in fitted.x]
        # BFGS occasionally reports precision loss at an already excellent
        # optimum, so inspect the score equations rather than success alone.
        _, gradient = objective(values)
        if max(abs(x) for x in gradient) > 1e-5:
            return None
    except ImportError:
        # Dependency-free gradient descent fallback; deliberately returns no
        # estimate rather than inventing one if convergence is not demonstrated.
        values = [float(r) for r in free]
        for iteration in range(20_000):
            _, gradient = objective(values)
            norm = max(abs(x) for x in gradient)
            if norm < 1e-6:
                break
            step = 1000.0 / math.sqrt(iteration + 100.0)
            values = [x - step * g for x, g in zip(values, gradient)]
        else:
            return None
    if any(not math.isfinite(x) or abs(x - ANCHOR) > 5000 for x in values):
        return None
    ratings = {ANCHOR: float(ANCHOR), **{r: values[index[r]] for r in free}}

    # Require connected, two-sided empirical support.  This rejects all-win
    # calibration boundaries without adding pseudocounts.
    graph = defaultdict(set)
    wins = Counter()
    for row in active:
        graph[row["low"]].add(row["high"])
        graph[row["high"]].add(row["low"])
        if row["score"] > 0:
            wins[row["low"]] += 1
        if row["score"] < 1:
            wins[row["high"]] += 1
    seen, stack = {ANCHOR}, [ANCHOR]
    while stack:
        stack.extend(graph[stack.pop()] - seen)
        seen.update(stack)
    if seen != set(RUNG_SETTINGS) or any(wins[r] == 0 for r in RUNG_SETTINGS):
        return None
    return ratings


def _fit_candidate(
    rows: Sequence[dict], ratings: Mapping[int, float], multipliers: Mapping[str, int]
) -> float | None:
    active = [r for r in rows if multipliers.get(r["family"], 0)]
    total = sum(r["weight"] * multipliers[r["family"]] for r in active)
    scored = sum(r["weight"] * multipliers[r["family"]] * r["score"] for r in active)
    if not active or scored <= 0 or scored >= total:
        return None

    lo, hi = -5000.0, 8000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        equation = sum(
            row["weight"] * multipliers[row["family"]]
            * (row["score"] - _prob(mid, ratings[row["rung"]]))
            for row in active
        )
        if equation > 0:
            lo = mid
        else:
            hi = mid
    value = (lo + hi) / 2
    return value if math.isfinite(value) else None


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _wdl(rows: Sequence[dict]) -> dict:
    result: dict[str, dict[str, dict[str, int]]] = {}
    for rung in RUNG_SETTINGS:
        colors = {}
        for white, label in ((True, "white"), (False, "black")):
            subset = [r for r in rows if r["rung"] == rung and r["white"] is white]
            colors[label] = dict(Counter(r["result"] for r in subset))
            for outcome in ("win", "draw", "loss"):
                colors[label].setdefault(outcome, 0)
        result[str(rung)] = colors
    return result


def _calibration_wdl(rows: Sequence[dict]) -> dict:
    result = {}
    for low, high in sorted({(r["low"], r["high"]) for r in rows}):
        colors = {}
        for low_white, label in ((True, "white"), (False, "black")):
            subset = [
                r for r in rows
                if r["low"] == low and r["high"] == high
                and r["low_white"] is low_white
            ]
            colors[label] = dict(Counter(r["result"] for r in subset))
            for outcome in ("win", "draw", "loss"):
                colors[label].setdefault(outcome, 0)
        result[f"{low}-{high}"] = colors
    return result


def _family_scores(rows: Sequence[dict], draws: int, seed: int) -> dict:
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    output = {}
    for offset, (family, family_rows) in enumerate(sorted(by_family.items())):
        by_opening: dict[str, list[dict]] = defaultdict(list)
        for row in family_rows:
            by_opening[row["opening"]].append(row)
        opening_scores = [
            sum(x["score"] * x["weight"] for x in values)
            / sum(x["weight"] for x in values)
            for values in by_opening.values()
        ]
        mean = sum(
            x["score"] * x["weight"] for x in family_rows
        ) / sum(x["weight"] for x in family_rows)
        interval = None
        if len(opening_scores) >= 2 and len(set(opening_scores)) > 1 and draws > 0:
            rng = random.Random(seed + offset)
            samples = [
                sum(rng.choice(opening_scores) for _ in opening_scores) / len(opening_scores)
                for _ in range(draws)
            ]
            interval = [_percentile(samples, .025), _percentile(samples, .975)]
        output[family] = {
            "games": len(family_rows), "openings": len(opening_scores),
            "score": mean, "cluster_95": interval,
            "cluster_uncertainty": "available" if interval else "unavailable_degenerate",
        }
    return output


def analyze_ceiling(
    calibration_records: list[Mapping[str, Any]],
    candidate_records: list[Mapping[str, Any]],
    *,
    sealed: bool,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    plan_path: str | Path | None = None,
) -> dict[str, Any]:
    """Perform the one frozen, independent analysis described in the module docs."""
    if sealed is not True:
        raise CeilingAnalysisError("analysis requires sealed=True after all games are supplied")
    if type(bootstrap_draws) is not int or bootstrap_draws < 0:
        raise CeilingAnalysisError("bootstrap_draws must be a non-negative integer")
    if type(bootstrap_seed) is not int:
        raise CeilingAnalysisError("bootstrap_seed must be an integer")
    plan, openings = _read_design(plan_path)
    calibration = _records(calibration_records, "calibration_records")
    candidate = _records(candidate_records, "candidate_records")
    cal, cand, completeness = _normalise(calibration, candidate, plan, openings)
    inventory = {
        "candidate": {"games": len(cand), "caps": sum(x["cap"] for x in cand)},
        "calibration": {"games": len(cal), "caps": sum(x["cap"] for x in cal)},
    }
    for value in inventory.values():
        value["terminal"] = value["games"] - value["caps"]
    base = {
        "schema": SCHEMA,
        "design": {
            "rungs": list(RUNG_SETTINGS), "anchor": ANCHOR,
            "target": TARGET, "logistic_elo_scale": 400,
            "bootstrap_draws": bootstrap_draws, "bootstrap_seed": bootstrap_seed,
            "uncertainty_unit": "joint family cluster; no iid game uncertainty",
        },
        "completeness": completeness,
        "inventory": inventory,
        "rung_wdl_by_model_color": _wdl(cand),
        "calibration_edge_wdl_by_low_color": _calibration_wdl(cal),
        "family_scores": _family_scores(cand, bootstrap_draws, bootstrap_seed),
    }
    if not completeness["complete"]:
        base.update({
            "status": "incomplete",
            "calibration": {"rung_estimates": None, "cluster_95": None},
            "candidate": {
                "rating": None, "cluster_95": None,
                "classification": "incomplete", "target": "unresolved",
            },
        })
        return base

    families = sorted({x["family"] for x in cal + cand})
    unit = {family: 1 for family in families}
    ratings = _fit_calibration(cal, unit)
    candidate_rating = _fit_candidate(cand, ratings, unit) if ratings else None
    panel = bool(
        ratings and min(ratings.values()) < TARGET < max(ratings.values())
    )
    inside = bool(
        ratings and candidate_rating is not None
        and min(ratings.values()) <= candidate_rating <= max(ratings.values())
    )
    base["calibration"] = {
        "rung_estimates": (
            {str(r): ratings[r] for r in RUNG_SETTINGS} if ratings else None
        ),
        "cluster_95": None,
        "panel_supported_below_and_above_2000": panel,
    }
    if ratings is None or candidate_rating is None or not panel or not inside:
        reason = (
            "unidentified_or_saturated" if ratings is None or candidate_rating is None
            else "unsupported_panel" if not panel else "candidate_outside_panel"
        )
        base.update({
            "status": reason,
            "candidate": {
                "rating": None, "cluster_95": None,
                "classification": reason, "target": "unresolved",
                "uncertainty": "unavailable",
            },
        })
        return base

    candidate_boot: list[float] = []
    rung_boot: dict[int, list[float]] = {r: [] for r in RUNG_SETTINGS}
    rng = random.Random(bootstrap_seed)
    unavailable = False
    for _ in range(bootstrap_draws):
        counts = Counter(rng.choice(families) for _ in families)
        draw_ratings = _fit_calibration(cal, counts)
        draw_candidate = (
            _fit_candidate(cand, draw_ratings, counts) if draw_ratings else None
        )
        if (
            draw_ratings is None or draw_candidate is None
            or not min(draw_ratings.values()) < TARGET < max(draw_ratings.values())
            or not min(draw_ratings.values()) <= draw_candidate <= max(draw_ratings.values())
        ):
            unavailable = True
            break
        candidate_boot.append(draw_candidate)
        for rung in RUNG_SETTINGS:
            rung_boot[rung].append(draw_ratings[rung])

    if bootstrap_draws == 0 or unavailable or len(candidate_boot) != bootstrap_draws:
        base.update({
            "status": "uncertainty_unavailable",
            "candidate": {
                "rating": candidate_rating, "cluster_95": None,
                "classification": "uncertainty_unavailable",
                "target": "unresolved", "uncertainty": "unavailable",
            },
        })
        return base

    interval = [_percentile(candidate_boot, .025), _percentile(candidate_boot, .975)]
    width = interval[1] - interval[0]
    rung_intervals = {
        str(r): [_percentile(rung_boot[r], .025), _percentile(rung_boot[r], .975)]
        for r in RUNG_SETTINGS
    }
    base["calibration"]["cluster_95"] = rung_intervals
    if interval[0] >= TARGET:
        target = "clears"
    elif interval[1] < TARGET:
        target = "fails"
    else:
        target = "unresolved"
    classification = "insufficient_precision" if width > 200 else target
    base.update({
        "status": classification,
        "candidate": {
            "rating": candidate_rating, "cluster_95": interval,
            "interval_width": width, "classification": classification,
            "target": target, "uncertainty": "available",
        },
    })
    return base


__all__ = [
    "CeilingAnalysisError", "DEFAULT_BOOTSTRAP_DRAWS",
    "DEFAULT_BOOTSTRAP_SEED", "DEFAULT_PLAN_PATH", "analyze_ceiling",
]