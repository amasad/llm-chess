"""Gain between two Elo-ladder results, with a bootstrap 95% interval.

Each ladder result (the ``ELO_RESULT_PATH`` JSON) lists rungs with W/D/L. The
gain is candidate Elo minus incumbent Elo. For the interval, every rung of
both ladders is resampled from its own observed W/D/L proportions (a
parametric bootstrap), both fits are recomputed with the ladder's own
``fit_elo``, and the difference is taken. A resampled fit that leaves the
ladder (a clean sweep or a shutout) is clamped to its bracket: the top rung
for a sweep and the bottom rung for a shutout. That clamp is conservative for
a candidate sweeping the top and understates its gain.

Usage: python -m chess_trainer.ladder_gain <candidate.json> <incumbent.json>
"""
from __future__ import annotations

import json
import random
import sys

from chess_trainer.elo_ladder import fit_elo

DRAWS, SEED = 2000, 20261124


def _levels(doc: dict) -> list[tuple[int, int, int, int]]:
    return [(int(l["opponent_elo"]), l["wins"], l["draws"], l["losses"])
            for l in doc["levels"] if l.get("games")]


def _point(levels) -> float:
    # fit_elo takes the score in POINTS (wins + half draws), not a fraction.
    fit = fit_elo([(o, w + d + l, w + 0.5 * d) for o, w, d, l in levels])
    if fit.elo is not None:
        return fit.elo
    return float(max(o for o, *_ in levels) if fit.above_ceiling else min(o for o, *_ in levels))


def _resample(levels, rng):
    out = []
    for o, w, d, l in levels:
        n = w + d + l
        draws = rng.choices(("w", "d", "l"), weights=(w, d, l), k=n)
        out.append((o, draws.count("w"), draws.count("d"), draws.count("l")))
    return out


def gain(candidate: dict, incumbent: dict, draws: int = DRAWS, seed: int = SEED) -> dict:
    c, i = _levels(candidate), _levels(incumbent)
    rng = random.Random(seed)
    diffs = sorted(_point(_resample(c, rng)) - _point(_resample(i, rng)) for _ in range(draws))
    lo, hi = diffs[int(0.025 * draws)], diffs[int(0.975 * draws) - 1]
    g = _point(c) - _point(i)
    top = max(o for o, *_ in c)
    top_score = next((w + 0.5 * d) / (w + d + l) for o, w, d, l in c if o == top)
    return {
        "candidate_elo": _point(c), "incumbent_elo": _point(i), "gain": g,
        "gain_ci95": [lo, hi], "draws": draws, "seed": seed,
        "candidate_saturates_top_rung": top_score >= 0.95,
        "meets_plus_200": g >= 200 and lo > 0,
    }


if __name__ == "__main__":
    cand, inc = (json.load(open(p)) for p in sys.argv[1:3])
    print(json.dumps(gain(cand, inc), indent=2))
