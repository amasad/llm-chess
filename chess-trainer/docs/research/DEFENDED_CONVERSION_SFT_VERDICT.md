# Defended conversion SFT verdict

**Verdict: CLOSE**

The defended-continuation treatment did not separate from the token-matched control on the frozen conversion gate. Do not scale and do not spend a wide bench or Elo ladder.

This was a supervised continuation experiment, not RL and not runtime search. The serving default was never changed.

## Preregistered treatment

- Rows per arm: 12800
- Defended rows: 256 (2.0%)
- Token gap: 5107 (0.319%)
- Slice supply seeds / supervised positions: 102 / 782
- Actual-dose seeds / distinct positions: 96 / 256
- Actual-dose phases: {"endgame": 28, "middlegame": 204, "opening": 24}
- Opponent clusters: individual handles and counts withheld.
- Advantage buckets: {"100-299": 78, "300-599": 135, "600-900": 43}
- Branches: {"defence-1": 66, "defence-2": 62, "defence-3": 49, "defence-4": 41, "root": 38}

## Ordered gates

1. Frozen conversion gate: FAIL
2. Shipped-policy wide bench: SKIPPED by conversion gate
3. Elo ladder: SKIPPED by earlier gates
- Conversion deltas (treatment minus control): {"advantage_held_rate": 0.020408, "mean_advantage_retention": 0.079511, "severe_blunder_avoidance_rate": 0.040816, "stockfish_best_top1_rate": 0.010204}
- Axes clearing their bar: ["mean_advantage_retention"]
- Regressing axes: []

A better static conversion score was used only to authorize the next gate. It was never reported as an Elo gain.

Serving default unchanged: **True**.
