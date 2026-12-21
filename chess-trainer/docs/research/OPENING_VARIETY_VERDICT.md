# Opening variety — serving knob + data slice verdict (task #326)

**Date:** 2026-07-31 · **Default checkpoint:** `commscale_sft-bf6c5d9c`

## Question

The shipped always-score policy is fully deterministic, so engine-vs-engine
arena games replay themselves. Two levers were tested: (1) a serving-side
opening-variance knob, (2) an openings training-data slice.

## Verdict

**Ship the serving knob; skip the data slice.** The knob adds real
game-to-game variety at zero measured strength cost. The data slice is
strength-safe but adds **no** opening diversity beyond what the model's
sampled distribution already has — the serving knob alone covers the goal.

## 1. Serving-side opening variance (SHIPPED, default ON)

For the first `ENGINE_OPENING_PLIES` (12) plies the always-score path
softmax-samples among legal moves scored within `ENGINE_OPENING_MARGIN`
(1.0 nats) of the best; afterwards it is exact argmax. `ENGINE_OPENING_VARIANCE`
defaults ON for play/arena, OFF in every bench/evaluate path (bench
comparability preserved; deterministic mode is byte-identical to the
pre-change policy).

- **Divergence:** two self-play games diverged at ply 0 (d4-London vs Open
  Sicilian); 8 arena-policy games → 7 distinct lines, 5 distinct ECO codes
  (deterministic: always 1).
- **No strength cost** — 30-game wide bench with knob ON vs 50-game
  deterministic baseline, same checkpoint (`widebench_argmax_ovar_…` run doc):

  | metric | ovar ON (30g) | deterministic (50g) | noise (2σ ≈ 0.18) |
  |---|---|---|---|
  | completion | **1.00** | 1.00 | — |
  | match score | 0.55 | 0.64 | Δ0.09 < ±0.14 convention |
  | blunder / severe | 17.8% / 5.8% | 17.3% / 5.9% | within noise |
  | fallback rate | 1.4% | 1.4% | — |

## 2. Openings data slice (`openings_elite_cp15_p16_s12273`)

Registry slice: 12,273 opening-phase rows (plies 2–16) from Lichess Elite
2025-01 (2500+ vs 2300+), 401 ECO codes (round-robin trimmed), Stockfish
cp≤15 depth-12 gated (17,070/24,550 kept), FEN-board-deduped in-slice and
against the A/B terse window.

Fixed-budget A/B (cot_ab extra arm `abo_`, 147,727 terse + 12,273 slice,
parent scale30m_sft, 50+50 wide bench) → checkpoint `abo_sft-391afed1`:

- **Strength:** fine — sampled match +0.06 vs terse (noise ±0.14), sampled
  completion +20pp; does not replicate the CoT-blend lift (−0.15 vs gpt mix
  arm). Full table in `COT_AB_VERDICT.md`.
- **Diversity (the point of the lever):** 30 sampled self-play openings each —
  terse control `abt_sft-e7053704`: 17 ECO / 24 named / 30 distinct lines;
  openings arm `abo_sft-391afed1`: 12 ECO / 18 named / 30 distinct lines.
  **No gain** — the sampled distribution is already maximally line-diverse,
  and the slice did not broaden ECO coverage (if anything, slightly narrower,
  within single-seed noise).

Data: `chess-trainer/artifacts/runs/opening_diversity.json`.

## Conclusion

Opening variety is a *decoding* problem, not a *data* problem: the model
already knows many openings (30/30 distinct sampled lines pre-slice); the
deterministic argmax was simply always picking the same one. The serving
knob fixes exactly that, confined to the opening. Do not fold the openings
slice into production corpora for diversity reasons; it remains in the
registry as safe filler if ever needed.
