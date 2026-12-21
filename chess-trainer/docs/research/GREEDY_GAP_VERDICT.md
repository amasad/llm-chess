# Greedy-vs-voted gap verdict: the gap is a decoding artifact, not a model wall

## Verdict

**The decoding lever wins — promote it.** Legality-constrained greedy rescue
(play greedy; if the single temperature-0 sample is illegal, teacher-force
every legal move's completion with `compute_logprobs` and play the argmax)
closes the entire 30-point greedy-vs-voted gap with zero training, and then
some:

| Policy (vote11 weights, 50 games vs SF skill 0) | Completion | Match score | Blunders / severe |
|---|---:|---:|---:|
| Greedy (baseline, 50+50 wide bench) | 48% | 0.11 | 18.7% / 5.9% |
| Shipped best-of-8 vote (baseline) | 78% | 0.11 | 21.9% / 7.2% |
| **Greedy + constrained rescue** | **100%** | **0.34** | **18.1% / 6.2%** |

- Gate was greedy ≥ 60%: reached **100%** (zero forfeits in 50 games).
- Quality did NOT erode: blunder rates are statistically identical to plain
  greedy, and match score *tripled* — the games greedy used to forfeit were
  being scored as instant losses; finishing them at unchanged per-move quality
  converts many into draws/wins.
- Rescue honesty: fire rate 14% of played moves (max single-game share 41%),
  reported through the standard fallback accounting. The rescued move is the
  model's own argmax-legal choice — deterministic, never random.
- Sampled axis: untouched by construction (the rescue lives only in the greedy
  single-sample path); the shipped vote's 78% stands.

Bench: `widebench_rescue_vote11_rl-da33bc09` (registry annotation
`metrics.wide_bench_rescue` on `vote11_rl-da33bc09`, the exact weights the
shipped Fireworks default `rl-03569907` was merged from). Reproduce with
`echo 'vote11_rl-da33bc09 rescue' > chess-trainer/artifacts/.arm-wide-bench`
and a Wide Bench workflow restart.

## Why this works (and what it means)

The pick lane's off-list probe already showed the failure mode: the model
computes a move from the FEN as if unconstrained and never validates it —
~86% of its illegal moves are *pseudo-legal moves that leave the king in
check* (PICK_OFFLIST_NOTE.md). Those near-miss moves sit one legality check
away from a good legal move the model itself prefers. Constrained scoring
recovers exactly that move; that is why quality holds where a random-legal
fallback would not.

So the 30-point "gap" was never a model-strength wall — it was a measurement
of one decoding policy against another. The model's legal-move knowledge was
already there; greedy single-sampling just refused to use it.

## Shortlist disposition (see GREEDY_GAP_LEVERS.md)

1. **Decoding rescue — WON.** Zero training cost, gap fully closed.
2. **100M scale + endgame mix** — still the only lever that moves *unassisted*
   greedy legality (30M's 48% stands); remains a separately gated campaign,
   no longer motivated by the gap alone.
3. **More RL** — closed (one-chunk rule is unconditional).

## Shipped (task 246): Fireworks rescue + head-to-head retired voting

The Tinker-only limit below is resolved: `fireworks_io.score_completions`
does teacher-forced scoring via the completions API (`echo=true,
max_tokens=0, logprobs=1`; completion span = tokens with
`text_offset >= len(prompt)`), and `evaluate.constrained_terse_argmax`
dispatches per provider. The webapp `_engine_move` fallback and the Elo
ladder fallback now play the rescue instead of a random legal move (fires
still counted: webapp `fallback_moves`/`rescued_moves`, ladder
`fallback_fires`).

**Head-to-head on the served merge (rl-03569907, Fireworks, 50+50 games vs
Stockfish skill 0, `wide_bench_h2h`):**

| policy | completion | match score | blunders ≥100cp | severe ≥300cp | rescue fire rate | samples/move |
|---|---|---|---|---|---|---|
| greedy + rescue | 100% | **0.31** | **21.0%** | **7.0%** | 14.8% | 1, deterministic |
| vote-of-8 + rescue fallback | 100% | 0.26 | 21.4% | 7.2% | 3.0% | 8, stochastic |

Voting does not beat greedy+rescue on any axis, so per the pre-registered
rule **voting is retired**: the webapp default is now greedy + rescue
(1 sample @ T=0; `ENGINE_SAMPLES=1`, `ENGINE_TEMPERATURE=0`), CoT engines
keep the small vote (rescue is terse-format only), and the Elo ladder rates
the same shipped policy (stored rungs rated under the old vote policy are
discarded, not merged — the policies aren't exchangeable).

## Limits / follow-through

- ~~`compute_logprobs` is Tinker-only.~~ Resolved above; River remains
  unsupported (its callers degrade to random-legal, honestly counted).
  Historical context: before task 246 the app played best-of-8 vote +
  random-legal fallback, and this result was a bench-policy promotion:
  **greedy+rescue replaces plain greedy as the honest deterministic strength
  measure**, with plain greedy still reported for lineage comparability
  (`WIDE_BENCH_RESCUE=1` writes to a separate `wide_bench_rescue` key,
  never clobbering baselines).
- The rescue is NOT the eval random-fallback the honesty rule bans: it is
  deterministic, model-derived, and its fire rate is reported. Forfeit-free
  completion plus fire rate must always be read together.
