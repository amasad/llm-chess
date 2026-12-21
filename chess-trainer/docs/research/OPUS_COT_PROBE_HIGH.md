# Stage 0 probe -- Claude Opus 5 vs human commentary as the CoT slice

*Task #427. Generated 2026-08-03T19:59:14Z.*

**Decision: KILL** -- no affordable stage-1 scale.

## What was compared

30 positions sampled (seed 427) from `commentary_cot_cp15_v5`, the reigning CoT source. Opus wrote a trace for each through the unchanged frontier pipeline -- same grounded prompt (FEN, ASCII board, history, full legal-move list; no engine answer revealed), same rejection gate (legal and cp<=15 at depth 12), same acceptance code. Because both sources are graded on the *same boards* by the same search, the comparison is paired: no position-difficulty or sampling confound.

## Move quality (ungated -- what acceptance filtering hides)

| Metric | Opus 5 | Commentary v5 |
|---|---|---|
| First-attempt legal rate | 70.0% | 100% (annotated) |
| ... of replies that answered at all | 100.0% | -- |
| Empty replies (budget spent on hidden reasoning) | 30.0% | -- |
| Mean cp loss (capped at 300) | 67.3 | 2.8 |
| Mean cp loss (raw, mate scores included) | 80.7 | 2.8 |
| Median cp loss | 18.0 | 0.0 |
| Share within the cp<=15 gate | 33.3% | 100% (gate) |

Paired difference on the 21 positions where Opus produced a legal first move: **65.1cp** capped at 300cp, 78.5cp raw (Opus minus human; negative = Opus picked stronger moves). The gate reads the capped figure -- the reading most favourable to Opus -- because a few missed forced mates otherwise decide it by themselves.

Keep rate: **33.3%** overall (33.3% on the first attempt).

## Trace quality (same scorer, same positions)

| Metric | Opus 5 (kept) | Commentary v5 (same positions) | Commentary v5 (all probed) |
|---|---|---|---|
| Grounded-claim rate | 100.0% | n/a | 80.0% |
| Grounded claims counted | 17 | 0 | 5 |
| Avg reasoning chars | 944 | 121 | 151 |
| Hedging rate | 0.0% | 0.0% | 0.0% |
| Traces scored | 10 | 10 | 30 |

## Economics

- Model `anthropic/claude-opus-5` at reasoning effort `high`
- 30 calls, 18,898 in / 105,921 out tokens (21,661 of them hidden reasoning)
- **$2.74 total, $0.2742 per kept trace**
- Projected slice cost: 32,000 rows $8,776, 12,273 rows $3,366, 3,200 rows $878

## Pre-registered gates

| Gate | Result | Detail |
|---|---|---|
| legality | FAIL | first-attempt legal rate 70.0% (floor 90%) |
| paired move quality | FAIL | Opus - human mean cp loss = +65.1cp capped at 300cp (+78.5cp raw) on 21 paired positions (tolerance +25cp) |
| grounded-claim rate | FAIL | not measurable |
| stage-1 affordability | FAIL | $0.2742/kept trace -> 32,000 rows $8,776, 12,273 rows $3,366, 3,200 rows $878 (cap $250) |

Tolerances are `cot_guard`'s own noise bands (grounded-claim rate 10pp, regret 25cp), so "matches commentary" means the same thing here as it does when a CoT continuation is gated against its parent.

## What this can and cannot settle

It settles whether Opus can *produce* the slice: legal picks from the supplied move list, move strength at least as good as a human annotator's on the same board, prose at least as grounded, at a price that buys a slice. It cannot settle whether the slice *trains* better -- the three failed gpt arms all looked reasonable offline too, which is why the training A/B (stage 2) remains the real gate.
