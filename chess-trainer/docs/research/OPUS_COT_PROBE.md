# Stage 0 probe -- Claude Opus 5 vs human commentary as the CoT slice

*Task #427. Generated 2026-08-03T19:59:14Z.*

**Decision: KILL** -- no affordable stage-1 scale.

## What was compared

174 positions sampled (seed 427) from `commentary_cot_cp15_v5`, the reigning CoT source. Opus wrote a trace for each through the unchanged frontier pipeline -- same grounded prompt (FEN, ASCII board, history, full legal-move list; no engine answer revealed), same rejection gate (legal and cp<=15 at depth 12), same acceptance code. Because both sources are graded on the *same boards* by the same search, the comparison is paired: no position-difficulty or sampling confound.

## Move quality (ungated -- what acceptance filtering hides)

| Metric | Opus 5 | Commentary v5 |
|---|---|---|
| First-attempt legal rate | 98.9% | 100% (annotated) |
| ... of replies that answered at all | 100.0% | -- |
| Empty replies (budget spent on hidden reasoning) | 1.1% | -- |
| Mean cp loss (capped at 300) | 132.7 | 4.2 |
| Mean cp loss (raw, mate scores included) | 757.8 | 4.2 |
| Median cp loss | 84.0 | 0.0 |
| Share within the cp<=15 gate | 31.6% | 100% (gate) |

Paired difference on the 172 positions where Opus produced a legal first move: **128.5cp** capped at 300cp, 753.6cp raw (Opus minus human; negative = Opus picked stronger moves). The gate reads the capped figure -- the reading most favourable to Opus -- because a few missed forced mates otherwise decide it by themselves.

Keep rate: **39.7%** overall (31.6% on the first attempt).

## Trace quality (same scorer, same positions)

| Metric | Opus 5 (kept) | Commentary v5 (same positions) | Commentary v5 (all probed) |
|---|---|---|---|
| Grounded-claim rate | 96.8% | 100.0% | 85.0% |
| Grounded claims counted | 93 | 9 | 20 |
| Avg reasoning chars | 771 | 154 | 146 |
| Hedging rate | 0.0% | 1.4% | 1.1% |
| Traces scored | 69 | 69 | 174 |

## Economics

- Model `anthropic/claude-opus-5` at reasoning effort `low`
- 298 calls, 188,266 in / 261,488 out tokens (40,912 of them hidden reasoning)
- **$7.48 total, $0.1084 per kept trace**
- Projected slice cost: 32,000 rows $3,468, 12,273 rows $1,330, 3,200 rows $347

## Pre-registered gates

| Gate | Result | Detail |
|---|---|---|
| legality | PASS | first-attempt legal rate 98.9% (floor 90%) |
| paired move quality | FAIL | Opus - human mean cp loss = +128.5cp capped at 300cp (+753.6cp raw) on 172 paired positions (tolerance +25cp) |
| grounded-claim rate | PASS | Opus 96.8% vs commentary 100.0% on the same positions (tolerance -10%) |
| stage-1 affordability | FAIL | $0.1084/kept trace -> 32,000 rows $3,468, 12,273 rows $1,330, 3,200 rows $347 (cap $250) |

Tolerances are `cot_guard`'s own noise bands (grounded-claim rate 10pp, regret 25cp), so "matches commentary" means the same thing here as it does when a CoT continuation is gated against its parent.

## What this can and cannot settle

It settles whether Opus can *produce* the slice: legal picks from the supplied move list, move strength at least as good as a human annotator's on the same board, prose at least as grounded, at a price that buys a slice. It cannot settle whether the slice *trains* better -- the three failed gpt arms all looked reasonable offline too, which is why the training A/B (stage 2) remains the real gate.
