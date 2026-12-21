# Opus 5 CoT-slice verdict (task #427: frontier traces vs human commentary)

- Question: can Claude Opus 5 -- the one frontier model that actually *plays* chess well
  (arena work, task #383) -- write CoT traces that match or beat `commentary_cot_cp15_v5`
  as the ~8% grounded blend?
- Design: staged, with a pre-registered kill gate after the cheap offline stage, because
  the three earlier frontier arms (rich / strict / condensed, all `gpt-5.6-sol`) each
  looked plausible until the offline grade, and each failed there at 81-146cp paired
  regret vs commentary's 46.
- Stage 0 ran on **174 positions sampled from commentary v5 itself** (seed 427), so both
  sources are graded by the same depth-12 search on the same boards -- paired, no
  position-difficulty confound. Generation went through the unchanged
  `cot_frontier_pipeline` prompt and the unchanged rejection gate (legal + cp<=15).
- Two generator settings were measured, because reasoning effort is Opus's known
  strength lever: `effort=low` (174 positions, <=2 attempts) and `effort=high`
  (30 positions, 1 attempt, 6000-token output budget).
- Total stage-0 spend: **$15.7** (low arm $7.48, high arm $2.74, $5.53 on a starved
  high-effort arm that had to be re-run -- see "A harness trap" below).

## Verdict: **LOSE -- the frontier lane stays closed.** Commentary remains the CoT source; Opus is not a usable overflow supply at the cp<=15 gate.

Stages 1 (slice generation) and 2 (training A/B) were **not run**. That is the design
working: the gate exists so the ~$1.3k of generation and ~$50 of training that a
12,273-row arm would have cost are never spent on a slice that already fails offline.

| Pre-registered outcome | Fired? |
|---|---|
| BEAT commentary beyond noise -> Opus becomes the corpus-build default | no |
| MATCH within noise -> Opus becomes the overflow source for supply-bound builds | no |
| **LOSE -> frontier lane reaffirmed closed; commentary + OCR supply stay the only CoT sources** | **yes** |

## What actually failed -- and what did not

| | Opus 5 (effort low) | Opus 5 (effort high) | Commentary v5 |
|---|---:|---:|---:|
| Positions | 174 | 30 | same boards |
| First-attempt legal rate (of replies that answered) | 100.0% | 100.0% | 100% (annotated) |
| Median cp loss | 84 | 18 | **0** |
| Mean cp loss (capped at 300cp) | 133 | 67 | **4** |
| Paired regret vs the human move (capped) | **+128.5cp** | **+65.1cp** | -- |
| Share inside the cp<=15 gate | 31.6% | 33.3% | 100% (by construction) |
| Grounded-claim rate (kept traces) | **96.8%** | n/a (too few) | 100% / 85% all-probed |
| Avg reasoning chars | **771** | -- | 154 |
| Hedging rate | **0.0%** | -- | 1.4% |
| $ per kept trace | $0.1084 | $0.2742 | ~$0 (public data + CPU) |

Tolerance on paired regret is `cot_guard`'s own 25cp band; on grounded-claim rate, its
10pp band. Opus misses the regret band by **5.1x** at low effort and **2.6x** at high
effort. It *passes* the prose gate comfortably at low effort.

**The prose was never the problem.** Opus's traces are the best-looking CoT this project
has generated -- causal, specific, and five times longer than a human annotator's aside:

> The position is not quiet: my bishop on d3 is attacked by Rd1 and undefended, while my
> b4-bishop pins nothing but attacks the loose knight on c3, which is only guarded by the
> e2-knight. So I must resolve the threat to d3 with tempo rather than retreat. Bxe2
> removes the sole defender of Nc3 [...] A quiet retreat like Bg6 or Bc4 loses the
> initiative and lets White consolidate with Nd4/Nc1. `<move>d3e2</move>`

The human annotator on that same board played `Ba6` with one line of prose. Stockfish
prefers the human. That is the whole result in one position: **the generator reasons
beautifully toward a move the gate then throws away**, and every thrown-away trace is
paid for. Two of every three calls are waste, which is exactly why $/kept trace is 4-10x
what a cheap generator would cost -- the price is set by the keep rate, not the token bill.

This is *not* a claim that Opus plays badly. It is strong for an LLM (that is the arena
result, and it stands). But every row of commentary v5 is a move a human annotator chose
to write about that then survived a cp<=15 filter; matching that per-move is a much
higher bar than beating other language models.

### The effort axis, tested rather than assumed

`effort=high` genuinely improves move quality -- median cp loss 84 -> 18, capped mean
133 -> 67 -- so the strength lever is real here too. It still does not reach the band,
and it makes the economics strictly worse: $0.0914/call vs $0.0251, and $0.2742 per kept
trace vs $0.1084, because the keep rate barely moves (33% vs 32%). There is no effort
setting that is both good enough and affordable: quality would need ~2.6x more headroom
while cost per kept trace is already 2.5x higher.

### A harness trap worth remembering

The first high-effort arm read as *26.7% legal* -- catastrophic, and wrong. 42 of 60
replies came back **completely empty**: at `effort=high` the model spent the entire
2000-token output budget on hidden reasoning and never emitted a visible trace. Raising
the budget to 6000 fixed it (30% still starve, so high-effort serving would need more
headroom still, or a retry-on-empty). The probe now reports `starved_rate` and
`legal_rate_of_answered` separately so a token-budget failure can never again be read as
the model playing illegal moves.

Since then the offline sampler closes the trap at the source:
`make_openrouter_sampler` detects a starved reply (empty content with output
tokens billed) and retries once with a doubled `max_tokens` -- the same policy
the arena's serving harness applies -- so a starved call no longer burns a
rejection-sampling attempt at full price. The retry stays visible in the
sampler's usage accounting (`starved_retries`).

## Economics

| Slice | Rows | Opus low | Opus high | Commentary |
|---|---:|---:|---:|---:|
| 8% of a 400k continuation | 32,000 | $3,468 | $8,776 | $0 |
| cot_ab proving scale | 12,273 | $1,330 | $3,366 | $0 |
| Minimum useful probe slice | 3,200 | $347 | $878 | $0 |

Budget cap for stage 1 was $250; the cheapest scale is 1.4x over it at the *low* setting,
and every scale that matters is 5-35x over. Commentary's marginal cost is CPU time for
Stockfish grading -- the sources (annotated PGN, Lichess studies, public-domain books via
OCR) are free and already paid for.

**The supply argument that motivated this experiment does not bind yet.** Commentary v5
holds 162,687 unique rows (v7: 162,883). At an 8% blend that covers a **2.0M-row** terse
corpus with no repeat-fill at all, and 8.1M rows at the <=4x repeat cap. Current
continuations are 160k-400k rows, needing 12.8k-32k CoT rows -- 8-20% of supply. Paying
$3.5k to lift a ceiling nothing is currently pressing against would be poor value even if
the slice had graded as an equal.

## Interaction notes

- **Regularizer-ceiling campaign** (does more than 8% help?): unaffected. It compares
  fractions of the *same* source; this task compared sources at a fixed fraction. Its 8%
  control arm remains the reference control -- nothing here changes what it should be
  blended from.
- **Capacity-pilot corpora**: keep building the CoT slice from commentary. No corpus
  build should wait on an Opus slice.
- **OCR supply unlock** (Tarrasch/Alekhine et al.): still the right way to grow CoT
  supply, and now clearly the *only* cost-effective one. It is also the lever that keeps
  the supply ceiling non-binding as corpora grow.
- **`DEFAULT_COT_KEY`**: unchanged. This task moves no defaults.

## What would reopen this

Falsifiable, in rough order of cheapness:

1. **A generator that clears cp<=15 at >=70% first-attempt.** Keep rate is the whole
   economics; nothing else needs to change. Re-run `opus_cot_probe` against it -- the
   harness is model-agnostic (any OpenRouter or OpenAI id).
2. **A binding supply ceiling.** If a corpus ever needs >163k CoT rows *and* OCR cannot
   supply them, the MATCH-tier fallback (paid overflow) becomes worth re-pricing -- but
   at these numbers repeat-fill is still cheaper.
3. **Not** relaxing the gate to cp<=40 to buy keep rate: that recipe is
   `mixfrontier_cot_gpt-5.6-luna_cp40_mp40_s9000`, and it already failed its training
   gate at 101cp.
4. **Not** revealing the engine's answer and asking Opus to explain it: keep rate would
   go to ~100% at ~$0.025/row, but that is precisely the condensed-arm recipe (146cp)
   and the lane's standing lesson -- prose must *derive* the move, not describe it.

## Machinery left behind (reusable, no dead code)

- `openrouter_io.py` -- one seam for the Replit AI-gateway OpenRouter route, now shared by
  the arena and the trace generator (base URL + `/chat/completions`, unified `reasoning`
  effort, `usage.include` for real per-call cost).
- `cot_frontier_pipeline.make_frontier_sampler()` -- provider-qualified model ids
  (`anthropic/claude-opus-5`) route to OpenRouter, bare ids stay on OpenAI, with cost
  accounting and permanent-error abort. Any future generator arm is a model-id change.
- `generate_frontier_examples(positions=..., records=...)` -- caller-supplied boards and
  a per-attempt record sink (legality, cp loss, accepted, raw text). This is what makes an
  *ungated* read of a generator possible; acceptance filtering otherwise hides exactly the
  number that decides the lane.
- `opus_cot_probe.py` -- the paired probe itself: phase-cached, resumable, arm-suffixed
  (`OPUS_PROBE_ARM`) so generator settings share the analysed positions but never share
  output files. ~$8 and one afternoon to price any future candidate generator.
