# Dense enumerate-and-score CoT — format spec

The phase-2 experiment: teach the 8B model a structured chain-of-thought that
**enumerates every legal move from the FEN, scores each with a coarse bucket,
and commits the argmax**. It merges the (closed, harness-assisted) value
lane's dense within-position ranking signal with the policy lane's honest
raw-text legality: the *model* writes the legal-move list, so legality remains
a learned skill and results are reported alongside greedy/sampled legality.

## Prompt

Rendered by `chess_core.render_dense_prompt(board)`:

```
{DENSE_INSTRUCTION}
Moves so far: e2e4 e7e5 (or "(none)")
FEN: <full FEN>
Side to move: white|black
Scored legal moves:
```

## Completion (the SFT target)

Rendered by `chess_core.render_dense_completion(scored)`:

```
\n
a2a3:M
a2a4:M
...one line per legal move...
g1f3:N
<move>g1f3</move>
```

Rules (all enforced by the strict parser + the corpus validator):

1. **Coverage** — exactly one line per legal move, no more, no fewer.
2. **Order** — ascending alphanumeric UCI (Python string sort). Deterministic;
   promotion suffixes (`q r b n`) participate in the sort.
3. **Line shape** — strictly `uci:LETTER` where LETTER ∈ A–Z, the 26
   single-token win-probability buckets shared with the value lane
   (`chess_core.VALUE_BUCKETS`): A = certain loss … Z = certain win for the
   side to move *after playing that move*.
4. **Commit rule** — the final line is `<move>uci</move>` where the move is
   `dense_argmax(trace)`: the highest bucket, ties broken by list order
   (alphabetically first). The committed move is therefore fully derivable
   from the trace itself.
5. **Stop** — generation stops at `</move>` (same stop as the custom-CoT
   path), so all existing `<move>`-tag parsers extract the final move
   unchanged.

## Labels

Positions stream from ChessBench action-value shards (existing bagz decoder).
**Both train and test shards are globally shuffled at the (position, move)
level**, so per-position all-move coverage is *not* recoverable from the
stream; every legal move is instead scored locally with one Stockfish multipv
search per position (`DENSE_LABEL_DEPTH`, default 8; cp → win% via the
standard logistic; mate scores pin to 0/1). Using one engine at one depth
keeps the within-position ranking internally consistent — the signal this
lane exists to teach. The shard's own (fen, move, win%) record is kept as a
per-row sanity anchor (mean bucket gap reported at build time, diagnostic
only).

## Validation (hard-fail)

`dense_data_pipeline.build_example` re-parses every rendered row with
`chess_core.parse_dense_trace` and **raises** (never skips) if the move set
disagrees with python-chess, any line is malformed, or the committed move is
not the trace's own argmax. A corpus slice that comes out mostly empty is
deleted and the build fails loudly.

## Eval axes

- **Enumeration accuracy** (`dense_eval`, NEW axis): per-position
  precision/recall of the generated move list on held-out positions (shard 1;
  training uses shard 0), plus exact-set rate, trace hygiene, and median
  completion tokens. Never merged into legality numbers.
- **Greedy/sampled legality + completion**: the standard
  `completion_benchmark` under `dense_cot=1` (+`rl_cot=1` for stop/budget).
- **Phase-2 gate** (`dense_benchmark.gate_verdict`): GO iff enumeration
  recall ≥ 0.25 AND greedy completion ≥ the terse 2M baseline (10%, 20 games,
  `scale2m_sft-addce69c`).

## Knobs

`DENSE_COT`, `DENSE_MAX_TOKENS` (768), `DENSE_LABEL_DEPTH` (8),
`DENSE_MAX_POSITIONS` (120000), `DENSE_ENUM_POSITIONS` (60); launcher:
`chess_trainer.dense_sft` behind `chess-trainer/artifacts/.arm-dense-sft`.
