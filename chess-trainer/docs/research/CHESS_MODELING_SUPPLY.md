# The ChessGPT chess-modeling subset — supply, provenance, and inventory (task #492)

Upstream: `Waterhorse/chess_data` on Hugging Face, path
`chessgpt_data/chess_modeling/` — 8 JSONL shards (~940 MB), the *chess
modeling dataset* of the ChessGPT paper (arXiv:2306.09200, §3.1): synthetic
samples generated with python-chess from a Lichess month **disjoint from the
paper's main dump** (and from nothing we train on — our terse corpora come
from other Lichess months; position overlap is possible but the tasks are
different). `rawtext_pipeline.py` deliberately skipped this subset as
non-prose; this is its first use.

## Measured task mix (all 1,901,546 rows — the paper's "etc." made this worth measuring)

| task | rows | share |
|---|---:|---:|
| Generate FEN given PGN | 293,146 | 15.4% |
| Generate FEN given UCI-format move list | 286,832 | 15.1% |
| Legal moves in UCI, given PGN | 148,308 | 7.8% |
| Legal moves in SAN, given PGN | 148,301 | 7.8% |
| UCI→SAN conversion (FEN + move) | 147,654 | 7.8% |
| SAN→UCI conversion (FEN + move) | 147,649 | 7.8% |
| Next FEN after SAN move | 147,629 | 7.8% |
| Next FEN after UCI move | 147,589 | 7.8% |
| Draw board (ASCII) given FEN | 146,980 | 7.7% |
| Legal moves in SAN, given FEN | 143,764 | 7.6% |
| Legal moves in UCI, given FEN | 143,694 | 7.6% |

So: 11 task types, not the paper's three. ~30% whole-game state tracking
(PGN/UCI-list → FEN), ~31% legal-move prediction, ~16% single-move state
update, ~16% format conversion, ~8% board rendering.

## Why rows are regenerated, not sliced verbatim

The corpus wraps each sample in one of many paraphrased templates, and some
templates mislabel their own fields ("a move in SAN format g3c7" — that is
UCI). `chess_modeling_pipeline.py` therefore extracts the structured fields
(FEN / moves / PGN), **recomputes every answer with python-chess, and verifies
the stated answer in the row's text agrees** — mismatches are counted and
dropped, never guessed at. Two upstream quirks the verification caught:

- python-chess `parse_san` accepts UCI strings, so a naive PGN replay
  consumes the *answer* move list of legal-from-PGN rows; replay must anchor
  on move numbers.
- The legal-from-PGN answers correspond to the position **one ply before**
  the end of the question's movetext (their generator appends one extra
  move). The builder accepts whichever of {final, final−1 ply} matches the
  stated set and truncates the prompt PGN accordingly.

Keep rates ~90–94% per type; the parse/verify funnel is in
`artifacts/chess_modeling/inventory.json`.

## Registry slices

- `chess_modeling_v1` — 120,010 training rows, corpus-proportional mix,
  canonical terse prompts, completion-only loss. NOT a serving interface
  (must never widen `SFT_MODES`).
- `chess_modeling_holdout_v1` — 1,291 diagnostic rows, FEN-disjoint from the
  training slice (disjoint `pipeline_key` hash ranges + explicit final-FEN
  dedup).

Supply is deep: the campaign's 10%-of-tokens dose used ~27.5k rows, the built
slice holds 120k, and the raw corpus 1.9M — a dose sweep would not exhaust it.

## Shipped-default diagnostic baseline (2026-08-08)

`chess_modeling_eval` on the holdout, shipped default (`commscale5_sft`
lineage), temperature 0: **state-tracking exact 0.000 on every task**
(PGN→FEN, UCI-list→FEN, next-FEN, board drawing), **legal-move set F1 0.005**,
conversion exact 0.076 (SAN→UCI 0.15, UCI→SAN 0.00). The weakness the paper
attributes to baseline LLMs (<10% board state tracking) is fully present in
our engine — recorded before the A/B ran. Verdict and decision rule:
`CHESSMODELING_VERDICT.md` / `chessmodeling_results.json`.
