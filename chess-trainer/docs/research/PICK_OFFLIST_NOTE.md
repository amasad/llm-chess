# Why the pick engine ever ignores the list it was handed

**Lane:** `pick_` (harness-enumerated moves; see `PICK_RL_RESULT.md`).
**Date:** 2026-07-21. **Question:** the prompt prints every legal move, yet the
post-RL pick checkpoint still emits an off-list UCI ~2-3% of the time. Corpus
coverage, or decoding?

## Method

`pick_offlist_probe` plays standard pick-benchmark games (40 games, seed 0,
vs Stockfish skill 0) and records, for every off-list pick, the full evidence:
FEN, ply, legal-list size, the raw completion with its token logprobs, and a
classification of how the off-list UCI relates to the real position. Events:
`artifacts/pick_offlist_events.jsonl`.

## Measured off-list rate (before)

**1.99%** — 37 off-list picks / 1,858 model moves (40 games). Consistent with
the 2.9% / 2.1-2.7% seen across the pick campaign's benches.

## Findings: it is a board-understanding failure at decode time, not a format or corpus-coverage gap

1. **Format is never the problem.** All 37 events are well-formed
   `<move>uci</move>` completions (`format_ok` 100%). The 40k-row warm-up SFT
   fully taught the output format.

2. **32/37 (86%) off-list picks are *pseudo-legal* moves that leave the king
   in check** — a real piece of the side to move, a geometrically valid
   motion, illegal only because of a pin or an unanswered check. 16/37
   positions were literally in check; 23/37 had ≤5 legal moves; **9/37 had
   exactly ONE legal move printed — and the model still picked something
   else.** The remainder: 4 own-piece-bad-motion, 1 empty-from-square.

3. **The model is confident, not confused.** Median completion probability of
   the off-list pick is 0.43 (max 0.97). It is not dithering over the list; it
   computes "its" move from the FEN as if unconstrained and emits it.

4. **Corpus coverage does not explain it.** The training corpus (Lichess-eval
   re-renders) is broad: 11.6% of rows have ≤5 legal moves, 18.9% have ≤8
   pieces. Constrained positions are represented; the model just never learned
   *list membership* as an operation. (One true distribution gap exists — the
   corpus FENs all carry a normalized `fullmove=1` counter while play-time
   FENs count up to 90+ — but events span ply 9 to 190, so it is not the
   driver.)

**Conclusion:** the model does not *consult* the list at all; the list merely
biases it. When the position pins/checks its preferred move away, the free
decoder confidently emits the pseudo-legal preference. More SFT rows of the
same shape are unlikely to fix a sub-skill (membership testing) the format
never forces the model to exercise. The right fix is constrained decoding.

## The fix: constrained rescue (guaranteed 0% off-list played)

`pick_benchmark.constrained_pick` scores every legal move's exact SFT-format
completion (`  <move>{uci}</move>`) with `compute_logprobs` (teacher forcing)
and plays the model's argmax **legal** pick. Wired as a *rescue*: the free
greedy pick is used when on-list (~98% of plies); only an off-list pick pays
the per-candidate scoring cost. Opt-in via `PICK_CONSTRAINED=1`; the off-list
tally still counts the raw miss (`rescued` in the report), but the played move
is the model's own ranked choice, so no off-list move is ever played and no
random substitution pollutes the game.

## Benchmark (after, 40 games, PICK_CONSTRAINED=1, vs skill 0)

| policy | games | match score | avg cp-loss | median cp-loss | raw off-list | off-list played |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| pick post-RL (free, wide bench) | 40 | 0.21 | 210.3 | 41.0 | 2.9% (random sub) | 2.9% |
| pick post-RL + constrained rescue | 40 | 0.11 | 278.2 | 44.0 | 2.75% (53/1929, rescued) | **0%** |

Same harness-assisted policy class — never merge with raw-legality benches.
Two caveats on comparing the rows: (a) 40-game match scores swing ±0.1 (the
campaign's own 20-game probes ranged 0.15-0.21 on identical weights), and (b)
the cp-loss columns are not like-for-like — the free bench *excludes* off-list
plies from grading, while the rescue bench grades the rescued picks too, and
rescues by construction happen in the worst (pinned/checked, often already
lost) positions, dragging the average up. Median cp-loss (41 vs 44) tells the
honest story: move quality is unchanged. The value of the rescue is the
**guarantee**: the harness-assisted engine never plays a move the model didn't
choose, and never plays off-list.
