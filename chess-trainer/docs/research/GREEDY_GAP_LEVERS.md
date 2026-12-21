# Closing the greedy-vs-voted completion gap: the levers

The shipped default (`rl-03569907`, Fireworks merge of `vote11_rl-da33bc09`)
measures **greedy 48% / shipped-vote 78%** completion on the 50+50 wide bench.
The 30-point gap is pure legality: greedy forfeits the moment its single
temperature-0 sample is illegal, and the vote exists to paper over exactly
that. This doc ranks the candidate levers for closing the gap, each tied to
prior evidence, cheapest first.

## 1. Decoding: legality-constrained greedy rescue (chosen — cheapest)

When the greedy sample is illegal, teacher-force every legal move's trained
completion with `compute_logprobs` and play the argmax — the model's own
most-preferred *legal* move, fully deterministic, never random.

- **Prior evidence:** `docs/research/PICK_OFFLIST_NOTE.md` — the identical
  rescue (`pick_benchmark.constrained_pick`) took the pick lane's off-list
  rate to 0% played with move quality unchanged (median cp 41→44). The
  ChessLLM analysis (memory: chessllm-paper-sft-scale) already framed
  "inference-policy, not RL" as the cheapest completion lever.
- **Cost:** zero training. One 50-game bench; the scoring cost is paid only on
  the ~rescued plies (~30 `compute_logprobs` calls each).
- **Risk:** it changes the *policy*, not the model — rescued games could
  finish on weak moves. Honesty guards: rescued moves are counted through the
  standard fallback accounting (fire rate + worst-game share) and the bench
  reports match score + blunder rates so quality erosion is visible.
- **Sampled axis:** untouched by construction — the rescue only fires on the
  greedy single-sample path; the shipped vote policy's code path is unchanged.

Implementation: `evaluate.constrained_greedy_move` + `greedy_rescue_policy`;
benched via `WIDE_BENCH_RESCUE=1` (annotates `metrics.wide_bench_rescue`,
never clobbering the plain-greedy baseline). Tinker-only (Fireworks/River
clients expose no teacher-forced logprob scoring), so the bench runs against
`vote11_rl-da33bc09` — the exact weights the Fireworks default was merged
from.

## 2. Data scale + endgame composition: the 100M campaign (proven, ~10× cost)

`SCALE30M_VERDICT.md`: 10M→30M with a 21.5% cumulative endgame mix moved
greedy 30%→46% (+16, above the decelerating raw-scale trend), and the gate
already voted GO for a separately reviewed 100M campaign. This is the only
lever proven to move *model* greedy strength, but it costs ~50+ training
hours plus corpus generation, and the 30M run showed greedy and shipped-vote
peaks land at *different* checkpoints — the gap narrows but doesn't close.

## 3. More RL: closed

The outcome-reward finisher already paid out on these weights (+22/+22,
vote11) and every stacking test regressed greedy (vote9/10/12 — memory:
vote-preserving-rl). "One chunk, stop" is unconditional; there is no RL lever
left for the greedy axis. Not a candidate.

## Verdict gate

Run lever 1 at 50 greedy games vs Stockfish skill 0. Promote-worthy if
greedy-rescue completion ≥ 60% (vs 48% baseline) with match score and blunder
rates not materially worse than the plain-greedy baseline (0.11 score,
18.7%/5.9% blunders). Sampled non-regression holds by construction. Verdict
in `GREEDY_GAP_VERDICT.md`.
