# Perception verdict -- does showing the model the board make it stronger?

**Call: LOSE**

LOSE -- the block made the engine worse (match 0.66 vs 0.72, blunder 18.4% vs 16.7%). The representation claim in docs/01-representation.md is confirmed; the lane closes.

## What was tested

Every prompt this engine has ever seen carried the move history, the FEN and the side to move -- nothing else. `docs/01-representation.md` claimed the prompt format is not the strength lever; this is the first A/B of that claim. The treatment adds a deterministic, engine-free perception block (`chess_trainer/perception.py`, layout `v1`): board diagram, attack/defence counts, hanging pieces for both sides, mobility, check and pin flags -- all computable by python-chess from the position alone, so it can be built identically at serving time.

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`); both arms are continuations from the SAME state pointer, 100,000 rows each, 1 epoch, rank 128, batch 128.
- Corpus: general cache tail `[43,000,000, +100,000)` + 8,000 CoT rows (8.0% from `commentary_cot_cp15_v5`, the standard blend).
- The treatment corpus is a **row-by-row pure transform** of the control corpus: same positions, same order, same blend, plus the block. Rows are matched; tokens are not (see the cost table).
- Gate: 50+50-game wide bench under the **shipped policy** (always-score argmax + mate and draw guards).

## Strength (shipped policy)

| metric | parent | control | perception |
|---|---:|---:|---:|
| completion | 100% | 100% | 100% |
| match score | 0.75 | 0.72 | 0.66 |
| blunder rate | 15.8% | 16.7% | 18.4% |
| severe blunder rate | 4.9% | 5.4% | 6.2% |
| fallback move rate | 1.06% | 1.08% | 0.84% |

Noise bars: match +/-0.14 (2 SE over 50 games), blunder rate +/-1.5% (2 SE over the scored moves).

## What the block costs

| cost | control | perception |
|---|---:|---:|
| prompt tokens / row | 117.7 | 281.1 |
| tokens / row (prompt + completion) | 126.0 | 289.5 |
| corpus prompt tokens | 11,765,076 | 28,111,740 |
| prompt chars / row | 289.2 | 662.4 |
| tokens / served move (x29.2 legal moves, always-score) | 3,432 | 8,197 |

The treatment's prompts are ~2.4x the control's. Serving multiplies that by the legal-move count, because the shipped always-score policy sends one prompt per legal move on every ply.

## Serving parity

- 2,000 rows re-rendered through the serving path (`chess_core.render_prompt(board, perception=True)`, position only): 1,858 byte-identical prompts, 142 block-identical (rows replayed from a game legitimately differ in the move-history line), 0 mismatches.
- The engine picks the format per checkpoint from the registry (`checkpoints.is_perception`), so a perception checkpoint and a plain one can be served from the same process without a format mismatch.

## Pre-registered gate (written before either arm trained)

- **BEAT** -- match or blunder rate better beyond noise, confirmed on the ladder: the block becomes the default prompt for all future corpora and a from-scratch arm gets spec'd.
- **MATCH** -- the model ignores the channel at continuation scale; the escalation is ONE from-scratch arm at production size before any no-go (a continuation may be too short to learn a new input channel).
- **LOSE** -- the representation claim in the docs is confirmed and the lane closes.

- Control checkpoint: `percctl_sft-44090bdf`
- Perception checkpoint: `percprc_sft-3ab33cfe`

(Auto-generated at campaign completion.)
