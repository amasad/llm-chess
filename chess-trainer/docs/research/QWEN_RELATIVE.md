# Relative pawn coordinates — follow-up protocol

The absolute-square fit transferred poorly when entire files were withheld.
Hypothesis: coordinates relative to the blockade generalize better. This
is an exploratory follow-up, not the original primary endpoint. Compare
on 256 **additional** positions, b/g and d/e only, sampled without
replacement and excluding the earlier 256 symmetry classes. Same eligibility
and play rules as the first study. Fit no blockade on those files.

* Each king is represented by signed file and rank from the White pawn.
  Include White's pawn rank, not the file. This erases information:
  identical local geometry can play differently near a board edge. Report
  overlap under this encoding, not just distinct physical positions.
* Train only on c/f (no edge pawns) and also a/c/f/h. Mirror offsets
  left/right as data augmentation. Use unchanged regression, five-ply
  search, terminal rules, tie handling, promotion and queen play. Compare
  the chess-tuned and untouched Qwen3-8B hidden states, a permuted target,
  the original file-holdout edit, and geometry. Also fit a simple
  non-neural model to relative king locations and separations. Compare
  on all 256 starts, not just previously missed games. Count actual mates,
  alternative defense and the all-ties certificate separately.
* Primary follow-up comparison: chess-tuned c/f-only vs absolute holdout,
  geometry, base c/f-only, non-neural c/f-only, and shuffled c/f-only.
  Require +10pp and paired p < .01 against each to claim a Qwen-specific
  gain. Report the broader variant as exploratory regardless of outcome.
