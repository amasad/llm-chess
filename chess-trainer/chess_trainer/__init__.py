"""
chess_trainer
=============

An educational, literate-programming project that fine-tunes an open-weight
language model with the Tinker training API so that it learns to play chess.

The package is deliberately split into small, single-purpose modules. Each one is
written to be *read*, not just executed -- the module docstrings and inline
comments together form a narrative you can follow from top to bottom. The
companion chapters in ``chess-trainer/docs/`` tie the modules into a single
learning journey and are the source we will later render into an annotated-code
website (Docco/Pycco style, the practical descendant of Knuth's literate
programming).

Reading order
-------------
1. ``config``           -- one place for every tunable knob.
2. ``chess_core``       -- how we turn a chess position into text the model reads,
                           and how we turn the model's text back into a move.
3. ``stockfish_engine`` -- our "teacher" and "referee": Stockfish, used both to
                           label training data and to score/評 the model.
4. ``data_pipeline``    -- builds a supervised dataset by distilling Stockfish's
                           move choices into (position -> best move) examples.
5. ``tinker_io``        -- the bridge to Tinker: tokenization, loss masking, and
                           the handful of client calls the whole project needs.
6. ``sft_train``        -- stage 1 training: supervised fine-tuning (imitation).
7. ``rl_env``           -- the chess reinforcement-learning environment + rewards.
8. ``rl_train``         -- stage 2 training: a GRPO-style RL loop on top of SFT.
9. ``evaluate``         -- measures strength: legality, vs a Stockfish ladder,
                           and vs a general chat LLM.
10. ``play``            -- play a full game against your trained model.

The chain-of-thought experiment (Chapter 9) adds four more, read after the core
ten:

11. ``cot_data_pipeline``     -- builds grounded reason-then-move traces by
                                 templating a Stockfish MultiPV search into prose.
12. ``cot_frontier_pipeline`` -- builds *causal* traces instead: a frontier chat
                                 model reasons over the true board, kept only when
                                 rejection-sampling says the move is good.
13. ``cot_eval``              -- side-by-side comparison of a reasoning checkpoint
                                 against the terse baseline (the honest scoreboard).
14. ``native_eval``          -- head-to-head of the model's *native* thinking mode
                                 against the terse and custom-reasoning checkpoints
                                 on one shared set of positions.

The vote-preserving RL campaign (Chapter 14) adds one more:

15. ``vote_campaign``        -- RL from the strongest SFT base in gated chunks: a
                                 both-policies benchmark after every chunk stops
                                 the run the moment the shipped sampled vote
                                 regresses.

The paper-comparable scoreboard (Chapter 5's Elo section) adds one more:

16. ``elo_ladder``           -- plays the *shipped* policy (vote + fallback)
                                 against calibrated Stockfish strengths
                                 (``UCI_Elo``) and fits one logistic Elo rating,
                                 with fallback fires counted so the harness
                                 never hides model regressions.

The action-value distillation lane (Chapter 15) adds three more -- a separate,
harness-assisted policy class whose numbers are never merged with raw legality:

17. ``value_data_pipeline``  -- streams DeepMind's ChessBench (FEN, move, win%)
                                 records and discretizes them into single-letter
                                 win-probability buckets.
18. ``fireworks_value_sft``  -- arm-file-guarded Fireworks SFT launcher for the
                                 value lane, isolated under the value_ prefix.
19. ``value_benchmark``      -- the lane's separate scoreboard: value-argmax full
                                 games, a Stockfish ladder, and argmax cp-loss,
                                 every row tagged with its policy class.
"""

__all__ = [
    "config",
    "chess_core",
    "stockfish_engine",
    "data_pipeline",
    "tinker_io",
]
