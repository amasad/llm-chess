#!/usr/bin/env bash
# run.sh — one-stop script for the chess-trainer pipeline.
#
# Run from the *workspace root* (the parent of chess-trainer/).
# All commands use PYTHONPATH so Python can find the chess_trainer package.
#
# Usage:
#   bash chess-trainer/run.sh smoke       # quick smoke run (cheap, ~5 games)
#   bash chess-trainer/run.sh full        # full training run
#   bash chess-trainer/run.sh evaluate    # evaluate the trained model
#   bash chess-trainer/run.sh play        # play against the model (interactive)

set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:chess-trainer"

MODE="${1:-smoke}"

case "$MODE" in
  smoke)
    echo "=== SMOKE RUN (fast, cheap) ==="
    echo "--- Step 1: Build dataset (5 games, 12 plies) ---"
    NUM_GAMES=5 MAX_PLIES=12 python -m chess_trainer.data_pipeline

    echo "--- Step 2: SFT (1 epoch, small batch) ---"
    SFT_BATCH_SIZE=8 SFT_EPOCHS=1 python -m chess_trainer.sft_train

    echo "--- Step 3: RL (3 steps) ---"
    RL_STEPS=3 RL_GROUP_SIZE=4 RL_BATCH_SIZE=4 python -m chess_trainer.rl_train

    echo "=== Smoke run complete. Run 'bash chess-trainer/run.sh evaluate' to check quality. ==="
    ;;

  full)
    echo "=== FULL TRAINING RUN ==="
    echo "--- Step 1: Build dataset ---"
    python -m chess_trainer.data_pipeline

    echo "--- Step 2: SFT ---"
    python -m chess_trainer.sft_train

    echo "--- Step 3: RL ---"
    python -m chess_trainer.rl_train

    echo "=== Training complete. Run 'bash chess-trainer/run.sh evaluate' next. ==="
    ;;

  evaluate)
    echo "=== EVALUATION ==="
    EVAL_GAMES=10 python -m chess_trainer.evaluate
    ;;

  play)
    echo "=== PLAY (you are White; type moves as UCI e.g. e2e4, or 'quit') ==="
    python -m chess_trainer.play
    ;;

  *)
    echo "Unknown mode: $MODE"
    echo "Usage: bash chess-trainer/run.sh [smoke|full|evaluate|play]"
    exit 1
    ;;
esac
