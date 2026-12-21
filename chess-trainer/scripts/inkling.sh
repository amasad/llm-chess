#!/bin/bash
set -eu
export PYTHONPATH=chess-trainer
# The producer atomically renames only a complete, counted set of rows.
if [ ! -e chess-trainer/docs/research/inkling_pilot.json ]; then
  timeout 300 bash -c 'until test -s chess-trainer/artifacts/inkling/pilot.jsonl; do sleep 3; done' || exit 1
fi
python -u -m chess_trainer.inkling_train
python -u -m chess_trainer.inkling_games
