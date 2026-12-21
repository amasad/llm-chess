#!/bin/bash
set -eu
export PYTHONPATH=chess-trainer
python -u -m chess_trainer.inkling_conversion
python -u -m chess_trainer.inkling_conversion_games
