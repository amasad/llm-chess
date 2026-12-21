"""Startup regressions for the Elo ladder entrypoint.

The ladder is launched as ``python -m chess_trainer.elo_ladder``; a missing
module-level constant or a mis-ordered ``__main__`` block breaks it before any
work starts. These tests fail fast on that class of bug.
"""

import os
import subprocess
import sys

import chess_trainer.elo_ladder as ladder


def test_module_globals_exist():
    # Everything main()/calibrate() reach at startup must exist at module level.
    assert isinstance(ladder.DEFAULT_LEVELS, str) and ladder.DEFAULT_LEVELS
    assert set(ladder.WEAK_RUNGS)  # named sub-1320 rungs
    assert all(r in ladder.WEAK_RUNGS for r, _ in ladder.CALIBRATION_CHAIN)
    assert ladder.CALIBRATION_PATH.endswith("elo_calibration.json")
    assert callable(ladder._parse_levels)
    assert callable(ladder.calibrate)
    assert callable(ladder.main)


def test_parse_levels_numeric_only():
    rungs = ladder._parse_levels("1320, 1500")
    assert [(r.key, r.elo, r.name) for r in rungs] == [
        ("1320", 1320, None),
        ("1500", 1500, None),
    ]


def test_parse_levels_unknown_token_aborts():
    try:
        ladder._parse_levels("not-a-rung")
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown rung token must abort")


def test_entrypoint_starts_without_nameerror():
    # Unconfigured invocation must exit with the usage hint, not a NameError.
    # The subprocess does not inherit pytest's sys.path entries, so point it
    # at the package explicitly -- otherwise the test only passes when the
    # caller happens to export PYTHONPATH=chess-trainer.
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "chess_trainer.elo_ladder"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    out = proc.stdout + proc.stderr
    assert "NameError" not in out, out
    assert "ELO_CHECKPOINT_ID" in out, out
