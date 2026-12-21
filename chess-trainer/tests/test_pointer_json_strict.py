"""The pointer files must stay strict JSON.

Python's json module serializes NaN/Infinity by default, but Node's
``JSON.parse`` rejects them -- the learn content pipeline reads
checkpoints.json and silently drops the registry when parsing fails.
"""

import json
import math
import os

import pytest

from chess_trainer.pointer_file import write_json_atomic

# Resolve the shipped registry relative to this test file, not the CWD, so the
# test works whether pytest runs from the workspace root or chess-trainer/.
_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts",
    "checkpoints.json",
)


def test_write_json_atomic_sanitizes_nan(tmp_path):
    path = os.path.join(str(tmp_path), "ptr.json")
    write_json_atomic(path, {"rate": math.nan, "xs": [1.0, math.inf], "ok": 0.5})
    with open(path) as f:
        text = f.read()
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"rate": None, "xs": [1.0, None], "ok": 0.5}


def test_checkpoints_json_is_strict_json():
    with open(_REGISTRY_PATH) as f:
        json.loads(f.read(), parse_constant=lambda tok: pytest.fail(f"non-JSON token {tok!r}"))
