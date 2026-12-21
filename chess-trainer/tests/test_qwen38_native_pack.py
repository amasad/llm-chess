import copy
import json
from collections import Counter
from pathlib import Path

import chess
import pytest

from chess_trainer import qwen38_native_pack as pack


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_exact_120_quota_when_every_cell_has_capacity():
    capacities = Counter({stratum: 20 for stratum in pack.STRATA})
    assert pack.selection_quotas(capacities) == {
        stratum: 20 for stratum in pack.STRATA
    }


def test_fallback_is_100_rows_and_nearly_cell_balanced():
    capacities = Counter({stratum: 100 for stratum in pack.STRATA})
    capacities["black", "opening"] = 14
    quotas = pack.selection_quotas(capacities)
    assert sum(quotas.values()) == 100
    assert max(quotas.values()) - min(quotas.values()) == 4


def test_fallback_refuses_an_underfilled_source_pool():
    capacities = Counter({stratum: 100 for stratum in pack.STRATA})
    capacities["black", "opening"] = 13
    with pytest.raises(ValueError, match="short strata"):
        pack.selection_quotas(capacities)


def test_validate_rejects_fabricated_or_incomplete_cached_legal_set():
    rows = []
    for index in range(100):
        board = chess.Board()
        if index:
            board.fullmove_number = index + 1
        row = {
            "id": f"p{index}",
            "fen": board.fen(),
            "color": "white",
            "phase": pack.phase_of(board, pack.PHASE_LIMITS),
            "moves": {"e2e4": 0},
        }
        row["position_sha256"] = pack.canonical_sha256(row)
        rows.append(row)
    doc = {
        "schema": pack.SCHEMA,
        "positions": rows,
        "selection": {
            "selected_counts": dict(Counter(
                f"{row['color']}:{row['phase']}" for row in rows
            ))
        },
        "label_coverage": {"complete_legal_set_cp_rows": 0},
    }
    with pytest.raises(ValueError, match="incomplete cached legal move set"):
        pack.validate_pack(copy.deepcopy(doc))


def test_committed_pack_is_exact_balanced_and_manifest_pins_bytes():
    pack_path = PROJECT_ROOT / "docs/research/qwen38_native/pack.json"
    manifest_path = PROJECT_ROOT / "docs/research/qwen38_native/pack_manifest.json"
    doc = json.loads(pack_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    summary = pack.validate_pack(doc)
    assert summary["positions"] == 120
    assert set(summary["selected_counts"].values()) == {20}
    assert doc["label_coverage"]["complete_legal_set_cp_rows"] == 120
    assert manifest["pack_file_sha256"] == pack.file_sha256(pack_path)
    assert manifest["source_files"][0]["sha256"] == (
        "0a8ba2b63d3ee5add119dfd199d48a99259073360a866b8c9ee65cd31d5832e6"
    )