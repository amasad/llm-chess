"""The archived diagnostic is intentionally offline and fails on evidence drift."""

import copy
import json

import pytest

from chess_trainer import cross_model_archive as archive
from chess_trainer import conversion_gate as gate


@pytest.fixture
def evidence():
    # These immutable, tracked files are the actual research evidence, not
    # providers. No regenerated labels or synthetic model scores are used.
    return (
        archive.verified_json(gate.DEFAULT_REPORT_PATH, archive.GATE_SHA),
        archive.verified_json(gate.DEFAULT_PACK_PATH, archive.PACK_SHA),
    )


def test_reproduces_selected_pack_not_a_strength_claim(evidence):
    report = archive.analyse(*evidence)
    assert report["positions"] == 98
    assert report["paired_cp_loss"]["candidate_lower"] == 52
    assert report["paired_cp_loss"]["equal"] == 31
    assert report["paired_cp_loss"]["candidate_higher"] == 15
    assert report["held_advantage"] == {
        "rescue": 27, "harm": 1, "both_success": 11, "neither_success": 59,
    }
    assert report["avoided_severe_blunder"]["rescue"] == 41
    assert report["avoided_severe_blunder"]["harm"] == 0
    assert report["oracle"]["deployable"] is False
    assert report["new_model_calls"] == 0
    assert "vectors" in report["missing"][0]
    control = report["uniform_legal_control"]
    assert control["lower_loss_expected_count"] + control["equal_loss_expected_count"] + control["higher_loss_expected_count"] == pytest.approx(98)
    assert all(r["history_uci"] for r in report["pairs"])


@pytest.mark.parametrize("change", ["identity", "duplicate", "missing", "loss", "history"])
def test_rejects_corrupted_or_misattributed_evidence(evidence, change):
    doc, pack = copy.deepcopy(evidence)
    if change == "identity":
        doc["target"]["checkpoint"]["checkpoint_id"] = "wrong"
    elif change == "duplicate":
        doc["target"]["metrics"]["per_position"].append(doc["target"]["metrics"]["per_position"][0])
    elif change == "missing":
        doc["target"]["metrics"]["per_position"].pop()
    elif change == "loss":
        doc["target"]["metrics"]["per_position"][0]["chosen_cp_loss"] += 1
    else:
        pack["positions"][0]["history_uci"].pop()
        # Even if an attacker adjusts the internal digest, replay must reject.
        doc["pack"]["positions_sha256"] = gate._sha(pack["positions"])
    with pytest.raises(gate.PackError):
        archive.analyse(doc, pack)


def test_whole_file_hash_fails_before_parsing(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"not": "the evidence"}))
    with pytest.raises(gate.PackError, match="expected"):
        archive.verified_json(path, archive.GATE_SHA)