import pytest

from chess_trainer.cross_model_final_evidence import aggregate


def test_manifest_aggregate_is_path_and_leaf_sensitive():
    a = [{"path": "a.json", "sha256": "00" * 32}]
    assert aggregate(a) == aggregate(list(reversed(a)))
    assert aggregate(a) != aggregate([{"path": "b.json", "sha256": "00" * 32}])
    assert aggregate(a) != aggregate([{"path": "a.json", "sha256": "01" * 32}])


def test_manifest_aggregate_rejects_invalid_leaf_hash():
    with pytest.raises(ValueError):
        aggregate([{"path": "a.json", "sha256": "not-a-digest"}])