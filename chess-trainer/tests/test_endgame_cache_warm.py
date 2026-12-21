from chess_trainer import endgame_cache_warm as warmer


def test_worker_pull_discards_unsealed_local_chunk(tmp_path, monkeypatch):
    cache_path = tmp_path / "worker.jsonl"
    meta_path = tmp_path / "worker.meta.json"
    cache_path.write_text('{"torn":')
    calls = []

    monkeypatch.setattr(
        warmer.tp,
        "_cache_paths",
        lambda seed, win_bias: (str(cache_path), str(meta_path)),
    )
    monkeypatch.setattr(
        warmer.tp,
        "_cache_key",
        lambda seed, win_bias: f"worker-{seed}",
    )

    def pull(key, jsonl_path, sidecar_path):
        calls.append((key, jsonl_path, sidecar_path, cache_path.exists()))
        cache_path.write_text('{"complete": true}\n')
        meta_path.write_text('{"rows": 1}\n')
        return True

    monkeypatch.setattr(warmer.dataset_registry, "pull", pull)

    assert warmer._pull_worker_chunk(1007)
    assert calls == [
        ("worker-1007", str(cache_path), str(meta_path), False)
    ]
    assert meta_path.exists()


def test_worker_pull_accepts_sealed_local_chunk(tmp_path, monkeypatch):
    cache_path = tmp_path / "worker.jsonl"
    meta_path = tmp_path / "worker.meta.json"
    cache_path.write_text('{"complete": true}\n')
    meta_path.write_text('{"rows": 1}\n')

    monkeypatch.setattr(
        warmer.tp,
        "_cache_paths",
        lambda seed, win_bias: (str(cache_path), str(meta_path)),
    )
    monkeypatch.setattr(
        warmer.dataset_registry,
        "pull",
        lambda *args: (_ for _ in ()).throw(AssertionError("sealed chunk was pulled")),
    )

    assert warmer._pull_worker_chunk(1007)