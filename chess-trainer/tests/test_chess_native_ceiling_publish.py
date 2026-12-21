import hashlib
import pytest
from chess_trainer import chess_native_ceiling_publish as publish


def test_publication_failure_retains_pending_then_retries_exact_bytes(tmp_path, monkeypatch):
    pending, final = tmp_path / "pending.json", tmp_path / "final.json"
    body = b'{"fixed":"analysis"}\n'
    pending.write_bytes(body)
    observed = []
    def fail(data, _namespace):
        observed.append(data)
        raise RuntimeError("store unavailable")
    monkeypatch.setattr(publish, "put_bytes", fail)
    with pytest.raises(RuntimeError, match="store unavailable"):
        publish.publish_exact(pending, final, "test")
    assert pending.read_bytes() == body and not final.exists()
    def succeed(data, _namespace):
        observed.append(data)
        return {"sha": hashlib.sha256(data).hexdigest(), "bytes": len(data), "key": "test/hash"}
    monkeypatch.setattr(publish, "put_bytes", succeed)
    publish.publish_exact(pending, final, "test")
    publish.publish_exact(pending, final, "test")
    assert observed == [body, body, body]
    assert final.read_bytes() == body and not pending.exists()
    assert final.with_suffix(".receipt.json").exists()


def test_pending_cannot_replace_a_different_published_analysis(tmp_path):
    pending, final = tmp_path / "pending.json", tmp_path / "final.json"
    pending.write_text("new")
    final.write_text("old")
    with pytest.raises(RuntimeError, match="disagree"):
        publish.publish_exact(pending, final, "test")