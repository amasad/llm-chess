import io
import tarfile

import pytest

from chess_trainer.chess_native_archive_audit import inspect_phase, sha, verified_members


def test_missing_replies_never_become_verified_results():
    games = {}
    for color in ("w", "b"):
        for arm in ("candidate", "incumbent"):
            scenario = f"op01-r00-{color}"
            games[f"{scenario}:{arm}"] = {
                "scenario_id": scenario, "side": arm, "opening_cluster_id": "op01",
                "result": {"result": "draw", "plies": 2, "model_moves": 1,
                           "fallback_moves": 0,
                           "move_uci": ["e2e4" if color == "w" else "e7e5"]},
            }
    result = inspect_phase(games, [{"id": "op01", "moves": []}], 1, 2)
    assert not result["arithmetic_discrepancies"]
    assert result["records_missing_complete_transcript_or_terminal_evidence"] == 4
    assert result["first_model_moves_independently_legal"] == 2
    assert result["legal_game_transitions_verified"] is False
    assert result["outcome_and_terminal_reason_verified"] is False
    games["op01-r00-w:candidate"]["result"]["model_moves"] = 2
    assert inspect_phase(games, [{"id": "op01", "moves": []}], 1, 2)["arithmetic_discrepancies"]


def archive(name, body):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        member = tarfile.TarInfo(name)
        member.size = len(body)
        tar.addfile(member, io.BytesIO(body))
    return buf.getvalue()


def test_digest_and_member_identity_fail_closed():
    entry = {"path": "good", "bytes": 4, "sha256": sha(b"data")}
    assert verified_members(archive("good", b"data"), [entry]) == {"good": b"data"}
    with pytest.raises(ValueError, match="digest"):
        verified_members(archive("good", b"evil"), [entry])
    with pytest.raises(ValueError, match="unsafe"):
        verified_members(archive("../good", b"data"), [entry])
    with pytest.raises(ValueError, match="unexpected"):
        verified_members(archive("other", b"data"), [entry])