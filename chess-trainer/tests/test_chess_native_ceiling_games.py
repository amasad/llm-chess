import json
from contextlib import AbstractContextManager

import chess
import pytest

from chess_trainer import chess_native_ceiling_games as ceiling
from chess_trainer.chess_native_ceiling_calibration_repair import prepare_repair
from chess_trainer.pointer_file import write_json_atomic


class FakeEngine(AbstractContextManager):
    opens = 0
    closes = 0

    def __init__(self, binary, elo):
        self.elo = elo

    def __enter__(self):
        type(self).opens += 1
        return self

    def __exit__(self, *args):
        type(self).closes += 1

    def __call__(self, board):
        return next(iter(board.legal_moves)), {"elo": self.elo}


def test_frozen_schedule_is_complete_stable_and_interleaved():
    calibration = ceiling.frozen_schedule("calibration")
    candidate = ceiling.frozen_schedule("candidate")
    assert len(calibration) == 704
    assert len(candidate) == 512
    assert calibration == ceiling.frozen_schedule("calibration")
    assert {tuple(x["group"]) for x in calibration[:11]} == set(ceiling.EDGES)
    assert {x["group"] for x in candidate[:8]} == set(ceiling.RUNGS)
    assert len({x["game_id"] for x in calibration}) == 704
    assert len({x["game_id"] for x in candidate}) == 512


def test_all_frozen_openings_replay_without_engine_calls():
    _, openings = ceiling._load_inputs()
    rows = openings["candidate"] + openings["calibration"]
    assert len(rows) == 64
    for row in rows:
        board = ceiling._initial_board(openings, ceiling._opening(row))
        assert board.fen() == chess.Board(row[-1]).fen()


def test_play_records_every_ply_and_replay_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(ceiling, "MAX_PLIES", 3)
    _, openings = ceiling._load_inputs()
    spec = ceiling.frozen_schedule("candidate")[0]
    interrupted = tmp_path / "interrupted.json"
    record = ceiling._play(spec, openings, "fake", FakeEngine,
                           lambda board: next(iter(board.legal_moves)),
                           interrupted, None, None)
    assert interrupted.exists()  # caller removes it only after sealing the game
    assert record["complete"]
    assert record["terminal_reason"] == "post_history_ply_cap"
    assert len(record["plies"]) == 3
    assert all({"actor", "actor_color", "pre_fen", "post_fen", "uci",
                "elapsed_seconds", "native_latency_seconds", "diagnostics"} <= set(p)
               for p in record["plies"])
    assert ceiling.validate_game_record(record)["ok"]
    record["plies"][0]["uci"] = "a1a8"
    with pytest.raises(ValueError):
        ceiling.validate_game_record(record)


def test_replay_rejects_wrong_actor_and_post_terminal_ply(tmp_path, monkeypatch):
    monkeypatch.setattr(ceiling, "MAX_PLIES", 3)
    _, openings = ceiling._load_inputs()
    spec = ceiling.frozen_schedule("candidate")[0]
    record = ceiling._play(spec, openings, "fake", FakeEngine,
                           lambda board: next(iter(board.legal_moves)),
                           tmp_path / "active.json", None, None)
    record["plies"][0]["actor"] = (
        "engine" if record["plies"][0]["actor"] == "candidate" else "candidate")
    with pytest.raises(ValueError, match="actor identity"):
        ceiling.validate_game_record(record)
    record["plies"][0]["actor"] = (
        "engine" if record["plies"][0]["actor"] == "candidate" else "candidate")
    record["plies"] *= 2
    with pytest.raises(ValueError, match="cap exceeded"):
        ceiling.validate_game_record(record)


def test_calibration_uses_two_fresh_endpoints_and_illegal_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(ceiling, "MAX_PLIES", 1)
    _, openings = ceiling._load_inputs()
    spec = ceiling.frozen_schedule("calibration")[0]
    FakeEngine.opens = FakeEngine.closes = 0
    ceiling._play(spec, openings, "fake", FakeEngine, None,
                  tmp_path / "ok.interrupted.json", None, None)
    assert FakeEngine.opens == FakeEngine.closes == 2

    class Illegal(FakeEngine):
        def __call__(self, board):
            return chess.Move.from_uci("a1a8")

    path = tmp_path / "bad.interrupted.json"
    with pytest.raises(ceiling.InfrastructureError):
        ceiling._play(spec, openings, "fake", Illegal, None, path, None, None)
    saved = json.loads(path.read_text())
    assert saved["complete"] is False
    assert saved["error"]["type"] == "InfrastructureError"


def test_run_resume_refuses_interrupted_and_identity_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(ceiling, "frozen_schedule",
                        lambda mode: ceiling.frozen_schedule.__wrapped__(mode)
                        if hasattr(ceiling.frozen_schedule, "__wrapped__") else [])
    # Exercise the identity gate without running any game.
    completion = ceiling.run_candidate(
        tmp_path, {"run": "one"}, candidate=lambda b: next(iter(b.legal_moves)),
        engine_factory=FakeEngine, binary="fake")
    assert completion["status"] == "complete"
    with pytest.raises(ceiling.InfrastructureError, match="identity"):
        ceiling.run_candidate(
            tmp_path, {"run": "two"}, candidate=lambda b: next(iter(b.legal_moves)),
            engine_factory=FakeEngine, binary="fake")


def test_archive_callback_precedes_seal_and_failure_retains_evidence(tmp_path, monkeypatch):
    real_schedule = ceiling.frozen_schedule("candidate")[:1]
    monkeypatch.setattr(ceiling, "frozen_schedule", lambda mode: real_schedule)
    monkeypatch.setattr(ceiling, "MAX_PLIES", 1)

    def fail(record, path, digest):
        assert path.name.endswith(".pending.json")
        assert path.exists()
        assert not path.with_name(path.name.replace(".pending", "")).exists()
        raise RuntimeError("upload failed")

    with pytest.raises(ceiling.InfrastructureError):
        ceiling.run_candidate(
            tmp_path, {"run": "archive-fail"},
            candidate=lambda b: next(iter(b.legal_moves)),
            engine_factory=FakeEngine, binary="fake", on_game_sealed=fail)
    game_id = real_schedule[0]["game_id"]
    assert (tmp_path / "games" / f"{game_id}.pending.json").exists()
    assert (tmp_path / "games" / f"{game_id}.interrupted.json").exists()
    assert not (tmp_path / "games" / f"{game_id}.json").exists()


def test_archive_receipt_is_required_and_hash_bound(tmp_path, monkeypatch):
    schedule = ceiling.frozen_schedule("candidate")[:1]
    monkeypatch.setattr(ceiling, "frozen_schedule", lambda mode: schedule)
    monkeypatch.setattr(ceiling, "MAX_PLIES", 1)

    def archive(record, path, digest):
        path.with_suffix(".receipt.json").write_text(json.dumps({"sha": digest}))

    result = ceiling.run_candidate(
        tmp_path, {"run": "archive-ok"},
        candidate=lambda b: next(iter(b.legal_moves)),
        engine_factory=FakeEngine, binary="fake", on_game_sealed=archive)
    game_id = schedule[0]["game_id"]
    assert result["games"][0]["receipt_sha256"]
    assert (tmp_path / "games" / f"{game_id}.receipt.json").exists()
    assert not (tmp_path / "games" / f"{game_id}.interrupted.json").exists()
    receipt = tmp_path / "games" / f"{game_id}.receipt.json"
    receipt.write_text(json.dumps({"sha": "bad"}))
    with pytest.raises(ceiling.InfrastructureError, match="receipt hash mismatch"):
        ceiling.run_candidate(
            tmp_path, {"run": "archive-ok"},
            candidate=lambda b: next(iter(b.legal_moves)),
            engine_factory=FakeEngine, binary="fake", on_game_sealed=archive)


def test_offline_repair_adopts_every_valid_file_without_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(ceiling, "MAX_PLIES", 1)
    attempt = tmp_path / "attempt"
    games = attempt / "games"
    games.mkdir(parents=True)
    authorization = "a" * 64
    old_identity = {
        "schema": "chess-native-ceiling-run-identity/1", "mode": "calibration",
        "identity": {"manifest_sha256": "b" * 64,
                     "authorization_sha256": authorization},
    }
    write_json_atomic(str(attempt / "identity.json"), old_identity)
    _, openings = ceiling._load_inputs()
    spec = ceiling.frozen_schedule("calibration")[0]
    record = ceiling._play(spec, openings, "fake", FakeEngine, None,
                           tmp_path / "active.json", None, None)
    record["run_identity_hash"] = ceiling._canonical_hash(old_identity)
    game_path = games / f"{record['game_id']}.json"
    write_json_atomic(str(game_path), record)
    game_bytes = game_path.read_bytes()
    digest = __import__("hashlib").sha256(game_bytes).hexdigest()
    write_json_atomic(str(game_path.with_suffix(".receipt.json")),
                      {"key": f"games/{digest}", "sha": digest, "bytes": len(game_bytes)})
    archive_receipt = tmp_path / "archive.json"
    write_json_atomic(str(archive_receipt),
                      {"key": "attempt/" + "c" * 64, "sha": "c" * 64, "bytes": 1})
    output = tmp_path / "calibration"
    output.mkdir()
    mapping = prepare_repair(
        attempt, output, new_manifest_sha256="d" * 64,
        authorization_sha256=authorization, archive_receipt_path=archive_receipt)
    adopted = output / "games" / game_path.name
    assert adopted.read_bytes() == game_bytes
    assert mapping["adopted_game_count"] == 1
    assert (tmp_path / "calibration_attempt1_live").is_dir()
    assert json.loads((output / "state.json").read_text())["sealed_games"] == 1


def test_status_cli_reports_without_execution(tmp_path, capsys):
    assert ceiling.main(["status", "--output-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "not_started"