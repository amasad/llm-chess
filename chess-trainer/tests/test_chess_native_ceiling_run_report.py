import pytest
from chess_trainer.chess_native_ceiling_report import analysis_row
from chess_trainer.chess_native_ceiling_run import NativeClient


@pytest.mark.parametrize("color,result,wanted", [
    ("white", "1-0", "win"), ("black", "1-0", "loss"),
    ("white", "0-1", "loss"), ("black", "0-1", "win"),
    ("black", "1/2-1/2", "draw"),
])
def test_perspective_conversion(color, result, wanted):
    base = {"mode": "candidate", "candidate_color": color, "opening_id": "c01",
            "family_id": "open_games", "group": 2000, "result": result,
            "terminal_reason": "post_history_ply_cap"}
    row = analysis_row(base)
    assert row["result"] == wanted
    assert row["model_is_white"] == (color == "white")
    assert row["capped"]
    base.update(mode="calibration", lower_color=color, group=[1900, 2000])
    row = analysis_row(base)
    assert row["result"] == wanted
    assert row["low_is_white"] == (color == "white")


def test_native_latency_cannot_silently_be_transport_latency(monkeypatch):
    import chess
    board = chess.Board()
    client = NativeClient("localhost", 1, lambda: None)
    result = {"uci": "e2e4", "fen": board.fen(en_passant="fen"), "uci_history": []}
    monkeypatch.setattr(client, "request", lambda _: result)
    with pytest.raises(RuntimeError, match="native-only"):
        client(board)
    result["native_seconds"] = .1
    assert client(board)["native_latency_seconds"] == .1