"""Task: prove the play app uses the best-of-N vote policy the benchmarks
measured.

Three guarantees:
1. The server's shipped policy knobs (samples, temperature) match the
   benchmarked knobs (``eval_sampled_samples`` / ``eval_sampled_temperature``),
   and any drift is asserted loudly at startup + surfaced via /engine/health.
2. A random-legal fallback move is never silent: it is counted, logged, and
   flagged as ``engineFallback`` in the rendered state.
3. The startup policy check is recorded to run status (append-only bench log)
   so later drift is auditable.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer.config import CONFIG
from chess_trainer.tinker_io import Sample
from chess_trainer.webapp import server


# --------------------------------------------------------------------------- #
# 1. Policy parity with the benchmarks
# --------------------------------------------------------------------------- #
def test_default_policy_matches_benchmarked_policy():
    """The live app must play the exact policy the published numbers measured:
    always-score argmax on every ply (ARGMAX_EVERY_MOVE_VERDICT.md)."""
    report = server.shipped_policy_report()
    assert report["policy"] == "argmax-legal on every move (always-score)"
    assert report["always_score"] is True
    assert report["n_samples"] == 1
    assert report["temperature"] == 0.0
    assert report["drift"] is False


def test_always_score_off_reports_greedy_rescue(monkeypatch):
    """ENGINE_ALWAYS_SCORE=0 falls back to the benchmarked greedy+rescue."""
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", False)
    report = server.shipped_policy_report()
    assert report["policy"] == "greedy + constrained argmax-legal rescue"
    assert report["always_score"] is False
    assert report["drift"] is False


def test_policy_report_detects_drift(monkeypatch):
    monkeypatch.setattr(server, "ENGINE_SAMPLES", 8)  # the retired vote policy
    report = server.shipped_policy_report()
    assert report["drift"] is True


def test_startup_asserts_and_records_policy(monkeypatch, tmp_path):
    """_load_engine surfaces drift via ENGINE and appends a run-status record."""
    recorded = {}

    def _fake_append(run, row, dir=None):
        recorded["run"] = run
        recorded["row"] = row
        return row

    from chess_trainer import run_status

    monkeypatch.setattr(run_status, "append_bench", _fake_append)
    monkeypatch.setattr(server, "ENGINE_TEMPERATURE", 0.9)  # drift on purpose
    monkeypatch.setattr(server.checkpoints, "get_default_id", lambda: "ckpt-x")
    server.ENGINE.clear()
    try:
        server._load_engine()
        assert server.ENGINE["policy"]["drift"] is True
        assert "SHIPPED-POLICY DRIFT" in server.ENGINE["policy_drift"]
        assert recorded["run"] == "webapp_policy"
        assert recorded["row"]["event"] == "startup_policy_check"
        assert recorded["row"]["drift"] is True
        # health surfaces the drift for outside monitoring
        h = server.health()
        assert h["policyDrift"] is not None
        assert h["policy"]["drift"] is True
    finally:
        server.ENGINE.clear()


def test_startup_no_drift_records_clean_check(monkeypatch):
    recorded = {}
    from chess_trainer import run_status

    monkeypatch.setattr(
        run_status, "append_bench", lambda run, row, dir=None: recorded.update(row) or row
    )
    monkeypatch.setattr(server.checkpoints, "get_default_id", lambda: "ckpt-x")
    server.ENGINE.clear()
    try:
        server._load_engine()
        assert server.ENGINE.get("policy_drift") is None
        assert recorded["drift"] is False
        assert recorded["n_samples"] == 1
        assert recorded["temperature"] == 0.0
    finally:
        server.ENGINE.clear()


# --------------------------------------------------------------------------- #
# 2. The play path votes, and fallback is visible
# --------------------------------------------------------------------------- #
def _loaded_stub():
    return {"id": "ckpt-test", "client": object(), "tokenizer": None, "stage": "sft"}


def _patch_play(monkeypatch, texts):
    # These tests exercise the greedy+rescue fallback path explicitly.
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", False)
    monkeypatch.setattr(server, "_get_engine_client", lambda cid: _loaded_stub())
    monkeypatch.setattr(
        server,
        "_draw_samples",
        lambda loaded, prompt, n, cot, dense: [
            Sample(text=t, token_ids=[0], logprobs=None) for t in texts
        ],
    )


def test_engine_move_plays_majority_vote(monkeypatch):
    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    _patch_play(monkeypatch, ["e2e4", "e2e4", "d2d4", "garbage"])
    board = chess.Board()
    move, from_model, cid, _r, _t = server._engine_move(board)
    assert move == chess.Move.from_uci("e2e4")
    assert from_model is True
    assert cid == "ckpt-test"
    assert server.ENGINE["policy_stats"] == {"model_moves": 1, "fallback_moves": 0}


def test_engine_move_requests_expected_sample_count(monkeypatch):
    seen = {}

    def _draw(loaded, prompt, n, cot, dense):
        seen["n"] = n
        return [Sample(text="e2e4", token_ids=[0], logprobs=None)]

    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", False)
    monkeypatch.setattr(server, "_get_engine_client", lambda cid: _loaded_stub())
    monkeypatch.setattr(server, "_draw_samples", _draw)
    server._engine_move(chess.Board())
    assert seen["n"] == server.ENGINE_SAMPLES == 1  # greedy fallback policy


# --------------------------------------------------------------------------- #
# 2b. The shipped always-score policy (ARGMAX_EVERY_MOVE_VERDICT.md)
# --------------------------------------------------------------------------- #
def test_always_score_plays_argmax_without_sampling(monkeypatch):
    """Default policy: every terse ply is the scored argmax-legal move --
    counted as a model move, no greedy sample drawn at all."""
    import chess_trainer.evaluate as evaluate

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", True)
    monkeypatch.setattr(server, "_get_engine_client", lambda cid: _loaded_stub())
    argmax_move = chess.Move.from_uci("g1f3")
    monkeypatch.setattr(
        evaluate, "constrained_terse_argmax",
        lambda client, board, tokenizer=None, **kw: argmax_move,
    )

    def _boom(*a, **k):
        raise AssertionError("always-score must not draw greedy samples")

    monkeypatch.setattr(server, "_draw_samples", _boom)
    move, from_model, cid, _r, _t = server._engine_move(chess.Board())
    assert move == argmax_move
    assert from_model is True
    assert cid == "ckpt-test"
    assert server.ENGINE["policy_stats"] == {"model_moves": 1, "fallback_moves": 0}


def test_always_score_failure_degrades_to_greedy_rescue(monkeypatch, capsys):
    """A scoring failure never stalls play: the move degrades to the greedy
    sample path for that ply."""
    import chess_trainer.evaluate as evaluate

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    monkeypatch.setattr(server, "_get_engine_client", lambda cid: _loaded_stub())
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", True)

    calls = {"n": 0}

    def _flaky(client, board, tokenizer=None, **kw):
        calls["n"] += 1
        raise RuntimeError("echo scoring down")

    monkeypatch.setattr(evaluate, "constrained_terse_argmax", _flaky)
    monkeypatch.setattr(
        server, "_draw_samples",
        lambda loaded, prompt, n, cot, dense: [
            Sample(text="e2e4", token_ids=[0], logprobs=None)
        ],
    )
    move, from_model, *_ = server._engine_move(chess.Board())
    assert move == chess.Move.from_uci("e2e4")
    assert from_model is True
    assert calls["n"] == 1
    assert "always-score policy failed" in capsys.readouterr().err


def test_always_score_skipped_for_river_checkpoints(monkeypatch):
    """River has no teacher-forced scoring; its checkpoints keep sampling."""
    import chess_trainer.evaluate as evaluate

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", True)
    monkeypatch.setattr(
        server, "_get_engine_client",
        lambda cid: {**_loaded_stub(), "provider": "river"},
    )

    def _boom(*a, **k):
        raise AssertionError("always-score must not run for river checkpoints")

    monkeypatch.setattr(evaluate, "constrained_terse_argmax", _boom)
    monkeypatch.setattr(
        server, "_draw_samples",
        lambda loaded, prompt, n, cot, dense: [
            Sample(text="e2e4", token_ids=[0], logprobs=None)
        ],
    )
    move, from_model, *_ = server._engine_move(chess.Board())
    assert move == chess.Move.from_uci("e2e4") and from_model is True


def test_fallback_is_counted_and_flagged(monkeypatch, capsys):
    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    _patch_play(monkeypatch, ["z9z9", "nonsense"])
    board = chess.Board()
    move, from_model, cid, _r, _t = server._engine_move(board)
    assert move in board.legal_moves  # game never stalls
    assert from_model is False        # but the fallback is NOT silent:
    assert server.ENGINE["policy_stats"]["fallback_moves"] == 1
    assert "FALLBACK MOVE" in capsys.readouterr().err
    # ...and it is flagged in the state the browser renders
    board2 = chess.Board()
    board2.push(move)
    state = server._render(board2, "black", engine_move=move.uci(), engine_fallback=not from_model)
    assert state["engineFallback"] is True


def test_fallback_plays_constrained_rescue_when_available(monkeypatch, capsys):
    """All-illegal vote on a terse engine: the fallback is the constrained
    argmax-legal rescue (model-derived, deterministic), not a random move —
    and the fire is still counted and flagged (task #246)."""
    import chess_trainer.evaluate as evaluate

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    _patch_play(monkeypatch, ["z9z9", "nonsense"])
    rescue_move = chess.Move.from_uci("d2d4")
    monkeypatch.setattr(
        evaluate, "constrained_terse_argmax",
        lambda client, board, tokenizer=None, **kw: rescue_move,
    )
    move, from_model, cid, _r, _t = server._engine_move(chess.Board())
    assert move == rescue_move           # the model's argmax-legal, not random
    assert from_model is False           # still surfaced as a fallback fire
    assert cid == "ckpt-test"
    stats = server.ENGINE["policy_stats"]
    assert stats["fallback_moves"] == 1 and stats["rescued_moves"] == 1
    err = capsys.readouterr().err
    assert "FALLBACK MOVE" in err and "rescue" in err


def test_cot_fallback_stays_random_legal(monkeypatch):
    """A CoT engine's all-illegal fallback keeps the random-legal path (the
    rescue only supports the terse prompt format)."""
    import chess_trainer.evaluate as evaluate

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    monkeypatch.setattr(
        server, "_get_engine_client",
        lambda cid: {"id": "ckpt-cot", "client": object(), "tokenizer": None,
                     "stage": "cot_sft"},
    )
    monkeypatch.setattr(
        server, "_draw_samples",
        lambda loaded, prompt, n, cot, dense: [
            Sample(text="<think>garbage", token_ids=[0], logprobs=None)
        ],
    )
    def _boom(*a, **k):
        raise AssertionError("rescue must not be called for CoT engines")
    monkeypatch.setattr(evaluate, "constrained_terse_argmax", _boom)
    board = chess.Board()
    move, from_model, *_ = server._engine_move(board)
    assert move in board.legal_moves and from_model is False
    assert server.ENGINE["policy_stats"].get("rescued_moves", 0) == 0


def test_model_move_not_flagged_as_fallback():
    board = chess.Board()
    board.push(chess.Move.from_uci("e2e4"))
    state = server._render(board, "black", engine_move="e2e4", engine_fallback=False)
    assert state["engineFallback"] is False


def test_stream_no_checkpoint_fallback_flagged_and_counted():
    """Streaming path with no loadable checkpoint: fallback counted + flagged."""
    import asyncio
    import json

    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    orig = server._get_engine_client
    server._get_engine_client = lambda cid: None
    try:
        async def _collect():
            events = []
            async for ev in server._stream_engine_move(chess.Board(), "black", None):
                events.append(ev)
            return events

        events = asyncio.run(_collect())
    finally:
        server._get_engine_client = orig
    done = json.loads(events[-1].split("data: ", 1)[1].strip())
    assert done["type"] == "done"
    assert done["state"]["engineFallback"] is True
    assert server.ENGINE["policy_stats"]["fallback_moves"] == 1


def test_value_harness_scoring_failure_counts_fallback(monkeypatch, capsys):
    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}

    def _boom(*a, **k):
        raise RuntimeError("scoring backend down")

    import chess_trainer.provider_io as provider_io

    monkeypatch.setattr(provider_io, "batch_score_value_prompts", _boom)
    board = chess.Board()
    loaded = {"id": "value-ckpt", "client": object(), "tokenizer": None, "stage": "value"}
    move, from_model, cid, _r, _t = server._value_harness_move(board, loaded)
    assert move in board.legal_moves
    assert from_model is False
    assert server.ENGINE["policy_stats"]["fallback_moves"] == 1
    assert "FALLBACK MOVE" in capsys.readouterr().err


def test_value_harness_no_candidate_scored_counts_fallback(monkeypatch):
    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    import chess_trainer.provider_io as provider_io

    monkeypatch.setattr(
        provider_io, "batch_score_value_prompts", lambda client, prompts, system_prompt=None: [None] * len(prompts)
    )
    board = chess.Board()
    loaded = {"id": "value-ckpt", "client": object(), "tokenizer": None, "stage": "value"}
    move, from_model, _cid, _r, _t = server._value_harness_move(board, loaded)
    assert from_model is False
    assert server.ENGINE["policy_stats"]["fallback_moves"] == 1


def test_value_harness_scored_move_counts_model(monkeypatch):
    server.ENGINE["policy_stats"] = {"model_moves": 0, "fallback_moves": 0}
    import chess_trainer.provider_io as provider_io

    monkeypatch.setattr(
        provider_io,
        "batch_score_value_prompts",
        lambda client, prompts, system_prompt=None: [0.5] + [None] * (len(prompts) - 1),
    )
    board = chess.Board()
    loaded = {"id": "value-ckpt", "client": object(), "tokenizer": None, "stage": "value"}
    _move, from_model, _cid, _r, _t = server._value_harness_move(board, loaded)
    assert from_model is True
    assert server.ENGINE["policy_stats"] == {"model_moves": 1, "fallback_moves": 0}


def test_health_reports_policy_stats(monkeypatch):
    server.ENGINE["policy_stats"] = {"model_moves": 5, "fallback_moves": 2}
    h = server.health()
    assert h["policyStats"] == {"model_moves": 5, "fallback_moves": 2}
    assert h["policy"]["n_samples"] == server.ENGINE_SAMPLES
