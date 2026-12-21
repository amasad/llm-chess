"""Serving parity for perception checkpoints (task #437).

The experiment is only meaningful if the engine sends a perception checkpoint
the *same* prompt it was trained on. That is easy to get wrong in a way no
bench would report as a bug: a missing block just looks like a weaker model.

These tests drive the real server entry point (``_engine_move``) with a fake
sampling client and assert on the token ids that reach the provider, so they
cover the whole chain: registry entry -> loaded client flag ->
``constrained_terse_argmax`` -> ``render_prompt``. They also assert the
converse -- a NON-perception checkpoint must never get the block.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer import chess_core, checkpoints, perception


class _StubTokenizer:
    """Char-level identity codec (same trick tinker_io's self-test uses), so a
    captured ModelInput can be decoded straight back into the prompt text."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Fut:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _CapturingClient:
    """Records every scored sequence instead of talking to a provider."""

    def __init__(self):
        self.seen: list[str] = []
        self.tok = _StubTokenizer()

    def get_tokenizer(self):
        return self.tok

    def compute_logprobs(self, model_input):
        ids = model_input.to_ints()
        self.seen.append(self.tok.decode(ids))
        return _Fut([0.0] * len(ids))


@pytest.fixture
def server(monkeypatch):
    server = pytest.importorskip("chess_trainer.webapp.server")
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
    monkeypatch.delenv(perception.ENV_VAR, raising=False)
    return server


def _drive(server, monkeypatch, *, perception_on: bool, board: chess.Board):
    client = _CapturingClient()
    loaded = {
        "id": "arm-1234",
        "client": client,
        "tokenizer": client.tok,
        "stage": "percprc_sft" if perception_on else "percctl_sft",
        "provider": "tinker",
        "perception": perception_on,
    }
    monkeypatch.setattr(server, "_get_engine_client", lambda cid: loaded)
    monkeypatch.setattr(server, "ENGINE_ALWAYS_SCORE", True)
    move, from_model, cid, _reasoning, _trunc = server._engine_move(board, "arm-1234")
    assert from_model and cid == "arm-1234"
    assert move in board.legal_moves
    assert client.seen, "the always-score policy scored nothing"
    return client.seen


def test_served_prompt_is_byte_identical_to_the_training_prompt(server, monkeypatch):
    """What the engine sends == what the corpus builder wrote, byte for byte."""
    board = chess.Board()
    for uci in ("e2e4", "c7c5", "g1f3"):
        board.push_uci(uci)

    # The training row for this position, built the way the corpus builder
    # builds it: a plain rendered prompt with the block spliced in.
    training_prompt = perception.add_to_prompt(chess_core.render_prompt(board))

    seen = _drive(server, monkeypatch, perception_on=True, board=board)
    for scored in seen:
        assert scored.startswith(training_prompt), (
            "served prompt differs from the training prompt:\n"
            f"--- served ---\n{scored[:len(training_prompt)]!r}\n"
            f"--- trained ---\n{training_prompt!r}"
        )
        # ... and the only thing after it is the trained completion format.
        assert scored[len(training_prompt):].strip() in {
            m.uci() for m in board.legal_moves
        }


def test_plain_checkpoint_never_gets_the_block(server, monkeypatch):
    board = chess.Board()
    board.push_uci("e2e4")
    seen = _drive(server, monkeypatch, perception_on=False, board=board)
    plain = chess_core.render_prompt(board)
    for scored in seen:
        assert not perception.has_block(scored)
        assert scored.startswith(plain)


def test_one_process_can_serve_both_formats(server, monkeypatch):
    """The engine serves several checkpoints at once, so the format has to be
    a per-checkpoint fact, not a process-wide flag."""
    board = chess.Board()
    board.push_uci("d2d4")
    with_block = _drive(server, monkeypatch, perception_on=True, board=board)
    without = _drive(server, monkeypatch, perception_on=False, board=board)
    assert all(perception.has_block(s) for s in with_block)
    assert not any(perception.has_block(s) for s in without)


def test_registry_modes_decide_the_format():
    """`perception` is a real registry mode and composes with terse/cot."""
    assert "perception" in checkpoints.KNOWN_MODES
    assert checkpoints.is_perception({"modes": ["terse", "cot", "perception"]})
    assert not checkpoints.is_perception({"modes": ["terse", "cot"]})
    assert not checkpoints.is_perception(None)
    # An explain-capable perception checkpoint stays explain-capable.
    assert checkpoints.is_explain_capable({"modes": ["terse", "cot", "perception"]})


def test_set_perception_from_entry_respects_an_explicit_env(monkeypatch):
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
    monkeypatch.delenv(perception.ENV_VAR, raising=False)
    # Registry decides when the env is silent (what bench/ladder rely on).
    assert chess_core.set_perception_from_entry({"modes": ["terse", "perception"]})
    assert not chess_core.set_perception_from_entry({"modes": ["terse"]})
    # An explicit env pin wins (corpus builds, deliberate cross-format probes).
    monkeypatch.setenv(perception.ENV_VAR, "1")
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
    assert chess_core.set_perception_from_entry({"modes": ["terse"]})
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
