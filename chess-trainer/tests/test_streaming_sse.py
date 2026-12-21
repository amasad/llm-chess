"""Regression tests for the SSE streaming helpers.

Three bugs fixed; one test class or function per bug.

Bug 1 — stream worker: ``<move>`` split across chunk boundaries
  • The stream worker previously broke out of the iterator as soon as
    ``<move>`` appeared in accumulated text, truncating the first sample
    before completion.  The fix: keep consuming to completion (for voting);
    only stop *forwarding* chunks to the client, trimming the boundary chunk
    to the reasoning portion.

Bug 2 — consumeSSE (TypeScript): AbortError doesn't settle outer promise
  • Tested in ``chess-api.abort.test.ts`` (Node.js native test runner).

Bug 3 — stream generator: runtime failures emit structured error events
  • Before the fix: exceptions inside ``_stream_engine_move`` escaped the
    generator, leaving the client with "stream ended without a done event".
  • After the fix: a ``{"type":"error","message":"…"}`` event is yielded.
"""

from __future__ import annotations

import asyncio

import chess
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _simulate_stream_worker(chunks: list[str]) -> tuple[list[str], str]:
    """Replicate the fixed ``_stream_worker`` forwarding logic without threading.

    Returns ``(forwarded_chunks, full_accumulated_text)``.

    *forwarded_chunks* is what the server would push to the SSE chunk queue
    (i.e. what the client sees live).  *full_accumulated_text* is what is
    available for the majority vote regardless of the forwarding cut-off.

    Matches the pending-prefix algorithm in server.py: potential trailing
    prefixes of ``<move>`` are held back until the next chunk resolves
    whether they complete the tag or not, preventing partial tags from
    leaking to the client.
    """
    MOVE_TAG = "<move>"
    accumulated = ""
    forwarded: list[str] = []
    forwarding = True
    pending = ""   # trailing MOVE_TAG prefix buffered from previous chunk

    for chunk in chunks:
        accumulated += chunk
        if forwarding:
            to_process = pending + chunk
            pending = ""
            if MOVE_TAG in to_process:
                forwarding = False
                move_pos = to_process.index(MOVE_TAG)
                reasoning_part = to_process[:move_pos]
                if reasoning_part:
                    forwarded.append(reasoning_part)
                # keep consuming – no break (that was the bug)
            else:
                # Hold back any trailing prefix of MOVE_TAG
                for plen in range(
                    min(len(MOVE_TAG) - 1, len(to_process)), 0, -1
                ):
                    if to_process.endswith(MOVE_TAG[:plen]):
                        pending = to_process[-plen:]
                        to_process = to_process[:-plen]
                        break
                if to_process:
                    forwarded.append(to_process)
        # forwarding=False: accumulate for vote, nothing forwarded

    # Flush held-back prefix if stream ended without completing the tag
    if forwarding and pending:
        forwarded.append(pending)

    return forwarded, accumulated


# ═══════════════════════════════════════════════════════════════════════════════
# Bug 1 — <move> split across chunk boundaries
# ═══════════════════════════════════════════════════════════════════════════════

class TestStreamWorkerChunkBoundary:
    """_stream_worker must forward only the pre-``<move>`` reasoning while
    accumulating the full text for voting, even when the tag is split."""

    def test_move_entirely_in_one_later_chunk(self):
        chunks = ["I think e4 is best. ", "<move>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "I think e4 is best. "
        assert text == "I think e4 is best. <move>e2e4</move>"

    def test_move_split_lt_mo_ve_gt(self):
        """Classic split: '<mo' in one chunk, 've>' in the next."""
        chunks = ["Best is e4. <mo", "ve>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "Best is e4. "
        assert text == "Best is e4. <move>e2e4</move>"
        # No partial tag leaks to the client
        assert all("<mo" not in c and "<move" not in c for c in forwarded)

    def test_move_split_only_lt_in_boundary_chunk(self):
        """Only '<' arrives in the boundary chunk, rest in subsequent chunks."""
        chunks = ["Reasoning text", "<", "move>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "Reasoning text"
        assert text == "Reasoning text<move>e2e4</move>"

    def test_move_split_across_three_chunks(self):
        """Tag split across three chunks: '<m', 'ov', 'e>…'."""
        chunks = ["Reasoning ", "<m", "ov", "e>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "Reasoning "
        assert text == "Reasoning <move>e2e4</move>"

    def test_move_in_first_chunk_nothing_forwarded(self):
        """<move> in the very first chunk — nothing is forwarded."""
        chunks = ["<move>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert forwarded == []
        assert text == "<move>e2e4</move>"

    def test_reasoning_and_move_in_same_single_chunk(self):
        """Reasoning and <move> in one chunk — trim to pre-tag portion."""
        chunks = ["Reasoning <move>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "Reasoning "
        assert text == "Reasoning <move>e2e4</move>"

    def test_chunks_after_move_tag_still_accumulated(self):
        """Chunks AFTER <move> must be accumulated (for vote) but not forwarded."""
        chunks = ["Think", "<move>e2e4</move>", " trailing tokens"]
        forwarded, text = _simulate_stream_worker(chunks)
        assert "".join(forwarded) == "Think"
        assert " trailing tokens" in text
        assert "<move>e2e4</move>" in text

    def test_full_text_is_vote_ready(self):
        """The accumulated text must be parseable as a complete CoT completion."""
        chunks = ["e4 controls the centre. <mo", "ve>e2e4</move>"]
        forwarded, text = _simulate_stream_worker(chunks)
        # Verify vote-relevant portions are intact
        assert "<move>e2e4</move>" in text
        assert "e4 controls the centre." in text
        # Client only saw the reasoning part
        assert "".join(forwarded) == "e4 controls the centre. "


# ═══════════════════════════════════════════════════════════════════════════════
# Bug 3 — _stream_engine_move emits error event on runtime failure
# ═══════════════════════════════════════════════════════════════════════════════

class TestStreamEngineMovError:
    """When _engine_move raises mid-stream, _stream_engine_move must emit a
    structured error event rather than letting the exception escape the
    generator (which would leave the client waiting for a done event forever).
    """

    def _run_stream(self, monkeypatch, board: chess.Board) -> list[dict]:
        """Drive _stream_engine_move to completion and return all parsed events."""
        import json as _json
        from chess_trainer.webapp.server import _stream_engine_move

        # Arrange: a fake non-Fireworks client so we hit the blocking path
        class _FakeClient:
            pass

        monkeypatch.setattr(
            "chess_trainer.webapp.server._get_engine_client",
            lambda _cid: {
                "id": "test-ckpt",
                "client": _FakeClient(),
                "tokenizer": None,
                "stage": "",
                "provider": "tinker",
            },
        )

        async def _collect() -> list[dict]:
            events = []
            async for raw in _stream_engine_move(board, "black", None, "e2e4"):
                # raw is "data: {...}\n\n"
                payload = raw.strip()
                if payload.startswith("data: "):
                    events.append(_json.loads(payload[6:]))
            return events

        return asyncio.run(_collect())

    def test_engine_move_exception_yields_error_event(self, monkeypatch):
        """RuntimeError inside _engine_move → error SSE event, not a raise."""
        def _boom(_board, _cid):
            raise RuntimeError("deliberate test explosion")

        monkeypatch.setattr(
            "chess_trainer.webapp.server._engine_move", _boom
        )
        board = chess.Board()
        board.push_uci("e2e4")

        events = self._run_stream(monkeypatch, board)

        error_events = [e for e in events if e.get("type") == "error"]
        assert error_events, f"Expected error event; got: {events}"
        assert "deliberate test explosion" in error_events[0]["message"]
        # No done event should follow an error
        done_events = [e for e in events if e.get("type") == "done"]
        assert not done_events

    def test_error_event_not_raised_to_caller(self, monkeypatch):
        """The generator must not raise — caller must receive the error event."""
        def _boom(_board, _cid):
            raise ValueError("another explosion")

        monkeypatch.setattr(
            "chess_trainer.webapp.server._engine_move", _boom
        )
        board = chess.Board()
        board.push_uci("e2e4")

        # If the generator raises, asyncio.run would propagate it.
        # The test passing means it was caught inside the generator.
        try:
            events = self._run_stream(monkeypatch, board)
        except Exception as exc:
            pytest.fail(f"Generator raised instead of emitting error event: {exc}")

        types = [e.get("type") for e in events]
        assert "error" in types, f"No error event in: {types}"

    def test_no_error_event_on_success(self, monkeypatch):
        """Happy path: no error event, one done event with legal engine move."""
        board = chess.Board()
        board.push_uci("e2e4")

        def _ok_move(_board, _cid):
            move = next(iter(_board.legal_moves))
            return move, True, "test-ckpt", None, False

        monkeypatch.setattr(
            "chess_trainer.webapp.server._engine_move", _ok_move
        )

        events = self._run_stream(monkeypatch, board)

        types = [e.get("type") for e in events]
        assert "error" not in types
        assert "done" in types
        done = next(e for e in events if e["type"] == "done")
        assert done["state"]["engineMove"] is not None
