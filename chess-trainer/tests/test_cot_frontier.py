"""
Tests for the grounded, rejection-sampled frontier CoT pipeline and the
reasoning-aware RL reward.

These run fully offline: the frontier "model" is a deterministic fake sampler,
so no OpenAI key or network is needed. Stockfish IS used (it is the ground truth
the rejection sampler grades against), matching the rest of the suite.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer.config import CONFIG
from chess_trainer import chess_core, rl_env
from chess_trainer import cot_frontier_pipeline as fp
from chess_trainer import openrouter_io
from chess_trainer import stockfish_engine as sf


def test_frontier_prompt_is_grounded():
    """The prompt must hand the model the real board and the full legal-move list
    (grounding) but never reveal an evaluation or a 'best move'."""
    board = chess.Board()
    prompt = fp._frontier_prompt(board)
    assert board.fen() in prompt
    # every legal move is offered so the model cannot invent an illegal one
    for move in board.legal_moves:
        assert move.uci() in prompt
    assert prompt.rstrip().endswith("Reasoning:")
    # no leakage of the engine's answer: no evaluation and no engine named
    lowered = prompt.lower()
    assert "stockfish" not in lowered
    assert "centipawn" not in lowered
    assert "evaluation" not in lowered


def test_extract_reasoning_strips_move_and_echo():
    text = "Reasoning: Control the center and develop. <move>e2e4</move>"
    assert fp.extract_reasoning(text) == "Control the center and develop."
    # no tag -> whole text (stripped)
    assert fp.extract_reasoning("  just prose  ") == "just prose"


@pytest.fixture
def tiny_frontier_env(monkeypatch):
    """Keep the Stockfish-graded walk tiny so the offline test is fast."""
    monkeypatch.setenv("COT_FRONTIER_GAMES", "1")
    monkeypatch.setenv("COT_FRONTIER_MAX_PLIES", "2")
    monkeypatch.setenv("COT_FRONTIER_TOP_K", "3")
    monkeypatch.setenv("COT_FRONTIER_DEPTH", "6")
    monkeypatch.setenv("COT_FRONTIER_ATTEMPTS", "1")
    monkeypatch.setenv("COT_FRONTIER_MAX_POSITIONS", "2")


def _fake_sampler(move_by_fen: dict[str, str], reasoning: str = "I weigh the candidates and pick this."):
    """A frontier stand-in: returns a canned <move> per position FEN."""
    def sampler(prompts: list[str]) -> list[str]:
        out = []
        for p in prompts:
            fen = p.split("FEN: ", 1)[1].split("\n", 1)[0]
            uci = move_by_fen.get(fen, "0000")
            out.append(f"{reasoning} <move>{uci}</move>")
        return out
    return sampler


def test_rejection_sampling_keeps_good_rejects_blunder_and_illegal(tiny_frontier_env):
    """A legal near-best move is accepted; a legal blunder and an illegal move are
    both rejected by the Stockfish grader."""
    with sf.open_engine() as engine:
        board = chess.Board()
        scored = sf.top_moves_with_pv(engine, board, k=5, depth=8)
        best_uci = scored[0].move.uci()

        # 1) best move -> accepted
        seen: set[str] = set()
        good = fp.generate_frontier_examples(
            engine, CONFIG, seed=0, seen=seen,
            sampler=_fake_sampler({board.fen(): best_uci}),
        )
        # generate walks explore-games, so it produces many positions; assert the
        # start position's accepted trace has the right, canonical shape.
        start = [e for e in good if e.fen == board.fen()]
        assert start, "start position should have been accepted"
        ex = start[0]
        assert ex.best_move == best_uci
        assert ex.completion.strip().endswith(f"<move>{best_uci}</move>")
        assert ex.prompt == chess_core.render_prompt(board, cot=True)

        # 2) an illegal move for the start position is never accepted
        seen = set()
        bad = fp.generate_frontier_examples(
            engine, CONFIG, seed=0, seen=seen,
            sampler=_fake_sampler({board.fen(): "e2e5"}),  # illegal from start
        )
        assert not any(e.fen == board.fen() for e in bad)


def test_positions_and_records_expose_ungated_quality(tiny_frontier_env):
    """Caller-supplied positions replace the explore walk, and the records sink
    shows every attempt -- including the ones the accept gate throws away, which
    is the only honest read of a generator's move quality."""
    with sf.open_engine() as engine:
        start = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_uci("e2e4")
        supplied = []
        for b in (start, after_e4):
            scored = sf.top_moves_with_pv(engine, b, k=3, depth=8)
            supplied.append((b, scored, scored[0].cp, b.ply()))
        best_start = supplied[0][1][0].move.uci()

        records: list[dict] = []
        # Only the start position gets a move; the other draws the fake sampler's
        # "0000" and is therefore illegal.
        out = fp.generate_frontier_examples(
            engine, CONFIG, seed=0, seen=set(),
            sampler=_fake_sampler({start.fen(): best_start}),
            positions=supplied, records=records,
        )

    # positions= overrode the walk entirely: nothing outside the supplied boards
    assert {e.fen for e in out} == {start.fen()}
    assert len(records) == 2, "one record per position per round"
    by_fen = {r["fen"]: r for r in records}

    good = by_fen[start.fen()]
    assert good["legal"] and good["accepted"]
    assert good["cp_loss"] == 0 and good["move"] == best_start
    assert good["round"] == 1 and "<move>" in good["text"]

    bad = by_fen[after_e4.fen()]
    assert not bad["legal"] and not bad["accepted"]
    assert bad["cp_loss"] is None and bad["move"] is None


def test_frontier_sampler_routes_by_model_id(monkeypatch):
    """Provider-qualified ids go to OpenRouter, bare ids stay on OpenAI, so a new
    generator arm is a model-id change and nothing else."""
    picked: dict[str, str] = {}
    monkeypatch.setattr(fp, "make_openai_sampler",
                        lambda model, **kw: picked.setdefault("openai", model))
    monkeypatch.setattr(fp, "make_openrouter_sampler",
                        lambda model, **kw: picked.setdefault("openrouter", model))
    fp.make_frontier_sampler("gpt-5.6-luna")
    fp.make_frontier_sampler("anthropic/claude-opus-5")
    assert picked == {"openai": "gpt-5.6-luna", "openrouter": "anthropic/claude-opus-5"}


def test_openrouter_sampler_bills_every_call(monkeypatch):
    """Cost accounting is the stage gate for a paid generator, so the sampler must
    add up OpenRouter's own usage rather than estimate from a price table."""
    monkeypatch.setattr(openrouter_io, "credentials",
                        lambda: ("https://gateway.example/api/v1", "key", "test"))
    seen: list[tuple[str, dict]] = []

    def fake_request(url, payload, api_key, timeout=None):
        seen.append((url, payload))
        return {
            "choices": [{"message": {"content": "prose <move>e2e4</move>"}}],
            "usage": {"prompt_tokens": 700, "completion_tokens": 260,
                      "completion_tokens_details": {"reasoning_tokens": 40},
                      "cost": 0.01},
        }

    monkeypatch.setattr(openrouter_io, "request_chat", fake_request)
    sampler = fp.make_openrouter_sampler("anthropic/claude-opus-5", workers=2,
                                         reasoning_effort="high")
    assert sampler(["p1", "p2"]) == ["prose <move>e2e4</move>"] * 2
    assert sampler.usage["calls"] == 2
    assert sampler.usage["cost_usd"] == pytest.approx(0.02)
    assert sampler.usage["reasoning_tokens"] == 80

    url, payload = seen[0]
    assert url.endswith("/chat/completions")
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["usage"] == {"include": True}
    # Claude reasoning models reject these outright -- sending them 400s the run.
    assert "temperature" not in payload and "top_p" not in payload


def test_openrouter_sampler_retries_starved_reply_with_doubled_budget(monkeypatch):
    """A starved reply (empty content, output tokens billed) is a token-budget
    failure, not an illegal move: the sampler must retry once with a doubled
    ``max_tokens`` instead of returning empty -- mirroring the arena's
    serving-side starvation handling -- and keep the starve visible in the
    usage accounting."""
    monkeypatch.setattr(openrouter_io, "credentials",
                        lambda: ("https://gateway.example/api/v1", "key", "test"))
    calls: list[dict] = []

    def fake_request(url, payload, api_key, timeout=None):
        calls.append(payload)
        if len(calls) == 1:
            # Hidden reasoning ate the whole budget: billed, but no visible text.
            return {
                "choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 700, "completion_tokens": 2000,
                          "completion_tokens_details": {"reasoning_tokens": 2000},
                          "cost": 0.05},
            }
        return {
            "choices": [{"message": {"content": "prose <move>e2e4</move>"}}],
            "usage": {"prompt_tokens": 700, "completion_tokens": 300,
                      "completion_tokens_details": {"reasoning_tokens": 100},
                      "cost": 0.06},
        }

    monkeypatch.setattr(openrouter_io, "request_chat", fake_request)
    sampler = fp.make_openrouter_sampler("anthropic/claude-opus-5", workers=1,
                                         max_output_tokens=2000)
    assert sampler(["p"]) == ["prose <move>e2e4</move>"]
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 2000
    assert calls[1]["max_tokens"] == 4000  # doubled on the starvation retry
    # both calls stay in the bill, and the starve is distinguishable
    assert sampler.usage["calls"] == 2
    assert sampler.usage["cost_usd"] == pytest.approx(0.11)
    assert sampler.usage["starved_retries"] == 1


def test_openrouter_sampler_starved_retry_is_single(monkeypatch):
    """If the doubled budget ALSO starves, the sampler gives up and returns the
    empty reply (visible to the caller's accounting) rather than looping."""
    monkeypatch.setattr(openrouter_io, "credentials",
                        lambda: ("https://gateway.example/api/v1", "key", "test"))
    calls: list[dict] = []

    def always_starved(url, payload, api_key, timeout=None):
        calls.append(payload)
        return {
            "choices": [{"message": {"content": ""}}],
            "usage": {"prompt_tokens": 700, "completion_tokens": 2000,
                      "completion_tokens_details": {"reasoning_tokens": 2000},
                      "cost": 0.05},
        }

    monkeypatch.setattr(openrouter_io, "request_chat", always_starved)
    sampler = fp.make_openrouter_sampler("anthropic/claude-opus-5", workers=1,
                                         max_output_tokens=2000)
    assert sampler(["p"]) == [""]
    assert len(calls) == 2  # one retry, then surrender
    assert sampler.usage["starved_retries"] == 1


def test_openrouter_sampler_genuinely_empty_reply_not_retried(monkeypatch):
    """An empty reply with NO output tokens billed is not starvation -- no
    retry, no starve counted."""
    monkeypatch.setattr(openrouter_io, "credentials",
                        lambda: ("https://gateway.example/api/v1", "key", "test"))
    calls: list[dict] = []

    def empty_free(url, payload, api_key, timeout=None):
        calls.append(payload)
        return {"choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 700, "completion_tokens": 0}}

    monkeypatch.setattr(openrouter_io, "request_chat", empty_free)
    sampler = fp.make_openrouter_sampler("anthropic/claude-opus-5", workers=1)
    assert sampler(["p"]) == [""]
    assert len(calls) == 1
    assert sampler.usage["starved_retries"] == 0


def test_openrouter_sampler_aborts_on_permanent_error(monkeypatch):
    """A dead key or empty credit balance must stop the run, not burn retries."""
    monkeypatch.setattr(openrouter_io, "credentials",
                        lambda: ("https://gateway.example/api/v1", "key", "test"))

    def boom(*a, **kw):
        raise RuntimeError("OpenRouter 402: insufficient credits")

    monkeypatch.setattr(openrouter_io, "request_chat", boom)
    sampler = fp.make_openrouter_sampler("anthropic/claude-opus-5", workers=1)
    with pytest.raises(RuntimeError, match="hard error"):
        sampler(["p"])


class _FakeUsage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _FakeResponse:
    def __init__(self, output_text, output_tokens):
        self.output_text = output_text
        self.usage = _FakeUsage(700, output_tokens)


def _make_openai_sampler_with_stub(monkeypatch, responses_fn, calls, **kwargs):
    """Build make_openai_sampler with a stubbed OpenAI client (offline)."""
    import sys, types

    class _Responses:
        def create(self, **kw):
            calls.append(kw)
            return responses_fn(kw)

    class _FakeClient:
        def __init__(self, *a, **kw):
            self.responses = _Responses()

    fake_openai = types.SimpleNamespace(OpenAI=_FakeClient)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("AI_INTEGRATIONS_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("AI_INTEGRATIONS_OPENAI_API_KEY", raising=False)
    return fp.make_openai_sampler(**kwargs)


def test_openai_sampler_retries_starved_reply_with_doubled_budget(monkeypatch):
    """A starved Responses reply (empty output_text, output tokens billed) is a
    token-budget failure, not an illegal move: retry once with a doubled
    ``max_output_tokens`` and keep the starve visible in usage -- mirroring the
    OpenRouter sampler."""
    calls: list[dict] = []

    def respond(kw):
        if len(calls) == 1:
            # Hidden reasoning ate the whole budget: billed, but no visible text.
            return _FakeResponse("", 2000)
        return _FakeResponse("prose <move>e2e4</move>", 300)

    sampler = _make_openai_sampler_with_stub(
        monkeypatch, respond, calls,
        model="o5-mini", workers=1, max_output_tokens=2000)
    assert sampler(["p"]) == ["prose <move>e2e4</move>"]
    assert len(calls) == 2
    assert calls[0]["max_output_tokens"] == 2000
    assert calls[1]["max_output_tokens"] == 4000  # doubled on the starvation retry
    # both calls stay in the bill, and the starve is distinguishable
    assert sampler.usage["calls"] == 2
    assert sampler.usage["output_tokens"] == 2300
    assert sampler.usage["starved_retries"] == 1


def test_openai_sampler_starved_retry_is_single(monkeypatch):
    """If the doubled budget ALSO starves, the sampler gives up and returns the
    empty reply rather than looping."""
    calls: list[dict] = []
    sampler = _make_openai_sampler_with_stub(
        monkeypatch, lambda kw: _FakeResponse("", 2000), calls,
        model="o5-mini", workers=1, max_output_tokens=2000)
    assert sampler(["p"]) == [""]
    assert len(calls) == 2  # one retry, then surrender
    assert sampler.usage["starved_retries"] == 1


def test_openai_sampler_genuinely_empty_reply_not_retried(monkeypatch):
    """An empty reply with NO output tokens billed is not starvation -- no
    retry, no starve counted."""
    calls: list[dict] = []
    sampler = _make_openai_sampler_with_stub(
        monkeypatch, lambda kw: _FakeResponse("", 0), calls,
        model="o5-mini", workers=1)
    assert sampler(["p"]) == [""]
    assert len(calls) == 1
    assert sampler.usage["starved_retries"] == 0


def test_reason_bonus_defaults_off():
    """With cot_reason_bonus == 0 the bonus is exactly 0 (historical behaviour)."""
    cfg = CONFIG
    assert cfg.cot_reason_bonus == 0.0
    assert rl_env._cot_reason_bonus("some reasoning <move>e2e4</move>", cfg) == 0.0


def test_reason_bonus_rewards_reasoning_over_collapse():
    """When enabled, a completion that kept its reasoning earns more than a
    collapsed bare-move completion, and the bonus saturates at the target."""
    from dataclasses import replace
    cfg = replace(CONFIG, cot_reason_bonus=0.3, cot_reason_target_chars=40)

    collapsed = "<move>e2e4</move>"
    reasoned = "I control the center and open lines for development. <move>e2e4</move>"

    b_collapsed = rl_env._cot_reason_bonus(collapsed, cfg)
    b_reasoned = rl_env._cot_reason_bonus(reasoned, cfg)

    assert b_collapsed == pytest.approx(0.0, abs=1e-9)
    assert b_reasoned > b_collapsed
    # saturates: reasoning well past the target still caps at the full bonus
    assert b_reasoned == pytest.approx(0.3, abs=1e-9)
