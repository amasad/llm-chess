"""Arena (anything vs. anything) -- stateless stepping, retries, honesty flags.

No network, no Tinker: the engine mover is a stub and the GPT "completer" is a
scripted fake, exactly the seam ``arena.create_router`` exposes for this.
Stockfish participants use the real binary (already required by training) but
at the fastest preset, so these stay quick.
"""

from __future__ import annotations

import chess
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from chess_trainer.webapp import arena


def first_legal_engine(board: chess.Board, checkpoint_id):
    """A deterministic stand-in for the shipped-policy engine."""
    return next(iter(board.legal_moves)), True, checkpoint_id or "test-ckpt", None, False


def scripted_engine(moves: list[str]):
    seq = list(moves)

    def mover(board: chess.Board, checkpoint_id):
        return chess.Move.from_uci(seq.pop(0)), True, "test-ckpt", None, False

    return mover


def scripted_completer(replies: list[str], transcript: list[str] | None = None):
    seq = list(replies)

    def complete(model: str, prompt: str) -> str:
        if transcript is not None:
            transcript.append(prompt)
        return seq.pop(0)

    return complete


def make_client(
    completer=None, engine_move=None, claude_completer=None, openrouter_completer=None
) -> TestClient:
    app = FastAPI()
    app.include_router(
        arena.create_router(
            engine_move or first_legal_engine,
            gpt_completer=completer or scripted_completer(["e2e4"] * 500),
            claude_completer=claude_completer or scripted_completer(["e2e4"] * 500),
            openrouter_completer=openrouter_completer
            or scripted_completer(["e2e4"] * 500),
        )
    )
    return TestClient(app)


ENGINE = {"type": "engine"}
GPT = {"type": "gpt"}
CLAUDE = {"type": "claude"}
SF = {"type": "stockfish", "level": "skill-0"}


def step(client, history, white, black, **extra):
    return client.post(
        "/engine/arena/step",
        json={"history": history, "white": white, "black": black, **extra},
    )


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    """Arena refuses chat moves without credentials; tests never hit the
    network (the completers are fakes; only the gating reads the env)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AI_INTEGRATIONS_ANTHROPIC_BASE_URL", "https://gw.test/anthropic")
    monkeypatch.setenv("AI_INTEGRATIONS_ANTHROPIC_API_KEY", "test-gateway-key")
    # OpenRouter starts hermetically ABSENT, whatever the workspace has set;
    # tests that need it set their own fake env.
    monkeypatch.delenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    arena._llm_step_times.clear()  # keep the rate limiter hermetic per test
    arena._CLAUDE_TRANSCRIPTS.clear()


def test_config_reports_available_and_models():
    client = make_client()
    cfg = client.get("/engine/arena/config").json()
    assert cfg["available"] is True and cfg["gptAvailable"] is True
    assert cfg["models"] and cfg["defaultModel"] == cfg["models"][0]
    # Stockfish presets are always offered, each with an Elo estimate.
    levels = cfg["stockfishLevels"]
    assert cfg["defaultStockfishLevel"] in {l["id"] for l in levels}
    assert all("label" in l and isinstance(l["elo"], int) for l in levels)
    # The calibrated sfmix rungs (from elo_calibration.json) are in the ladder.
    ids = {l["id"] for l in levels}
    assert {"sfmix-10", "sfmix-20", "skill-0"} <= ids


def test_config_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = make_client()
    cfg = client.get("/engine/arena/config").json()
    assert cfg["available"] is False and cfg["gptAvailable"] is False
    assert "OPENAI_API_KEY" in cfg["error"]


def test_gpt_step_refused_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = make_client()
    r = step(client, [], GPT, ENGINE)  # GPT (white) is to move first
    assert r.status_code == 503


def test_engine_moves_first_when_white():
    client = make_client()
    r = step(client, [], ENGINE, GPT)
    assert r.status_code == 200
    body = r.json()
    assert body["move"]["participant"] == "engine"
    assert body["move"]["source"] == "vote"
    assert body["move"]["model"] == "test-ckpt"
    assert len(body["history"]) == 1
    assert body["status"] == "playing"
    assert body["participants"]["white"]["type"] == "engine"
    assert body["participants"]["black"]["type"] == "gpt"


def test_engine_vs_engine_uses_each_sides_checkpoint():
    client = make_client()
    white = {"type": "engine", "checkpointId": "ckpt-old"}
    black = {"type": "engine", "checkpointId": "ckpt-new"}
    r1 = step(client, [], white, black).json()
    assert r1["move"]["model"] == "ckpt-old"
    r2 = step(client, r1["history"], white, black).json()
    assert r2["move"]["model"] == "ckpt-new"


def test_gpt_legal_first_try():
    client = make_client(completer=scripted_completer(["e2e4"]))
    r = step(client, [], GPT, ENGINE)
    body = r.json()
    assert body["move"]["participant"] == "gpt"
    assert body["move"]["source"] == "model"
    assert body["move"]["attempts"] == 1
    assert body["history"] == ["e2e4"]


def test_gpt_illegal_then_corrected():
    prompts: list[str] = []
    client = make_client(completer=scripted_completer(["e2e5", "e2e4"], prompts))
    r = step(client, [], GPT, ENGINE)
    body = r.json()
    assert body["move"]["source"] == "model"
    assert body["move"]["attempts"] == 2
    assert body["history"] == ["e2e4"]
    # The retry prompt must quote the illegal attempt and list legal moves.
    assert "e2e5" in prompts[1]
    assert "e2e4" in prompts[1]


def test_gpt_exhausts_attempts_then_fallback():
    bad = ["zz9z"] * arena.ARENA_GPT_ATTEMPTS
    client = make_client(completer=scripted_completer(bad))
    r = step(client, [], GPT, ENGINE)
    body = r.json()
    assert body["move"]["participant"] == "gpt"
    assert body["move"]["source"] == "fallback"
    assert body["move"]["attempts"] == arena.ARENA_GPT_ATTEMPTS
    assert body["move"]["detail"]
    # The fallback move must still be legal (history advanced by one ply).
    assert len(body["history"]) == 1


def test_gpt_api_error_falls_back_without_crashing():
    def exploding(model, prompt):
        raise RuntimeError("boom")

    client = make_client(completer=exploding)
    r = step(client, [], GPT, ENGINE)
    body = r.json()
    assert body["move"]["source"] == "fallback"
    assert "API error" in body["move"]["detail"]


def test_stockfish_plays_legal_move():
    client = make_client()
    r = step(client, [], SF, ENGINE)
    assert r.status_code == 200
    body = r.json()
    assert body["move"]["participant"] == "stockfish"
    assert body["move"]["source"] == "model"  # Stockfish never needs a rescue
    assert body["move"]["model"] == "skill-0"
    assert len(body["history"]) == 1  # the move was legal and applied


def test_stockfish_vs_stockfish_mirror_steps():
    client = make_client()
    history: list[str] = []
    for _ in range(4):
        weak = {"type": "stockfish", "level": "sfmix-20"}
        r = step(client, history, weak, SF)
        assert r.status_code == 200
        history = r.json()["history"]
    assert len(history) == 4


def test_stockfish_unknown_level_rejected():
    client = make_client()
    r = step(client, [], {"type": "stockfish", "level": "skill-99"}, ENGINE)
    assert r.status_code == 400


def test_full_game_fools_mate_engine_wins():
    """GPT (white) walks into fool's mate; our engine (black) delivers it."""
    client = make_client(
        completer=scripted_completer(["f2f3", "g2g4"]),
        engine_move=scripted_engine(["e7e5", "d8h4"]),
    )
    history: list[str] = []
    last = None
    for _ in range(4):
        r = step(client, history, GPT, ENGINE)
        assert r.status_code == 200
        last = r.json()
        history = last["history"]
        if last["status"] != "playing":
            break
    assert last["status"] == "over"
    assert last["winner"] == "black"
    assert last["resultReason"] == "checkmate"
    assert "Engine" in last["result"] and "wins" in last["result"]


def test_move_cap_adjudicates_draw():
    opening = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3"]
    client = make_client()
    r = step(client, opening, GPT, ENGINE, maxPlies=10)
    body = r.json()
    assert body["status"] == "draw"
    assert body["resultReason"] == "move cap"

    # And a game already at the cap refuses further steps.
    r2 = step(client, body["history"], GPT, ENGINE, maxPlies=10)
    assert r2.status_code == 400


def test_invalid_history_rejected():
    client = make_client()
    r = step(client, ["e2e5"], ENGINE, GPT)
    assert r.status_code == 400


def test_legacy_contract_still_steps():
    """Pre-participant clients (engineColor/checkpointId/gptModel) keep working."""
    client = make_client()
    r = client.post("/engine/arena/step", json={"history": [], "engineColor": "white"})
    assert r.status_code == 200
    body = r.json()
    assert body["move"]["participant"] == "engine"
    r2 = client.post(
        "/engine/arena/step", json={"history": body["history"], "engineColor": "white"}
    )
    assert r2.json()["move"]["participant"] == "gpt"


def test_llm_rate_limit(monkeypatch):
    """Paid chat steps beyond the per-minute cap get a 429 instead of spending
    money, and GPT and Claude draw down the *same* budget."""
    monkeypatch.setattr(arena, "ARENA_LLM_RATE_PER_MIN", 2)
    client = make_client(completer=scripted_completer(["e2e4"] * 5))
    for _ in range(2):
        assert step(client, [], GPT, ENGINE).status_code == 200
    assert step(client, [], GPT, ENGINE).status_code == 429
    assert step(client, [], CLAUDE, ENGINE).status_code == 429  # shared budget

    # Free (non-paid) participants are not throttled by the LLM limiter.
    assert step(client, [], ENGINE, GPT).status_code == 200
    assert step(client, [], SF, GPT).status_code == 200


def test_claude_spends_the_shared_rate_budget(monkeypatch):
    """A Claude step counts against the same cap a GPT step would."""
    monkeypatch.setattr(arena, "ARENA_LLM_RATE_PER_MIN", 1)
    client = make_client()
    assert step(client, [], CLAUDE, ENGINE).status_code == 200
    assert step(client, [], GPT, ENGINE).status_code == 429


# --------------------------------------------------------------------------- #
# Improved GPT harness (task #321): chaining, starvation retry, effort gating.
# --------------------------------------------------------------------------- #
def rich_completer(replies, calls):
    """A Responses-shaped fake: records kwargs, returns GptReply objects."""
    seq = list(replies)

    def complete(model, prompt, **kwargs):
        calls.append({"model": model, "prompt": prompt, **kwargs})
        return seq.pop(0)

    return complete


@pytest.fixture()
def improved(monkeypatch):
    monkeypatch.setattr(arena, "ARENA_GPT_HARNESS", "improved")
    monkeypatch.setattr(arena, "ARENA_GPT_CHAIN", True)
    arena._CHAIN_CACHE.clear()


def test_starvation_retries_with_bigger_budget_not_an_attempt(improved):
    """Empty reply with tokens spent = starvation: budget doubles and no
    illegal-move attempt is burned."""
    calls: list[dict] = []
    starved = arena.GptReply(text="", output_tokens=1200, starved=True)
    ok = arena.GptReply(text="e2e4", response_id="r1")
    client = make_client(completer=rich_completer([starved, ok], calls))
    body = step(client, [], GPT, ENGINE).json()
    assert body["move"]["source"] == "model"
    assert body["history"] == ["e2e4"]
    # Second call got a doubled budget, and no legal-move hint (no failed try).
    assert calls[1]["max_output_tokens"] == calls[0]["max_output_tokens"] * 2
    assert "illegal" not in calls[1]["prompt"]


def test_starvation_exhausted_counts_as_illegal(improved):
    starved = arena.GptReply(text="", output_tokens=999, starved=True)
    replies = [starved] * (arena.ARENA_GPT_STARVE_RETRIES + arena.ARENA_GPT_ATTEMPTS)
    client = make_client(completer=rich_completer(replies, []))
    body = step(client, [], GPT, ENGINE).json()
    assert body["move"]["source"] == "fallback"
    assert len(body["history"]) == 1  # a legal random move was still played


def test_chain_carries_across_gpt_moves(improved):
    """GPT's second move passes the previous_response_id stored after its
    first move (with the opponent's single reply in between)."""
    calls: list[dict] = []
    completer = rich_completer(
        [arena.GptReply(text="e2e4", response_id="resp-1"),
         arena.GptReply(text="d2d4", response_id="resp-2")],
        calls,
    )
    client = make_client(completer=completer, engine_move=scripted_engine(["e7e5"]))
    r1 = step(client, [], GPT, ENGINE).json()          # GPT: e2e4
    assert calls[0]["previous_response_id"] is None
    assert r1["move"]["chained"] is False
    r2 = step(client, r1["history"], GPT, ENGINE).json()  # engine: e7e5
    r3 = step(client, r2["history"], GPT, ENGINE).json()  # GPT chains
    assert calls[1]["previous_response_id"] == "resp-1"
    assert r3["move"]["chained"] is True


def test_legacy_harness_never_chains(monkeypatch):
    monkeypatch.setattr(arena, "ARENA_GPT_HARNESS", "legacy")
    arena._CHAIN_CACHE.clear()
    calls: list[dict] = []
    completer = rich_completer(
        [arena.GptReply(text="e2e4", response_id="resp-1"),
         arena.GptReply(text="d2d4", response_id="resp-2")],
        calls,
    )
    client = make_client(completer=completer, engine_move=scripted_engine(["e7e5"]))
    r1 = step(client, [], GPT, ENGINE).json()
    r2 = step(client, r1["history"], GPT, ENGINE).json()
    step(client, r2["history"], GPT, ENGINE)
    assert calls[1]["previous_response_id"] is None
    # And legacy sends no reasoning effort.
    assert all(c["reasoning_effort"] is None for c in calls)


def test_supports_reasoning_gating():
    assert arena.supports_reasoning("o3-mini")
    assert arena.supports_reasoning("gpt-5.6-sol")
    assert not arena.supports_reasoning("gpt-5.6-luna")
    assert not arena.supports_reasoning("gpt-4.1")


def test_plain_string_completers_still_work(improved):
    """Legacy (model, prompt) -> str fakes are normalised, not broken."""
    client = make_client(completer=scripted_completer(["e2e4"]))
    body = step(client, [], GPT, ENGINE).json()
    assert body["move"]["source"] == "model"


def test_config_exposes_harness_and_measured_elo(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "GPT_ELO_PATH", str(tmp_path / "gpt_elo.json"))
    import json as _json

    (tmp_path / "gpt_elo.json").write_text(_json.dumps({
        "models": {"gpt-5.6-luna": {"improved": {
            "harness": "improved", "created": "2026-07-30",
            "elo": {"display": "1000 (95% CI 900-1100)", "elo": 1000,
                    "ci_low": 900, "ci_high": 1100},
        }}}
    }))
    cfg = make_client().get("/engine/arena/config").json()
    assert cfg["harness"] in ("improved", "legacy")
    assert cfg["gptElo"]["gpt-5.6-luna"]["elo"] == 1000


# --------------------------------------------------------------------------- #
# Claude participant (task #413): Replit AI gateway, same harness as GPT.
# --------------------------------------------------------------------------- #
def test_config_lists_claude_models():
    cfg = make_client().get("/engine/arena/config").json()
    assert cfg["claudeAvailable"] is True
    assert cfg["defaultClaudeModel"] == cfg["claudeModels"][0]
    assert "opus" in cfg["defaultClaudeModel"]  # headline matchup is Opus
    assert cfg["claudeError"] is None


def test_config_without_anthropic_credentials(monkeypatch):
    for var in ("AI_INTEGRATIONS_ANTHROPIC_BASE_URL",
                "AI_INTEGRATIONS_ANTHROPIC_API_KEY",
                "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg = make_client().get("/engine/arena/config").json()
    assert cfg["claudeAvailable"] is False
    assert "AI_INTEGRATIONS_ANTHROPIC_BASE_URL" in cfg["claudeError"]
    # GPT is unaffected by Claude's absence.
    assert cfg["gptAvailable"] is True


def test_claude_step_refused_without_credentials(monkeypatch):
    """Fail loudly rather than quietly feeding the arena random 'Claude' moves."""
    for var in ("AI_INTEGRATIONS_ANTHROPIC_BASE_URL",
                "AI_INTEGRATIONS_ANTHROPIC_API_KEY",
                "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    r = step(make_client(), [], CLAUDE, ENGINE)
    assert r.status_code == 503 and "AI_INTEGRATIONS_ANTHROPIC" in r.json()["detail"]


def test_claude_available_on_personal_key_only(monkeypatch):
    """The gateway is the point, but a personal key is the documented fallback."""
    monkeypatch.delenv("AI_INTEGRATIONS_ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("AI_INTEGRATIONS_ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert arena.claude_available() is True
    assert step(make_client(), [], CLAUDE, ENGINE).status_code == 200


def test_claude_legal_first_try():
    client = make_client(claude_completer=scripted_completer(["e2e4"]))
    body = step(client, [], CLAUDE, ENGINE).json()
    assert body["move"] == {
        **body["move"],
        "uci": "e2e4",
        "participant": "claude",
        "source": "model",
        "attempts": 1,
    }
    assert "opus" in body["move"]["model"]


def test_claude_illegal_then_corrected():
    """Same retry contract as GPT: the illegal try is quoted back with legals."""
    prompts: list[str] = []
    client = make_client(
        claude_completer=scripted_completer(["e2e5", "d2d4"], prompts)
    )
    body = step(client, [], CLAUDE, ENGINE).json()
    assert body["move"]["uci"] == "d2d4"
    assert body["move"]["source"] == "model" and body["move"]["attempts"] == 2
    assert "e2e5" in prompts[1] and "legal moves instead" in prompts[1]


def test_claude_exhausts_attempts_then_fallback():
    client = make_client(claude_completer=scripted_completer(["z9z9"] * 5))
    body = step(client, [], CLAUDE, ENGINE).json()
    assert body["move"]["source"] == "fallback"
    assert body["move"]["attempts"] == arena.ARENA_GPT_ATTEMPTS
    assert chess.Move.from_uci(body["move"]["uci"]) in chess.Board().legal_moves


def test_claude_api_error_falls_back_without_crashing():
    def boom(model, prompt, **kwargs):
        raise RuntimeError("Anthropic 500: overloaded")

    body = step(make_client(claude_completer=boom), [], CLAUDE, ENGINE).json()
    assert body["move"]["source"] == "fallback"
    assert "Anthropic 500" in body["move"]["detail"]


def test_claude_and_gpt_get_identical_prompts():
    """Fairness contract: byte-identical prompt text for the same position."""
    gpt_prompts: list[str] = []
    claude_prompts: list[str] = []
    client = make_client(
        completer=scripted_completer(["e2e4"], gpt_prompts),
        claude_completer=scripted_completer(["e2e4"], claude_prompts),
    )
    hist = ["e2e4"]  # black to move, so the chat side is the mover
    step(client, hist, ENGINE, GPT)
    step(client, hist, ENGINE, CLAUDE)
    assert gpt_prompts == claude_prompts != []


def test_claude_vs_gpt_matchup_alternates():
    client = make_client(
        completer=scripted_completer(["e7e5", "b8c6"]),
        claude_completer=scripted_completer(["e2e4", "g1f3"]),
    )
    hist: list[str] = []
    movers = []
    for _ in range(4):
        body = step(client, hist, CLAUDE, GPT).json()
        hist = body["history"]
        movers.append(body["move"]["participant"])
    assert movers == ["claude", "gpt", "claude", "gpt"]
    assert hist == ["e2e4", "e7e5", "g1f3", "b8c6"]


# --- the completer itself (network stubbed at the one HTTP seam) ------------ #
def stub_request(monkeypatch, replies):
    """Record requests and return canned Messages API payloads."""
    seen: list[dict] = []
    seq = list(replies)

    def fake(url, payload, api_key, timeout):
        seen.append({"url": url, "payload": payload, "api_key": api_key})
        nxt = seq.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(arena, "_anthropic_request", fake)
    return seen


def reply_payload(text: str, out_tokens: int = 5) -> dict:
    content = [{"type": "text", "text": text}] if text else []
    return {"content": content,
            "usage": {"input_tokens": 120, "output_tokens": out_tokens}}


def test_anthropic_completer_posts_gateway_messages_request(monkeypatch):
    seen = stub_request(monkeypatch, [reply_payload("e2e4")])
    reply = arena._anthropic_complete("claude-opus-4-7", "your move")
    assert reply.text == "e2e4" and reply.input_tokens == 120
    req = seen[0]
    assert req["url"] == "https://gw.test/anthropic/v1/messages"
    assert req["api_key"] == "test-gateway-key"
    assert req["payload"]["model"] == "claude-opus-4-7"
    assert req["payload"]["messages"] == [{"role": "user", "content": "your move"}]
    # 400-triggers on current Opus: never send sampling knobs or a thinking budget.
    assert not ({"temperature", "top_p", "top_k", "thinking"} & set(req["payload"]))
    # Thinking models must have room for far more than the ~5 chars of UCI.
    assert req["payload"]["max_tokens"] >= 8192


def test_anthropic_completer_carries_the_transcript(monkeypatch):
    """Anthropic has no previous_response_id, so carry-over = resending the
    conversation; the handle rides in the harness's response_id slot."""
    seen = stub_request(monkeypatch, [reply_payload("e2e4"), reply_payload("g1f3")])
    first = arena._anthropic_complete("claude-opus-4-7", "move 1")
    assert first.response_id
    second = arena._anthropic_complete(
        "claude-opus-4-7", "move 2", previous_response_id=first.response_id
    )
    assert seen[1]["payload"]["messages"] == [
        {"role": "user", "content": "move 1"},
        {"role": "assistant", "content": "e2e4"},
        {"role": "user", "content": "move 2"},
    ]
    assert second.response_id and second.response_id != first.response_id


def test_anthropic_transcript_is_capped(monkeypatch):
    """A long game must not re-bill an unbounded history, and the trimmed
    conversation must still start with a user turn."""
    monkeypatch.setattr(arena, "_CLAUDE_TRANSCRIPT_MSG_CAP", 4)
    stub_request(monkeypatch, [reply_payload(f"m{i}") for i in range(6)])
    handle = None
    for i in range(6):
        handle = arena._anthropic_complete(
            "claude-opus-4-7", f"move {i}", previous_response_id=handle
        ).response_id
    msgs = arena._transcript_get(handle)
    assert len(msgs) <= 5 and msgs[0]["role"] == "user"


def test_anthropic_empty_reply_is_starved_and_keeps_the_handle(monkeypatch):
    """All budget spent on hidden thinking: flag it so the shared harness
    re-asks with a bigger budget instead of burning an attempt."""
    stub_request(monkeypatch, [reply_payload("e2e4"), reply_payload("", out_tokens=8192)])
    first = arena._anthropic_complete("claude-opus-4-7", "move 1")
    starved = arena._anthropic_complete(
        "claude-opus-4-7", "move 2", previous_response_id=first.response_id
    )
    assert starved.starved is True
    assert starved.response_id == first.response_id  # no duplicate user turn


def test_anthropic_missing_credentials_raises(monkeypatch):
    for var in ("AI_INTEGRATIONS_ANTHROPIC_BASE_URL",
                "AI_INTEGRATIONS_ANTHROPIC_API_KEY",
                "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="AI_INTEGRATIONS_ANTHROPIC"):
        arena._anthropic_complete("claude-opus-4-7", "your move")


def test_claude_move_chains_across_moves(monkeypatch, improved):
    """End to end through the router: Claude's second move resends its own
    first reply (the chain cache works for the transcript handle too)."""
    seen = stub_request(monkeypatch, [reply_payload("e2e4"), reply_payload("g1f3")])
    client = make_client(
        claude_completer=arena._anthropic_complete,
        engine_move=scripted_engine(["e7e5"]),
    )
    r1 = step(client, [], CLAUDE, ENGINE).json()
    assert r1["move"]["chained"] is False
    r2 = step(client, r1["history"], CLAUDE, ENGINE).json()   # engine replies
    r3 = step(client, r2["history"], CLAUDE, ENGINE).json()   # Claude chains
    assert r3["move"]["chained"] is True
    assert seen[1]["payload"]["messages"][1] == {"role": "assistant", "content": "e2e4"}


def test_claude_full_game_over_real_http(monkeypatch):
    """Smoke the whole path end to end -- router -> _anthropic_complete ->
    urllib -> an Anthropic-shaped server -> parse -> board. Only the gateway
    itself is local: headers, URL, payload and the retry loop are the real ones.
    """
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_headers: list[dict] = []
    illegal_once = {"done": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # keep pytest output clean
            pass

        def do_POST(self):
            assert self.path == "/anthropic/v1/messages", self.path
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            body = _json.loads(self.rfile.read(int(self.headers["content-length"])))
            fen = body["messages"][-1]["content"].split("FEN: ")[-1].split("\n")[0]
            board = chess.Board(fen)
            if not illegal_once["done"]:  # exercise the retry loop once, for real
                illegal_once["done"] = True
                move = "a1a8"
            else:
                move = sorted(m.uci() for m in board.legal_moves)[-1]
            out = _json.dumps({
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": move}],
                "usage": {"input_tokens": 100, "output_tokens": 4},
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv(
            "AI_INTEGRATIONS_ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}/anthropic"
        )
        monkeypatch.setenv("AI_INTEGRATIONS_ANTHROPIC_API_KEY", "gateway-key")
        monkeypatch.setattr(arena, "ARENA_LLM_RATE_PER_MIN", 10_000)
        client = make_client(claude_completer=arena._anthropic_complete)

        hist: list[str] = []
        body = None
        for _ in range(60):
            r = step(client, hist, CLAUDE, ENGINE, maxPlies=60)
            assert r.status_code == 200, r.text
            body = r.json()
            hist = body["history"]
            if body["status"] != "playing":
                break
        assert body is not None and body["status"] != "playing"  # a finished game
        assert len(hist) > 4
    finally:
        server.shutdown()

    # The gateway saw a well-formed Anthropic request, and the one illegal
    # reply was corrected in-move rather than rescued.
    assert seen_headers[0]["x-api-key"] == "gateway-key"
    assert seen_headers[0]["anthropic-version"] == arena.ANTHROPIC_VERSION
    assert illegal_once["done"] and len(seen_headers) > len(hist) // 2


# --------------------------------------------------------------------------- #
# Claude via OpenRouter (Opus 5 / Fable 5)
# --------------------------------------------------------------------------- #

OPUS5 = {"type": "claude", "model": "anthropic/claude-opus-5"}


def test_config_lists_openrouter_models_and_availability(monkeypatch):
    # The autouse fixture sets no OpenRouter env, so it starts unavailable.
    client = make_client()
    cfg = client.get("/engine/arena/config").json()
    assert "anthropic/claude-opus-5" in cfg["openrouterClaudeModels"]
    assert "anthropic/claude-fable-5" in cfg["openrouterClaudeModels"]
    assert cfg["openrouterAvailable"] is False
    assert "OpenRouter" in cfg["openrouterError"]
    # The gateway Claudes stay independently available.
    assert cfg["claudeAvailable"] is True

    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    cfg = client.get("/engine/arena/config").json()
    assert cfg["openrouterAvailable"] is True and cfg["openrouterError"] is None


def test_openrouter_model_refused_without_credentials():
    """A provider-qualified model must 503 loudly when only the Anthropic
    gateway is configured -- never silently fall through to it."""
    client = make_client()
    r = step(client, [], OPUS5, ENGINE)
    assert r.status_code == 503
    assert "OpenRouter" in r.json()["detail"]


def test_openrouter_model_routes_to_openrouter_completer(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    used = {"openrouter": 0, "gateway": 0}

    def or_completer(model, prompt):
        used["openrouter"] += 1
        assert model == "anthropic/claude-opus-5"
        return "e2e4"

    def gw_completer(model, prompt):
        used["gateway"] += 1
        return "d2d4"

    client = make_client(claude_completer=gw_completer, openrouter_completer=or_completer)
    r = step(client, [], OPUS5, ENGINE)
    assert r.status_code == 200 and r.json()["move"]["uci"] == "e2e4"
    assert r.json()["move"]["model"] == "anthropic/claude-opus-5"
    # A bare id still routes to the Anthropic gateway.
    r2 = step(client, [], {"type": "claude", "model": "claude-opus-4-7"}, ENGINE)
    assert r2.status_code == 200 and r2.json()["move"]["uci"] == "d2d4"
    assert used == {"openrouter": 1, "gateway": 1}


def test_openrouter_spends_the_shared_rate_budget(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    monkeypatch.setattr(arena, "ARENA_LLM_RATE_PER_MIN", 2)
    client = make_client()
    assert step(client, [], GPT, ENGINE).status_code == 200
    assert step(client, [], OPUS5, ENGINE).status_code == 200
    assert step(client, [], OPUS5, ENGINE).status_code == 429


def _openrouter_reply(text, prompt_toks=100, completion_toks=4):
    return {
        "id": "gen-1",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": prompt_toks, "completion_tokens": completion_toks},
    }


def test_openrouter_completer_posts_chat_completions_request(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    seen = {}

    def fake_request(url, payload, api_key, timeout):
        seen.update(url=url, payload=payload, api_key=api_key)
        return _openrouter_reply("e2e4")

    monkeypatch.setattr(arena, "_openrouter_request", fake_request)
    reply = arena._openrouter_complete("anthropic/claude-opus-5", "FEN: x\nreply in UCI")
    assert seen["url"] == "https://gw.test/openrouter/chat/completions"
    assert seen["api_key"] == "or-key"
    assert seen["payload"]["model"] == "anthropic/claude-opus-5"
    assert seen["payload"]["messages"] == [
        {"role": "user", "content": "FEN: x\nreply in UCI"}
    ]
    assert seen["payload"]["max_tokens"] == arena.ARENA_CLAUDE_MAX_OUTPUT_TOKENS
    # Nothing else: no temperature/top_p, no reasoning knobs.
    assert set(seen["payload"]) == {"model", "max_tokens", "messages"}
    assert reply.text == "e2e4" and reply.response_id


def test_openrouter_completer_carries_the_transcript(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    calls = []

    def fake_request(url, payload, api_key, timeout):
        calls.append(payload)
        return _openrouter_reply(f"move-{len(calls)}")

    monkeypatch.setattr(arena, "_openrouter_request", fake_request)
    r1 = arena._openrouter_complete("anthropic/claude-opus-5", "p1")
    r2 = arena._openrouter_complete(
        "anthropic/claude-opus-5", "p2", previous_response_id=r1.response_id
    )
    assert calls[1] == {
        "model": "anthropic/claude-opus-5",
        "max_tokens": arena.ARENA_CLAUDE_MAX_OUTPUT_TOKENS,
        "messages": [
            {"role": "user", "content": "p1"},
            {"role": "assistant", "content": "move-1"},
            {"role": "user", "content": "p2"},
        ],
    }
    assert r2.response_id != r1.response_id


def test_openrouter_empty_reply_is_starved_and_keeps_the_handle(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    monkeypatch.setattr(
        arena,
        "_openrouter_request",
        lambda *a, **k: _openrouter_reply("", completion_toks=4096),
    )
    prev = arena._transcript_put([{"role": "user", "content": "p0"},
                                  {"role": "assistant", "content": "m0"}])
    reply = arena._openrouter_complete(
        "anthropic/claude-opus-5", "p1", previous_response_id=prev
    )
    assert reply.starved is True and reply.text == ""
    assert reply.response_id == prev  # retry re-asks from the same thread


def test_openrouter_missing_credentials_raises():
    with pytest.raises(RuntimeError, match="OpenRouter"):
        arena._openrouter_complete("anthropic/claude-opus-5", "p")


def test_openrouter_personal_key_precedence(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "personal")
    assert arena.openrouter_available() is True
    base, key, source = arena._openrouter_credentials()
    assert base == "https://openrouter.ai/api/v1" and source == "openrouter-api-key"
    assert arena._openrouter_chat_url(base) == "https://openrouter.ai/api/v1/chat/completions"


def test_openrouter_reasoning_effort_maps_to_reasoning_param(monkeypatch):
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "https://gw.test/openrouter")
    monkeypatch.setenv("AI_INTEGRATIONS_OPENROUTER_API_KEY", "or-key")
    seen = {}

    def fake_request(url, payload, api_key, timeout):
        seen.update(payload=payload)
        return _openrouter_reply("e2e4")

    monkeypatch.setattr(arena, "_openrouter_request", fake_request)
    arena._openrouter_complete(
        "anthropic/claude-opus-5", "p", reasoning_effort="high"
    )
    assert seen["payload"]["reasoning"] == {"effort": "high"}


def test_claude_harness_effort_by_provider():
    """OpenRouter Claudes get the GPT default effort; gateway Claudes never
    send one (the Messages API has no such knob)."""
    assert arena.claude_harness_config(openrouter=True).reasoning_effort == (
        arena.GptHarnessConfig.from_env().reasoning_effort
    )
    assert arena.claude_harness_config(openrouter=True).reasoning_effort is not None
    assert arena.claude_harness_config("high", openrouter=True).reasoning_effort == "high"
    assert arena.claude_harness_config().reasoning_effort is None
    assert arena.claude_harness_config("high").reasoning_effort is None
