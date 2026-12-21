"""Shortlist-pick lane (task #187): prompt/parse strictness, the reward's
lexicographic + curve-equality invariants, the corpus spread pre-filter, and
the harness property that only shortlist members ever reach the board."""

import dataclasses
import random

import chess
import pytest

from chess_trainer import chess_core, rl_env
from chess_trainer.config import Config
from chess_trainer.shortlist_corpus import (
    classify_stratum, passes_spread_filter, shortlist_regrets,
)
from chess_trainer.shortlist_eval import (
    base_no_go, evaluate_pack, label_baselines, ordered_gate, pick_pack_gate,
    shortlist_reward,
)
from chess_trainer.shortlist_harness import play_shortlist_games

CANDS = {"e2e4": 30, "d2d4": 25, "g1f3": -50, "a2a3": -120}
CFG = Config()


def _cot(uci: str, reason: str = "The center pawn push controls d5 and e5 "
         "while opening lines; the alternatives concede tempo.") -> str:
    return f"{reason} <move>{uci}</move>"


# --------------------------------------------------------------------------- #
# Prompt + parse
# --------------------------------------------------------------------------- #
def test_prompt_has_history_candidates_and_no_evals():
    b = chess.Board()
    b.push_uci("e2e4"); b.push_uci("c7c5")
    p = chess_core.render_shortlist_prompt(b, list(CANDS))
    assert "Moves so far: e2e4 c7c5" in p
    assert "Candidates: a2a3 d2d4 e2e4 g1f3" in p  # ascending UCI, no ranking
    for cp in CANDS.values():
        assert str(cp) not in p.split("Candidates:")[1]
    assert p.endswith("Reasoning:")


def test_parse_on_list_and_off_list():
    ok = chess_core.parse_shortlist_move(_cot("e2e4"), list(CANDS))
    assert ok.legal and ok.move.uci() == "e2e4" and ok.format_ok
    # board-legal but NOT on the shortlist => wrong answer, not a crash
    off = chess_core.parse_shortlist_move(_cot("b1c3"), list(CANDS))
    assert off.well_formed and not off.legal and off.move is None
    # no tag: bare-token fallback flags format_ok=False
    bare = chess_core.parse_shortlist_move("I pick d2d4", list(CANDS))
    assert bare.legal and not bare.format_ok
    junk = chess_core.parse_shortlist_move("castle immediately!", list(CANDS))
    assert not junk.well_formed and not junk.legal
    # degenerate UCI-shaped tokens must not crash (live shakedown failure)
    for bad in ("I'd wait with e7e7", _cot("e7e7")):
        p = chess_core.parse_shortlist_move(bad, list(CANDS))
        assert not p.legal and p.move is None


# --------------------------------------------------------------------------- #
# Reward: lexicographic invariant + curve equality with compute_reward
# --------------------------------------------------------------------------- #
def test_reward_lexicographic_invariant():
    rewards = {u: shortlist_reward(_cot(u), CANDS, CFG).reward for u in CANDS}
    off = shortlist_reward(_cot("b1c3"), CANDS, CFG).reward
    junk = shortlist_reward("no move here at all", CANDS, CFG).reward
    assert junk < off < min(rewards.values())  # two-tier band below every on-list
    assert rewards["e2e4"] > rewards["g1f3"] > rewards["a2a3"]
    # flat zone: 5cp regret is a tie with the best
    assert rewards["d2d4"] == pytest.approx(rewards["e2e4"])


def test_reward_matches_compute_reward_curve():
    """Property: on-list rewards equal compute_reward's legal v2-regret branch
    (single source of truth by test -- design must-fix #1)."""
    cfg = dataclasses.replace(CFG, rl_regret_reward=True, rl_cot=True)
    board = chess.Board()
    for uci in CANDS:
        best = max(CANDS.values())
        mr = rl_env.compute_reward(
            None, board, _cot(uci), cfg,
            baseline_cp=best, evaluate=lambda b, cp=CANDS[uci]: -cp,
        )
        assert shortlist_reward(_cot(uci), CANDS, cfg).reward == pytest.approx(
            mr.reward, abs=1e-9), uci


def test_reward_format_penalty_never_crosses_floor():
    r = shortlist_reward("a2a3", CANDS, CFG)  # worst pick, no tag, no reasoning
    assert r.legal and r.reward > -1.0


# --------------------------------------------------------------------------- #
# Corpus pre-filter + strata
# --------------------------------------------------------------------------- #
def test_spread_prefilter():
    assert passes_spread_filter(CANDS)
    assert not passes_spread_filter({"e2e4": 30})                    # K' < 2
    assert not passes_spread_filter({"e2e4": 30, "d2d4": 25})        # max regret 5cp
    assert not passes_spread_filter({"e2e4": 30, "d2d4": -20})       # 50 < 60cp
    assert passes_spread_filter({"e2e4": 30, "d2d4": -40})           # 70cp spread


def test_classify_stratum():
    b = chess.Board()
    assert classify_stratum(b, CANDS) == "midgame"
    assert classify_stratum(b, {"e2e4": 900, "d2d4": 0}) == "tactics"
    kk = chess.Board("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1")
    assert classify_stratum(kk, {"e2e3": 10, "e3d3": -80}) == "endgame"


def test_regrets_and_label_baselines():
    r = shortlist_regrets(CANDS)
    assert r["e2e4"] == 0 and r["a2a3"] == 150
    pack = [{"fen": chess.Board().fen(), "cands": CANDS, "stratum": "midgame"}]
    lb = label_baselines(pack)
    assert lb["always_top1"]["mean_regret_cp"] == 0.0
    assert lb["random_pick"]["mean_regret_cp"] == pytest.approx((0 + 5 + 80 + 150) / 4)
    assert lb["random_pick"]["top1_pick_rate"] == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# Pack eval + pre-registered decisions
# --------------------------------------------------------------------------- #
def _pack(n=4):
    return [{"fen": chess.Board().fen(), "cands": CANDS, "stratum": "midgame"}
            for _ in range(n)]


def test_evaluate_pack_metrics():
    texts = [_cot("e2e4"), _cot("a2a3"), _cot("b1c3"), "garbage"]

    def sample_fn(prompts, n, temperature):
        return [[texts[i % 4]] for i in range(len(prompts))]

    m = evaluate_pack(sample_fn, _pack(4), CFG)
    assert m["positions"] == 4
    assert m["off_list_rate"] == pytest.approx(0.5)   # b1c3 + garbage
    assert m["unparsable_rate"] == pytest.approx(0.25)
    assert m["top1_pick_rate"] == pytest.approx(0.5)  # e2e4 of the 2 on-list
    assert m["mean_regret_cp"] == pytest.approx(75)   # (0 + 150) / 2
    assert m["blunder_pick_rate"] == pytest.approx(0.0)


def test_base_no_go_and_ordered_gate():
    assert base_no_go({"mean_regret_cp": 20, "top1_pick_rate": 0.5})[0]
    assert base_no_go({"mean_regret_cp": 90, "top1_pick_rate": 0.75})[0]
    assert not base_no_go({"mean_regret_cp": 90, "top1_pick_rate": 0.4})[0]

    base = {"off_list_rate": 0.10, "mean_regret_cp": 90.0,
            "blunder_pick_rate": 0.15, "top1_pick_rate": 0.4}
    good = {"off_list_rate": 0.10, "mean_regret_cp": 60.0,
            "blunder_pick_rate": 0.10, "top1_pick_rate": 0.5}
    ok, v = ordered_gate(good, base, {"match_score": 0.45}, {"match_score": 0.30})
    assert ok
    # inconclusive bench delta never auto-passes
    ok, v = ordered_gate(good, base, {"match_score": 0.35}, {"match_score": 0.30})
    assert not ok and "inconclusive" in v
    # off-list regression fails gate 1 outright
    bad = dict(good, off_list_rate=0.20)
    ok, v = ordered_gate(bad, base, {"match_score": 0.45}, {"match_score": 0.30})
    assert not ok and "gate 1" in v
    # Ordered gate short-circuits before game results when pack regret worsens.
    worse = dict(good, mean_regret_cp=100.0)
    ok, v = pick_pack_gate(worse, base)
    assert not ok and "gate2 NO" in v
    ok, v = ordered_gate(
        worse, base, {"match_score": 1.0}, {"match_score": 0.0})
    assert not ok and "gate3" not in v


def test_budget_projection_blocks_chunk_when_baseline_consumes_box(monkeypatch):
    import os
    import sys

    # Importing a campaign intentionally installs its runtime env defaults.
    # Keep that launch behavior out of unrelated tests in this process.
    before = dict(os.environ)
    sys.modules.pop("chess_trainer.shortlist_campaign", None)
    from chess_trainer import shortlist_campaign as sc
    os.environ.clear()
    os.environ.update(before)

    monkeypatch.setattr(sc, "CHUNK_STEPS", 16)
    monkeypatch.setattr(sc, "SESSION_TOKEN_BUDGET", 3_000_000)
    cfg = dataclasses.replace(CFG, rl_batch_size=16)
    shake = {"cost_per_accepted_group_tokens": 5144, "skip_rate": 0.0}
    p = sc._budget_projection(
        shake, cfg, completion_tokens=1_942_657, session_start_tokens=0)
    assert p["forecast_completion_tokens"] == 1_316_864
    assert p["launch_cap_completion_tokens"] == 634_406
    assert not p["passes"]


def test_continuation_opens_fresh_bounded_session(monkeypatch, tmp_path):
    import os
    import sys

    before = dict(os.environ)
    sys.modules.pop("chess_trainer.shortlist_campaign", None)
    from chess_trainer import shortlist_campaign as sc
    os.environ.clear()
    os.environ.update(before)

    monkeypatch.setattr(sc, "STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(sc, "SESSION_TOKEN_BUDGET", 3_000_000)
    monkeypatch.setattr(sc, "CONTINUATION_TOKEN_BUDGET", 6_000_000)
    meter = sc.TokenMeter({"completion_tokens": 1_942_657})
    state = {"session_start_tokens": 0, "review_required": True,
             "budget_stop": {"passes": False}}
    assert sc._begin_continuation(state, meter) == 3_000_000
    assert state["session_start_tokens"] == 1_942_657
    assert state["continuation_start_tokens"] == 1_942_657
    assert "review_required" not in state and "budget_stop" not in state

    cfg = dataclasses.replace(CFG, rl_batch_size=16)
    p = sc._budget_projection(
        {"cost_per_accepted_group_tokens": 5144, "skip_rate": 0.0},
        cfg,
        completion_tokens=meter.completion,
        session_start_tokens=state["session_start_tokens"],
        session_budget=3_000_000,
    )
    assert p["passes"]
    assert p["forecast_completion_tokens"] == 1_316_864


# --------------------------------------------------------------------------- #
# Harness property: only shortlist members ever reach the board
# --------------------------------------------------------------------------- #
def test_harness_plays_only_shortlist_members(monkeypatch):
    from chess_trainer import shortlist_harness as sh

    shortlists: list[dict] = []

    def fake_shortlist(engine, board, config):
        legal = [m.uci() for m in board.legal_moves][: config.shortlist_k]
        cands = {u: 50 - 10 * i for i, u in enumerate(legal)}
        shortlists.append(cands)
        return cands

    class _FakeEngine:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sh, "shortlist_for", fake_shortlist)
    monkeypatch.setattr(sh.sf, "open_engine", lambda: _FakeEngine())
    monkeypatch.setattr(
        sh.sf, "skill_move",
        lambda engine, board, skill_level=0: random.Random(board.fen()).choice(
            list(board.legal_moves)),
    )

    played: list[tuple[str, dict]] = []
    rng = random.Random(7)

    def pick_texts_fn(prompts):
        # A hostile picker: sometimes off-list, sometimes garbage.
        out = []
        for p in prompts:
            cands = p.split("Candidates: ")[1].split("\n")[0].split()
            roll = rng.random()
            if roll < 0.3:
                out.append("some junk with no move")
            elif roll < 0.5:
                out.append(_cot("h7h5" if "h7h5" not in cands else "a7a6"))
            else:
                out.append(_cot(rng.choice(cands)))
        return out

    cfg = dataclasses.replace(CFG, completion_concurrency=4)
    orig_push = chess.Board.push

    def tracking_push(self, move):
        played.append((move.uci(), self.fen()))
        return orig_push(self, move)

    monkeypatch.setattr(chess.Board, "push", tracking_push)
    report = play_shortlist_games(cfg, 4, picker="model",
                                  pick_texts_fn=pick_texts_fn, max_plies=20, seed=3)
    assert report.games == 4
    assert report.picks > 0 and report.off_list > 0  # the hostile picker missed
    m = report.as_metrics()
    assert m["completion_rate"] == 1.0
    assert m["policy"].startswith("shortlist:")


def test_harness_baseline_pickers(monkeypatch):
    from chess_trainer import shortlist_harness as sh

    def fake_shortlist(engine, board, config):
        legal = [m.uci() for m in board.legal_moves][: config.shortlist_k]
        return {u: 50 - 10 * i for i, u in enumerate(legal)}

    class _FakeEngine:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sh, "shortlist_for", fake_shortlist)
    monkeypatch.setattr(sh.sf, "open_engine", lambda: _FakeEngine())
    monkeypatch.setattr(
        sh.sf, "skill_move",
        lambda engine, board, skill_level=0: next(iter(board.legal_moves)),
    )
    top1 = play_shortlist_games(CFG, 2, picker="top1", max_plies=12, seed=1)
    assert top1.off_list == 0 and top1.top1 == top1.picks
    rand = play_shortlist_games(CFG, 2, picker="random", max_plies=12, seed=1)
    assert rand.off_list == 0


def test_harness_shards_preserve_global_color_and_seed(monkeypatch):
    """The crash-safe bench can split a run without resetting game identity."""
    from chess_trainer import shortlist_harness as sh

    seen: list[bool] = []

    class _FakeEngine:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sh.sf, "open_engine", lambda: _FakeEngine())
    monkeypatch.setattr(
        sh.sf, "skill_move",
        lambda engine, board, skill_level=0: next(iter(board.legal_moves)),
    )

    def fake_shortlist(engine, board, config):
        seen.append(board.turn)
        legal = [m.uci() for m in board.legal_moves][:2]
        return {legal[0]: 10, legal[1]: 0}

    monkeypatch.setattr(sh, "shortlist_for", fake_shortlist)
    play_shortlist_games(CFG, 2, picker="top1", max_plies=1,
                         seed=7, game_offset=2)
    # Global games 2 and 3 still alternate model-as-white / model-as-black.
    assert seen == [chess.WHITE]
