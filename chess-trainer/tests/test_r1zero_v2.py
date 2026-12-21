"""R1-Zero v2 regret reward + two-stage advantage tests.

The load-bearing guarantee (design doc section 2, property 7 of task #172):
NO combination of reward, CoT penalties, entropy bonus and advantage
computation may rank any illegal/unparsable candidate above any legal one
within a group -- asserted on the FINAL post-centering advantages.
"""

from __future__ import annotations

import dataclasses
import random

import chess
import pytest

from chess_trainer.config import Config
from chess_trainer import rl_env
from chess_trainer.rl_train import regret_group_advantages


def _cfg(**kw) -> Config:
    cfg = Config()
    defaults = dict(rl_regret_reward=True, rl_cot=True, rl_entropy_coef=0.02)
    defaults.update(kw)
    return dataclasses.replace(cfg, **defaults)


def _fake_eval(cp_by_fen: dict[str, int]):
    def evaluate(board: chess.Board) -> int:
        return cp_by_fen[board.fen()]
    return evaluate


BOARD = chess.Board()  # startpos: e2e4 etc. legal


def _reward(cfg: Config, text: str, cp_after: int = 0, baseline: int = 20):
    """Score `text` on the startpos with a stubbed engine eval."""
    def evaluate(board: chess.Board) -> int:
        return -cp_after  # opponent view after our move
    return rl_env.compute_reward(None, BOARD, text, cfg, baseline_cp=baseline, evaluate=evaluate)


COT = "The knight eyes the center and nothing hangs, so develop. <move>e2e4</move>"


class TestRegretRewardCurve:
    def test_flat_zone_equalizes_near_best_moves(self):
        cfg = _cfg()
        r_best = _reward(cfg, COT, cp_after=20, baseline=20)   # 0 cp loss
        r_close = _reward(cfg, COT, cp_after=5, baseline=20)   # 15 cp loss (< flat 20)
        assert r_best.reward == pytest.approx(r_close.reward)
        assert r_best.reward == pytest.approx(1.0)

    def test_gradient_past_flat_zone(self):
        cfg = _cfg()
        r_ok = _reward(cfg, COT, cp_after=-30, baseline=20)    # 50 cp loss
        r_bad = _reward(cfg, COT, cp_after=-280, baseline=20)  # 300 cp loss
        assert r_ok.reward > r_bad.reward > 0.0

    def test_clip_bounds_extreme_blunders(self):
        cfg = _cfg()
        r_800 = _reward(cfg, COT, cp_after=-780, baseline=20)
        r_9000 = _reward(cfg, COT, cp_after=-8980, baseline=20)  # mate-sized
        assert r_800.reward == pytest.approx(r_9000.reward)

    def test_two_tier_illegal_band(self):
        cfg = _cfg()
        parsable_illegal = _reward(cfg, "I will castle now. <move>e1g1</move>")
        unparsable = _reward(cfg, "hmm let me think about pawns and knights")
        assert parsable_illegal.reward == -1.0
        assert unparsable.reward == pytest.approx(cfg.rl_unparsable_reward)
        assert unparsable.reward < parsable_illegal.reward

    def test_penalty_capped_legal_never_crosses_floor(self):
        # Worst legal case: fallback-recovered move AND no reasoning AND max regret.
        cfg = _cfg()
        r = _reward(cfg, "e2e4", cp_after=-8980, baseline=20)
        assert r.legal
        assert r.reward > -1.0

    def test_missing_reasoning_is_penalized(self):
        cfg = _cfg()
        with_reason = _reward(cfg, COT, cp_after=20, baseline=20)
        bare = _reward(cfg, "<move>e2e4</move>", cp_after=20, baseline=20)
        assert with_reason.reward - bare.reward == pytest.approx(cfg.cot_format_penalty)

    def test_legacy_path_unchanged_when_flag_off(self):
        cfg = _cfg(rl_regret_reward=False)
        r = _reward(cfg, COT, cp_after=-380, baseline=20)  # 400 cp loss, no flat zone
        assert r.reward == pytest.approx(2.0 / (1.0 + 10.0 ** (400 / 400.0)), abs=1e-6)


class TestRegretGroupAdvantages:
    def test_illegal_never_outranks_legal_property(self):
        """The whole-pipeline lexicographic floor, fuzzed over 500 groups."""
        cfg = _cfg()
        rng = random.Random(7)
        checked = 0
        for _ in range(500):
            n = rng.randint(2, 12)
            legal = [rng.random() < 0.6 for _ in range(n)]
            rewards = [
                rng.uniform(-0.5, 2.0) if ok else rng.choice([-1.0, -1.1])
                for ok, _ in zip(legal, range(n))
            ]
            surp = [rng.uniform(0.0, 400.0) for _ in range(n)]  # huge entropy spread
            adv, kind = regret_group_advantages(rewards, legal, surp, cfg)
            if adv is None:
                continue
            checked += 1
            worst_legal = min(a for a, ok in zip(adv, legal) if ok)
            for a, ok in zip(adv, legal):
                if not ok:
                    assert a < worst_legal, (rewards, legal, adv, kind)
        assert checked > 100  # the fuzz actually exercised accepted groups

    def test_unparsable_below_parsable_illegal(self):
        cfg = _cfg()
        adv, _ = regret_group_advantages(
            [1.0, 0.4, -1.0, -1.1], [True, True, False, False], [0.0] * 4, cfg
        )
        assert adv is not None
        assert adv[3] < adv[2] < adv[1] <= adv[0]

    def test_quality_spread_survives_mixed_group(self):
        """The v1 failure: illegal gap eats quality spread. v2 keeps it."""
        cfg = _cfg(rl_entropy_coef=0.0)
        adv, kind = regret_group_advantages(
            [1.0, 0.2, -1.0, -1.0], [True, True, False, False], [0.0] * 4, cfg
        )
        assert kind == "quality"
        assert adv[0] - adv[1] > 1.0  # full normalized spread, not crushed

    def test_all_illegal_skipped(self):
        cfg = _cfg()
        adv, kind = regret_group_advantages([-1.0, -1.1], [False, False], [0.0, 0.0], cfg)
        assert adv is None and kind == "all_illegal"

    def test_flat_mostly_legal_skipped(self):
        cfg = _cfg()
        adv, kind = regret_group_advantages(
            [1.0, 1.0, 1.0, -1.0], [True, True, True, False], [0.0] * 4, cfg
        )
        assert adv is None and kind == "flat_legal"

    def test_flat_but_mixed_trains_legality_only(self):
        cfg = _cfg()
        adv, kind = regret_group_advantages(
            [1.0, 1.0, -1.0, -1.0], [True, True, False, False], [0.0] * 4, cfg
        )
        assert kind == "legality_only"
        assert adv is not None
        assert adv[0] == pytest.approx(adv[1])
        assert adv[2] > adv[3] - 1 and adv[2] < adv[0]  # illegals pinned below

    def test_entropy_capped_cannot_reorder_quality_much(self):
        cfg = _cfg(rl_entropy_coef=1.0)  # absurdly large coef
        adv, _ = regret_group_advantages(
            [1.0, 0.2, -1.0], [True, True, False], [0.0, 1000.0, 1000.0], cfg
        )
        # entropy term capped at rl_adv_entropy_cap so the better move stays ahead
        assert adv[0] > adv[1]

    def test_advantages_are_centered(self):
        cfg = _cfg()
        adv, _ = regret_group_advantages(
            [1.0, 0.3, -1.0, -1.1], [True, True, False, False], [1.0, 2.0, 3.0, 4.0], cfg
        )
        assert sum(adv) == pytest.approx(0.0, abs=1e-9)

    def test_mate_and_blunder_cliffs_ordered(self):
        cfg = _cfg(rl_entropy_coef=0.0)
        # mate (2.0) > fine move (1.0) > hang a piece (~0.05) > illegal
        adv, _ = regret_group_advantages(
            [2.0, 1.0, 0.05, -1.0], [True, True, True, False], [0.0] * 4, cfg
        )
        assert adv[0] > adv[1] > adv[2] > adv[3]
