"""
shortlist_harness -- the playable engine->shortlist->model-pick policy
======================================================================

Design doc: ``docs/research/SHORTLIST_PICK_DESIGN.md`` section 3. The harness
is the shipped policy shape for this lane: Stockfish proposes a ``multipv=K``
shortlist at the shared depth, the model reasons and picks, and the harness
**only ever plays a shortlist member** -- the property test in
``tests/test_shortlist_pick.py`` pins that invariant. On an off-list or
malformed pick the harness substitutes a *seeded random shortlist member*
(never top-1, which would launder engine strength into the model's score)
and tallies the miss. Completion is 100% by construction, so the report
measures strength only: match score vs the frozen opponent, mean pick regret
among the candidates, top-1 pick rate, off-list rate.

Baselines share this exact game loop via ``picker=``:

* ``"random"`` -- seeded random shortlist member every ply (the floor);
* ``"top1"``   -- always the engine's best candidate (the ceiling);
* ``"model"``  -- batched model picks through ``pick_texts_fn``.

NEVER merge these numbers with raw-legality benches -- different policy class.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import chess

from chess_trainer import chess_core
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config, CONFIG
from chess_trainer.shortlist_corpus import shortlist_regrets


def shortlist_for(engine, board: chess.Board, config: Config = CONFIG) -> dict[str, int]:
    """One multipv search -> {uci: mover-view cp} at the shared depth/K."""
    scored = sf.top_moves_with_pv(engine, board, k=config.shortlist_k,
                                  depth=config.shortlist_depth, pv_len=1)
    return {sm.move.uci(): sm.cp for sm in scored}


@dataclass
class _SLPGame:
    board: chess.Board
    model_is_white: bool
    rng: random.Random
    plies: int = 0
    picks: int = 0
    off_list: int = 0
    top1: int = 0
    forced: int = 0          # <2 candidates: played without a model call
    pick_regrets: list[int] = field(default_factory=list)
    result: str | None = None


@dataclass
class ShortlistReport:
    policy: str = "shortlist"
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    picks: int = 0
    off_list: int = 0
    top1: int = 0
    forced: int = 0
    pick_regrets: list[int] = field(default_factory=list)
    game_plies: list[int] = field(default_factory=list)

    @property
    def match_score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else float("nan")

    def as_metrics(self) -> dict:
        n = max(1, self.picks)
        return {
            "policy": f"shortlist:{self.policy}",  # never merge with raw benches
            "games": self.games,
            "match_score": round(self.match_score, 4),
            "completion_rate": 1.0,  # by construction
            "mean_pick_regret_cp": round(
                sum(self.pick_regrets) / len(self.pick_regrets), 1
            ) if self.pick_regrets else float("nan"),
            "top1_rate": round(self.top1 / n, 4),
            "off_list_rate": round(self.off_list / n, 4),
            "forced_plies": self.forced,
            "picks": self.picks,
            "avg_game_plies": round(sum(self.game_plies) / len(self.game_plies), 1)
            if self.game_plies else float("nan"),
        }


def play_shortlist_games(
    config: Config,
    games: int,
    *,
    picker: str = "model",
    pick_texts_fn=None,
    skill_level: int = 0,
    max_plies: int | None = None,
    seed: int = 0,
    game_offset: int = 0,
    wave: int | None = None,
    progress_callback=None,
) -> ShortlistReport:
    """Play full harness games vs Stockfish ``skill_level``, lockstep-batched.

    ``pick_texts_fn(prompts) -> list[str]`` answers every model-turn prompt in
    one batched call (greedy or the shipped sampled policy -- the caller
    decides). Required iff ``picker == "model"``.
    """
    if picker == "model" and pick_texts_fn is None:
        raise ValueError("picker='model' requires pick_texts_fn")
    max_plies = config.completion_max_plies if max_plies is None else max_plies
    wave = max(1, wave or config.completion_concurrency)

    all_games = [
        _SLPGame(
            board=chess.Board(),
            model_is_white=((game_offset + i) % 2 == 0),
            rng=random.Random(seed * 100003 + game_offset + i),
        )
        for i in range(games)
    ]

    def _finish(g: _SLPGame) -> None:
        outcome = g.board.outcome()
        color = chess.WHITE if g.model_is_white else chess.BLACK
        if outcome is None or outcome.winner is None:
            g.result = "draw"
        else:
            g.result = "win" if outcome.winner == color else "loss"

    def _play_pick(g: _SLPGame, cands: dict[str, int], uci: str | None) -> None:
        """Play ``uci`` if it is a shortlist member, else a seeded random
        member. The ONLY place a model-turn move reaches the board."""
        rmap = shortlist_regrets(cands)
        g.picks += 1
        if uci is None or uci not in cands:
            g.off_list += 1
            uci = g.rng.choice(sorted(cands))
        else:
            g.top1 += rmap[uci] == 0
            g.pick_regrets.append(rmap[uci])
        assert uci in cands, "harness invariant: only shortlist members play"
        g.board.push(chess.Move.from_uci(uci))
        g.plies += 1

    done_games = 0
    with sf.open_engine() as engine:
        for start in range(0, games, wave):
            active = list(all_games[start:start + wave])
            while active:
                model_turn: list[tuple[_SLPGame, dict[str, int]]] = []
                for g in active:
                    if g.board.is_game_over():
                        _finish(g)
                    elif g.plies >= max_plies:
                        g.result = "draw"
                    elif (g.board.turn == chess.WHITE) == g.model_is_white:
                        legal = list(g.board.legal_moves)
                        if len(legal) < 2:
                            g.board.push(legal[0])  # forced -- no model call
                            g.plies += 1
                            g.forced += 1
                        else:
                            model_turn.append((g, shortlist_for(engine, g.board, config)))
                    else:
                        g.board.push(sf.skill_move(engine, g.board,
                                                   skill_level=skill_level))
                        g.plies += 1
                if model_turn:
                    if picker == "random":
                        for g, cands in model_turn:
                            _play_pick(g, cands, g.rng.choice(sorted(cands)))
                    elif picker == "top1":
                        for g, cands in model_turn:
                            best = max(cands, key=cands.__getitem__)
                            _play_pick(g, cands, best)
                    else:
                        prompts = [chess_core.render_shortlist_prompt(g.board, list(c))
                                   for g, c in model_turn]
                        texts = pick_texts_fn(prompts)
                        if len(texts) != len(model_turn):
                            raise RuntimeError(
                                f"pick_texts_fn returned {len(texts)} texts for "
                                f"{len(model_turn)} prompts")
                        for (g, cands), text in zip(model_turn, texts):
                            parsed = chess_core.parse_shortlist_move(text, list(cands))
                            _play_pick(g, cands,
                                       parsed.move.uci() if parsed.move else None)
                still = [g for g in active if g.result is None]
                if progress_callback and len(still) != len(active):
                    done_games += len(active) - len(still)
                    progress_callback(done_games, games)
                active = still

    report = ShortlistReport(policy=picker)
    for g in all_games:
        report.games += 1
        report.picks += g.picks
        report.off_list += g.off_list
        report.top1 += g.top1
        report.forced += g.forced
        report.pick_regrets.extend(g.pick_regrets)
        report.game_plies.append(g.plies)
        if g.result == "win":
            report.wins += 1
        elif g.result == "draw":
            report.draws += 1
        else:
            report.losses += 1
    return report


def print_report(report: ShortlistReport, skill_level: int, label: str = "") -> None:
    m = report.as_metrics()
    print(f"\n== Shortlist harness bench vs Stockfish skill {skill_level} "
          f"({report.policy}{' ' + label if label else ''}) ==")
    print(f"  games            : {report.games}  "
          f"(W{report.wins}/D{report.draws}/L{report.losses})")
    print(f"  match score      : {m['match_score']}")
    print(f"  mean pick regret : {m['mean_pick_regret_cp']}cp among candidates")
    print(f"  top-1 pick rate  : {m['top1_rate']:.1%}")
    print(f"  off-list rate    : {m['off_list_rate']:.1%} ({report.off_list}/{report.picks})")
    print("  (completion 100% by construction -- never compare with raw-legality benches)")
