"""
pick_benchmark -- the harness-assisted benchmark for the pick lane
==================================================================

Under the pick format the harness enumerates the legal moves, so a game can
never forfeit on an illegal move: completion rate is trivially ~100% and says
nothing. The headline metrics here are therefore

* **avg cp-loss per move** -- how much each model pick gives up versus
  Stockfish's best move (the same centipawn-loss-vs-best yardstick as the RL
  reward), and
* **match score** vs the app's Stockfish opponent settings (skill 0), plus
* **off-list rate** -- how often the model picked something not on the list
  (a *wrong answer*: the harness substitutes a seeded random legal move so the
  game continues, tallies the miss, and EXCLUDES that ply from the cp-loss
  average -- the substituted move is not the model's choice).

These numbers describe a harness-assisted policy class. NEVER merge them with
the raw greedy/majority-vote legality benchmarks -- the two engines are not
comparable (see docs/research/DENSE_RL_NO_GO.md for why this lane exists).

Standalone (uses the ``pick_`` pointers via the standard resolver)::

    CKPT_PREFIX=pick_ PICK_FORMAT=1 PICK_BENCH_GAMES=40 \\
      PYTHONPATH=chess-trainer python -u -m chess_trainer.pick_benchmark
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field

import chess

from chess_trainer import chess_core
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import CONFIG, Config


@dataclass
class _PickGame:
    board: chess.Board
    model_is_white: bool
    rng: random.Random
    plies: int = 0
    # (fen before the model's move, uci actually played, was the pick off-list)
    model_moves: list[tuple[str, str, bool]] = field(default_factory=list)
    # Off-list picks rescued by the constrained path (still misses for the
    # off-list tally, but the played move IS the model's ranked legal choice,
    # so those plies are recorded with off_list=False and graded normally).
    rescued: int = 0
    result: str | None = None  # "win" | "draw" | "loss"


@dataclass
class PickReport:
    """Aggregated pick-benchmark result (harness-assisted policy class)."""

    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    model_moves: int = 0
    off_list: int = 0
    rescued: int = 0  # off-list picks replaced by the constrained argmax path
    cp_losses: list[int] = field(default_factory=list)
    game_plies: list[int] = field(default_factory=list)

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else float("nan")

    @property
    def off_list_rate(self) -> float:
        return self.off_list / self.model_moves if self.model_moves else float("nan")

    @property
    def avg_cp_loss(self) -> float:
        return sum(self.cp_losses) / len(self.cp_losses) if self.cp_losses else float("nan")

    @property
    def median_cp_loss(self) -> float:
        if not self.cp_losses:
            return float("nan")
        s = sorted(self.cp_losses)
        n = len(s)
        return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0

    def as_metrics(self) -> dict:
        return {
            "policy": "pick",  # marks the row as harness-assisted -- never merge
            "games": self.games,
            "rescued": self.rescued,
            "match_score": round(self.score, 4),
            "avg_cp_loss": round(self.avg_cp_loss, 1),
            "median_cp_loss": round(self.median_cp_loss, 1),
            "off_list_rate": round(self.off_list_rate, 4),
            "model_moves": self.model_moves,
            "avg_game_plies": round(
                sum(self.game_plies) / len(self.game_plies), 1
            ) if self.game_plies else float("nan"),
        }


def constrained_pick(sampling_client, tokenizer, board: chess.Board) -> chess.Move:
    """The model's argmax LEGAL pick, by scoring every candidate completion.

    Guaranteed on-list by construction: for each legal move we score the exact
    SFT-format completion (`` <move>{uci}</move>``) appended to the pick prompt
    with ``compute_logprobs`` (teacher forcing), and play the move whose
    completion the model assigns the highest total log-probability. Used as a
    *rescue* when the free greedy pick came back off-list -- so the extra
    compute (one scoring call per legal move) is only paid on the ~2-3% of
    plies where the decoder ignored the list.

    Token alignment: prompt and completion are tokenized separately and the
    ids concatenated -- the completion's leading space keeps its tokenization
    independent of the boundary, and it is exactly how SFT built its rows, so
    the scored string is byte-identical to the trained target.
    """
    from tinker import types

    from chess_trainer.tinker_io import await_future, encode

    prompt_ids = encode(tokenizer, chess_core.render_pick_prompt(board))
    candidates = chess_core.legal_moves_sorted(board)
    futures = []
    spans = []
    for uci in candidates:
        completion_ids = encode(tokenizer, chess_core.render_pick_completion(uci))
        ids = prompt_ids + completion_ids
        futures.append(
            sampling_client.compute_logprobs(types.ModelInput.from_ints(ids))
        )
        spans.append(len(prompt_ids))
    scores: list[float] = []
    for fut, start in zip(futures, spans):
        lps = await_future(fut, "compute_logprobs(pick ranking)")[start:]
        if any(lp is None for lp in lps):
            raise RuntimeError(
                "compute_logprobs returned None inside the completion span -- "
                "cannot rank constrained picks correctly."
            )
        scores.append(sum(lps))
    best = candidates[max(range(len(candidates)), key=scores.__getitem__)]
    return chess.Move.from_uci(best)


def play_pick_games(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    skill_level: int = 0,
    *,
    max_plies: int | None = None,
    concurrency: int | None = None,
    seed: int = 0,
    on_off_list=None,
    constrained: bool = False,
) -> list[_PickGame]:
    """Play ``games`` full games under the greedy pick policy, lockstep-batched.

    Mirrors :func:`completion_benchmark.play_completion_games_lockstep`: games
    advance in waves and every model move in a wave is answered by one batched
    sampling call. An off-list/unparseable pick is substituted by a seeded
    random legal move (tallied via ``model_moves``); the game never forfeits.
    """
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

    max_plies = config.completion_max_plies if max_plies is None else max_plies
    wave = max(1, config.completion_concurrency if concurrency is None else concurrency)
    sp = make_sampling_params(config, temperature=0.0, pick=True)

    all_games = [
        _PickGame(
            board=chess.Board(),
            model_is_white=(i % 2 == 0),
            rng=random.Random(seed * 100003 + i),
        )
        for i in range(games)
    ]

    def _finish(g: _PickGame) -> None:
        outcome = g.board.outcome()
        model_color = chess.WHITE if g.model_is_white else chess.BLACK
        if outcome is None or outcome.winner is None:
            g.result = "draw"
        else:
            g.result = "win" if outcome.winner == model_color else "loss"

    for start in range(0, games, wave):
        active = list(all_games[start : start + wave])
        while active:
            model_turn: list[_PickGame] = []
            for g in active:
                if g.board.is_game_over():
                    _finish(g)
                elif g.plies >= max_plies:
                    g.result = "draw"  # runaway game capped, same rule as completion bench
                elif (g.board.turn == chess.WHITE) == g.model_is_white:
                    model_turn.append(g)
                else:
                    g.board.push(sf.skill_move(engine, g.board, skill_level=skill_level))
                    g.plies += 1
            if model_turn:
                prompts = [chess_core.render_pick_prompt(g.board) for g in model_turn]
                groups = batch_sample_moves(sampling_client, tokenizer, prompts, 1, sp)
                if len(groups) != len(model_turn):
                    raise RuntimeError(
                        f"batch sampling returned {len(groups)} groups for "
                        f"{len(model_turn)} boards -- provider dropped requests?"
                    )
                for g, samples in zip(model_turn, groups):
                    parsed = chess_core.parse_pick_move(samples[0].text, g.board)
                    fen_before = g.board.fen()
                    if parsed.legal and parsed.move is not None:
                        g.model_moves.append((fen_before, parsed.move.uci(), False))
                        g.board.push(parsed.move)
                    else:
                        # Wrong answer, not a forfeit: substitute a seeded random
                        # legal move so the game finishes; tally the miss.
                        if on_off_list is not None:
                            # Diagnostics hook (see pick_offlist_probe): the raw
                            # sample + position, BEFORE the substitution below.
                            on_off_list(g, fen_before, samples[0], parsed)
                        if constrained:
                            # Rescue: the model's own argmax LEGAL pick (scored
                            # by compute_logprobs). Still a miss for the
                            # off-list tally (g.rescued), but the played move
                            # is the model's choice, so grade it normally.
                            sub = constrained_pick(sampling_client, tokenizer, g.board)
                            g.rescued += 1
                            g.model_moves.append((fen_before, sub.uci(), False))
                        else:
                            sub = g.rng.choice(list(g.board.legal_moves))
                            g.model_moves.append((fen_before, sub.uci(), True))
                        g.board.push(sub)
                    g.plies += 1
            active = [g for g in active if g.result is None]
    return all_games


def grade_cp_losses(games_played: list[_PickGame], config: Config) -> list[int]:
    """Centipawn loss vs best for every ON-LIST model pick, engine-batched.

    Uses the exact same yardstick as the RL reward: ``max(0, eval(before) -
    (-eval(after)))`` at ``config.rl_reward_depth``. Terminal after-boards are
    special-cased (checkmate we delivered = 0 loss; other terminal = draw value
    0). Off-list plies are excluded -- the substituted move is not the model's.
    """
    jobs: list[tuple[chess.Board, chess.Board | None, bool]] = []  # (before, after|None, mate)
    for g in games_played:
        for fen, uci, off_list in g.model_moves:
            if off_list:
                continue
            before = chess.Board(fen)
            after = before.copy()
            after.push(chess.Move.from_uci(uci))
            if after.is_checkmate():
                jobs.append((before, None, True))
            elif after.is_game_over():
                jobs.append((before, None, False))
            else:
                jobs.append((before, after, False))

    need: list[chess.Board] = []
    for before, after, _mate in jobs:
        need.append(before)
        if after is not None:
            need.append(after)
    unique: dict[str, chess.Board] = {b.fen(): b for b in need}
    keys = list(unique.keys())
    with sf.EnginePool(size=min(8, os.cpu_count() or 4)) as pool:
        vals = pool.evaluate_many([unique[k] for k in keys], depth=config.rl_reward_depth)
    ev = dict(zip(keys, vals))

    losses: list[int] = []
    for before, after, mate in jobs:
        if mate:
            losses.append(0)
            continue
        base = ev[before.fen()]
        cp_mover = 0 if after is None else -ev[after.fen()]
        losses.append(max(0, base - cp_mover))
    return losses


def run_pick_benchmark(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    skill_level: int = 0,
    *,
    seed: int = 0,
    constrained: bool = False,
) -> PickReport:
    played = play_pick_games(
        sampling_client,
        tokenizer,
        engine,
        config,
        games,
        skill_level,
        seed=seed,
        constrained=constrained,
    )
    report = PickReport()
    for g in played:
        report.games += 1
        report.rescued += g.rescued
        report.off_list += g.rescued  # rescued picks were still off-list misses
        report.game_plies.append(g.plies)
        if g.result == "win":
            report.wins += 1
        elif g.result == "draw":
            report.draws += 1
        else:
            report.losses += 1
        for _fen, _uci, off in g.model_moves:
            report.model_moves += 1
            if off:
                report.off_list += 1
    report.cp_losses = grade_cp_losses(played, config)
    return report


def print_report(report: PickReport, skill_level: int, label: str = "pick") -> None:
    print(f"\n== Harness-assisted pick benchmark vs Stockfish skill {skill_level} ({label}) ==")
    print(f"  games          : {report.games}")
    print(f"  match score    : {report.score:.2f}  (W{report.wins}/D{report.draws}/L{report.losses})")
    print(f"  avg cp-loss    : {report.avg_cp_loss:.1f}  (median {report.median_cp_loss:.1f}, {len(report.cp_losses)} graded moves)")
    print(f"  off-list rate  : {report.off_list_rate:.2%}  ({report.off_list}/{report.model_moves} picks)")
    if report.rescued:
        print(f"  rescued        : {report.rescued} off-list picks replaced by constrained argmax (0% off-list played)")
    print("  (completion is ~100% by construction -- do not compare with raw-legality benches)")


def main() -> None:
    from chess_trainer import checkpoints
    from chess_trainer.evaluate import load_sampling_client
    from chess_trainer.tinker_io import make_service_client

    games = int(os.environ.get("PICK_BENCH_GAMES", "40"))
    skill = int(os.environ.get("PICK_BENCH_SKILL", "0"))
    constrained = os.environ.get("PICK_CONSTRAINED", "0") == "1"
    path = os.environ.get("PICK_BENCH_SAMPLER")
    if path:
        sampling_client = make_service_client().create_sampling_client(model_path=path)
        tokenizer = sampling_client.get_tokenizer()
        label = path
    else:
        sampling_client, _service = load_sampling_client(CONFIG, prefer=checkpoints.RL_SAMPLER)
        tokenizer = sampling_client.get_tokenizer()
        label = "pick pointers (RL > SFT)"

    with sf.open_engine() as engine:
        report = run_pick_benchmark(
            sampling_client, tokenizer, engine, CONFIG, games, skill, constrained=constrained
        )
    print_report(report, skill, label=label)
    print("\nPICK_BENCH_RESULT " + json.dumps(report.as_metrics()))


if __name__ == "__main__":
    main()
