"""
development_benchmark -- does the engine *develop*, or just shuffle pawns?
=========================================================================

Our other evals answer "is the move legal?", "how close to Stockfish's best?",
and "can it finish a game?" -- but none of them ask the question a chess coach
asks first: **in the opening, does it bring pieces out?** That gap matters here
because the model's signature failure mode (see Chapter 6) was marching a wing
pawn up the board move after move instead of developing. A number that measures
development directly gives us an early, cheap "is the wing-pawn habit fading?"
signal -- one that can move *before* completion rate does.

This module plays a handful of **greedy** games from the standard start position
(vs Stockfish skill 0, alternating colors), watches only the model's first
``opening_moves`` moves, and scores them against classic opening principles:

* **minors developed** -- how many of the model's four knights+bishops are off
  their home squares at the end of the opening window (0-4). The headline number.
* **castled %** -- did it get the king to safety?
* **central vs wing pawn moves** -- d/e-pawn moves (good, fights for the center)
  versus a/b/g/h-pawn moves (the fixation we're trying to train away).
* **development index** -- one convenience composite so you can watch it climb
  across checkpoints: ``minors_developed + castled - 0.5 * wing_pawn_moves``.

**Comparing checkpoints -- mind the survival confound.** The raw per-game counts
(and the raw index) are distorted by how long a checkpoint *survives*: one that
forfeits at ply ~10 plays fewer moves of *every* kind than one that reaches the
full window, so the weaker one can post a *lower* wing-pawn count and a *better*
raw index purely from truncation. So this module reports two survival-normalised
views alongside the raw counts, and those are the ones to compare across
checkpoints:

* **behaviour shape** -- move-shape metrics as a *rate per move observed*
  (``wing_pawn_rate``, ``central_pawn_rate``, ``minor_dev_rate``) plus a
  survival-independent ``dev_shape_index`` (``minor_dev_rate - 0.5 * wing_rate``).
* **end-of-window counts** -- ``minors_developed`` / ``castled`` averaged only
  over the games that actually *reached* the full opening window.

Development shape is a fast *early* read on whether the wing-pawn habit is fading,
but it is not a strength ranking: to rank checkpoints by strength use completion
rate and forfeit ply from :mod:`completion_benchmark`.

Everything but the move generation is pure board inspection, so it is cheap and
deterministic. Run it standalone against the pinned default::

    python -m chess_trainer.development_benchmark

or compare specific registry checkpoints (comma-separated ids)::

    DEV_CKPTS="rl-5440a691,rl-c418f2bc" python -m chess_trainer.development_benchmark
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core
from chess_trainer import stockfish_engine as sf
from chess_trainer.evaluate import Opponent, model_move, stockfish_opponent
from chess_trainer.tinker_io import make_service_client


# Home squares of the minor pieces, by colour (reused from chess_core so the
# end-of-window "minors developed" count and the per-move classification share one
# definition). A knight/bishop still sitting on one of these has not developed.
KNIGHT_HOME = chess_core.KNIGHT_HOME
BISHOP_HOME = chess_core.BISHOP_HOME


def _json_float(x: float, ndigits: int):
    """Round for the metrics dict, but turn non-finite values (NaN from empty
    samples, inf from a zero denominator in central:wing) into ``None`` so the
    result stays valid JSON."""
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return round(x, ndigits)


@dataclass
class GameDevelopment:
    """Opening scorecard for the model's moves in one game."""

    model_moves: int          # how many model moves we actually observed
    minors_developed: int     # knights+bishops off home at end of window (0-4)
    castled: bool
    minor_dev_moves: int      # moves that brought a knight/bishop off its home square
    central_pawn_moves: int   # d/e pawn moves
    wing_pawn_moves: int      # a/b/g/h pawn moves
    other_moves: int          # everything else (major pieces, c/f pawns, repositioning)
    forfeited: bool           # did the model play an illegal move inside the window?

    @property
    def development_index(self) -> float:
        """One number: rewards pieces out + castling, penalises wing-pawn pushes."""
        return self.minors_developed + (1.0 if self.castled else 0.0) - 0.5 * self.wing_pawn_moves


@dataclass
class DevelopmentReport:
    """Aggregate across a development-benchmark run -- comparable across checkpoints."""

    opening_moves: int
    games: int = 0
    per_game: list[GameDevelopment] = field(default_factory=list)

    def _avg(self, attr: str) -> float:
        vals = [getattr(g, attr) for g in self.per_game]
        return (sum(vals) / len(vals)) if vals else float("nan")

    # -- behaviour shape: survival-normalised, safe to compare across checkpoints --
    #
    # The raw per-game move counts below are confounded by SURVIVAL: a checkpoint
    # that forfeits at ply ~10 plays fewer moves of *every* kind than one that
    # reaches the full window, so it can post a lower wing-pawn count (and a better
    # raw index) purely from truncation. The rate metrics divide by moves actually
    # observed, so "what fraction of its moves were wing-pawn pushes?" is answered
    # apples-to-apples regardless of how long each checkpoint stayed in the game.

    @property
    def total_model_moves(self) -> int:
        return sum(g.model_moves for g in self.per_game)

    def _rate(self, attr: str) -> float:
        """Pooled per-move rate: total of ``attr`` across games divided by total
        model moves observed. Survival-independent (see class note)."""
        total = self.total_model_moves
        if not total:
            return float("nan")
        return sum(getattr(g, attr) for g in self.per_game) / total

    @property
    def wing_pawn_rate(self) -> float:
        return self._rate("wing_pawn_moves")

    @property
    def central_pawn_rate(self) -> float:
        return self._rate("central_pawn_moves")

    @property
    def minor_dev_rate(self) -> float:
        return self._rate("minor_dev_moves")

    @property
    def central_to_wing_ratio(self) -> float:
        """Total central pawn moves per wing pawn move (higher is healthier). A
        ratio, so it is already survival-independent."""
        wing = sum(g.wing_pawn_moves for g in self.per_game)
        central = sum(g.central_pawn_moves for g in self.per_game)
        if wing == 0:
            return float("inf") if central > 0 else float("nan")
        return central / wing

    @property
    def dev_shape_index(self) -> float:
        """Survival-normalised development index: fraction of moves that develop a
        minor, minus half the fraction wasted on wing-pawn pushes. Unlike the raw
        :attr:`development_index` it does not reward a checkpoint for merely
        surviving longer, so it is the one to rank checkpoints by."""
        r, w = self.minor_dev_rate, self.wing_pawn_rate
        if r != r or w != w:  # NaN guard
            return float("nan")
        return r - 0.5 * w

    # -- end-of-window counts: only comparable on games that REACHED the window --
    #
    # ``minors_developed`` / ``castled`` are read once, at the end of the opening
    # window. A game that forfeited or ended early never got there, so mixing those
    # games in drags the average down for reasons unrelated to opening skill. We
    # therefore report these only over the games that actually reached the window.

    @property
    def full_window_games(self) -> list[GameDevelopment]:
        return [
            g for g in self.per_game
            if not g.forfeited and g.model_moves >= self.opening_moves
        ]

    @property
    def avg_minors_developed_full_window(self) -> float:
        fw = self.full_window_games
        return (sum(g.minors_developed for g in fw) / len(fw)) if fw else float("nan")

    @property
    def pct_castled_full_window(self) -> float:
        fw = self.full_window_games
        return (sum(1 for g in fw if g.castled) / len(fw)) if fw else float("nan")

    # -- raw counts: kept for reference, but confounded by survival (see above) --

    @property
    def avg_minors_developed(self) -> float:
        return self._avg("minors_developed")

    @property
    def pct_castled(self) -> float:
        castled = sum(1 for g in self.per_game if g.castled)
        return castled / self.games if self.games else float("nan")

    @property
    def avg_wing_pawn_moves(self) -> float:
        return self._avg("wing_pawn_moves")

    @property
    def avg_central_pawn_moves(self) -> float:
        return self._avg("central_pawn_moves")

    @property
    def avg_minor_dev_moves(self) -> float:
        return self._avg("minor_dev_moves")

    @property
    def development_index(self) -> float:
        """Raw, per-game index (``minors + castled - 0.5*wing``). Confounded by
        survival -- use :attr:`dev_shape_index` to compare checkpoints."""
        return self._avg("development_index")

    @property
    def forfeits(self) -> int:
        return sum(1 for g in self.per_game if g.forfeited)

    def as_metrics(self) -> dict:
        """Compact, JSON-serialisable headline metrics (for logs / the registry).

        Grouped so a reader knows which numbers are safe to compare across
        checkpoints of different strength (the ``*_rate`` / ``dev_shape_index`` /
        full-window fields) and which are raw and survival-confounded."""
        return {
            # behaviour shape -- survival-normalised, compare these across checkpoints
            "wing_pawn_rate": _json_float(self.wing_pawn_rate, 3),
            "central_pawn_rate": _json_float(self.central_pawn_rate, 3),
            "minor_dev_rate": _json_float(self.minor_dev_rate, 3),
            "central_to_wing_ratio": _json_float(self.central_to_wing_ratio, 2),
            "dev_shape_index": _json_float(self.dev_shape_index, 3),
            # end-of-window counts -- only over games that reached the full window
            "avg_minors_developed_full_window": _json_float(self.avg_minors_developed_full_window, 2),
            "pct_castled_full_window": _json_float(self.pct_castled_full_window, 3),
            "full_window_games": len(self.full_window_games),
            # raw counts -- confounded by survival, for reference only
            "avg_wing_pawn_moves_raw": _json_float(self.avg_wing_pawn_moves, 2),
            "development_index_raw": _json_float(self.development_index, 3),
            "forfeits": self.forfeits,
            "games": self.games,
            "opening_moves": self.opening_moves,
        }


def play_development_game(
    sampling_client,
    tokenizer,
    opponent: Opponent,
    model_is_white: bool,
    config: Config,
    opening_moves: int,
) -> GameDevelopment:
    """Play the opening greedily and score the model's moves against opening
    principles. We stop after ``opening_moves`` model moves (or sooner if the game
    ends / the model forfeits) -- development is an *opening* question."""
    board = chess.Board()
    model_color = chess.WHITE if model_is_white else chess.BLACK

    minor_dev_moves = central_pawn_moves = wing_pawn_moves = other_moves = 0
    castled = False
    model_moves = 0
    forfeited = False

    while not board.is_game_over() and model_moves < opening_moves:
        if board.turn == model_color:
            parsed = model_move(sampling_client, tokenizer, board, config)
            if not parsed.legal or parsed.move is None:
                forfeited = True
                break
            move = parsed.move

            # Bucket the move using the shared classifier (single source of truth
            # for "wing pawn vs developing"). Castling is also flagged separately.
            category = chess_core.classify_move_type(board, move)
            if category == "castle":
                castled = True
                other_moves += 1  # keep the buckets summing to model_moves
            elif category == "central_pawn":
                central_pawn_moves += 1
            elif category == "wing_pawn":
                wing_pawn_moves += 1
            elif category == "minor_dev":
                minor_dev_moves += 1
            else:
                other_moves += 1

            board.push(move)
            model_moves += 1
        else:
            board.push(opponent(board))

    # End of the opening window: count minors that made it off their home square.
    minors_developed = sum(
        1 for sq in board.pieces(chess.KNIGHT, model_color) if sq not in KNIGHT_HOME[model_color]
    ) + sum(
        1 for sq in board.pieces(chess.BISHOP, model_color) if sq not in BISHOP_HOME[model_color]
    )

    return GameDevelopment(
        model_moves=model_moves,
        minors_developed=minors_developed,
        castled=castled,
        minor_dev_moves=minor_dev_moves,
        central_pawn_moves=central_pawn_moves,
        wing_pawn_moves=wing_pawn_moves,
        other_moves=other_moves,
        forfeited=forfeited,
    )


def run_development_benchmark(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    opening_moves: int = 12,
    skill_level: int = 0,
) -> DevelopmentReport:
    """Play ``games`` opening probes vs Stockfish ``skill_level``, alternating colors."""
    opponent = stockfish_opponent(engine, skill_level)
    report = DevelopmentReport(opening_moves=opening_moves)
    for i in range(games):
        g = play_development_game(
            sampling_client, tokenizer, opponent, model_is_white=(i % 2 == 0),
            config=config, opening_moves=opening_moves,
        )
        report.games += 1
        report.per_game.append(g)
    return report


def print_report(report: DevelopmentReport, label: str) -> None:
    fw = report.full_window_games
    ratio = report.central_to_wing_ratio
    ratio_str = "inf" if ratio == float("inf") else (f"{ratio:.2f}" if ratio == ratio else "n/a")

    print(f"\n== Opening development -- {label} ==")
    print(
        f"  games            : {report.games} "
        f"(first {report.opening_moves} model moves each; {len(fw)} reached the full window)"
    )

    # Behaviour shape -- normalised per move, so it is NOT distorted by how long a
    # checkpoint survives. These are the numbers to compare across checkpoints.
    print("  behaviour shape (per move -- compare these across checkpoints):")
    print(f"    minor-dev rate : {report.minor_dev_rate:.2f}  (fraction of moves developing a minor)")
    print(f"    central rate   : {report.central_pawn_rate:.2f}  (fraction of d/e pawn moves)")
    print(f"    wing rate      : {report.wing_pawn_rate:.2f}  (fraction of a/b/g/h pawn moves)  <- the fixation")
    print(f"    central:wing   : {ratio_str}  (higher is healthier)")
    print(f"    shape index    : {report.dev_shape_index:+.2f}  (minor-dev rate - 0.5*wing rate; survival-independent)")

    # End-of-window counts -- only meaningful on games that reached the window.
    print(f"  end of opening window (over the {len(fw)} game(s) that reached it):")
    if fw:
        print(f"    minors developed: {report.avg_minors_developed_full_window:.2f} / 4")
        print(f"    castled         : {report.pct_castled_full_window:.0%}")
    else:
        print("    (no game reached the full window -- see forfeits below)")

    if report.forfeits:
        print(f"  forfeits         : {report.forfeits}/{report.games} (illegal move inside the opening)")

    # Development shape moves *before* strength does, but it is not itself a
    # strength ranking -- steer checkpoint comparisons to the game-level signals.
    print("  strength signal  : rank checkpoints by completion rate & forfeit ply")
    print("                     (completion_benchmark), not by these opening counts.")

    # Raw counts kept for continuity, clearly flagged as survival-confounded.
    print("  raw counts (confounded by survival -- reference only):")
    print(f"    wing pawn moves : {report.avg_wing_pawn_moves:.2f} per game")
    print(f"    development idx : {report.development_index:+.2f}  (minors + castled - 0.5*wing)")


def load_checkpoint_sampler(checkpoint_id: str | None, config: Config):
    """Return ``(sampling_client, tokenizer, label)`` for a specific registry
    checkpoint id, or the pinned default when ``checkpoint_id`` is ``None``."""
    sc = make_service_client()
    if checkpoint_id:
        entry = checkpoints.get_checkpoint(checkpoint_id)
        if not entry or not entry.get("sampler_path"):
            raise SystemExit(f"No sampler_path for checkpoint id {checkpoint_id!r}.")
        path, label = entry["sampler_path"], entry.get("label", checkpoint_id)
    else:
        path, source = checkpoints.resolve_sampler_path()
        if not path:
            raise SystemExit("No trained checkpoint available to evaluate.")
        label = source or "default"
    client = sc.create_sampling_client(model_path=path)
    return client, client.get_tokenizer(), label


def main(config: Config = CONFIG) -> None:
    ids_raw = os.environ.get("DEV_CKPTS", "").strip()
    checkpoint_ids: list[str | None] = [x.strip() for x in ids_raw.split(",") if x.strip()] or [None]
    games = int(os.environ.get("DEV_GAMES", "6"))
    opening_moves = int(os.environ.get("DEV_OPENING_MOVES", "12"))

    with sf.open_engine() as engine:
        for cid in checkpoint_ids:
            client, tokenizer, label = load_checkpoint_sampler(cid, config)
            report = run_development_benchmark(client, tokenizer, engine, config, games, opening_moves)
            print_report(report, f"{label}" + (f" [{cid}]" if cid else ""))


if __name__ == "__main__":
    main()
