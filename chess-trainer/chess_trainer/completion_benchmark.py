"""
completion_benchmark -- can the engine finish a whole game?
==========================================================

The RL loop prints a per-step ``legal_rate``, but that number is measured over
*temperature>0* samples on *freshly generated* positions. It swings 60-98% with
position difficulty and, crucially, it does **not** track the thing we actually
care about: whether the engine can play an entire game -- greedily, the way it
plays in the app and in evaluation -- without ever emitting an illegal move and
forfeiting.

This module is that missing, stable signal. It plays a handful of full games
against Stockfish skill 0 under **two policies** and reports them side by side:

* **greedy** -- one sample, temperature 0; a single illegal token forfeits the
  whole game. The strict worst case.
* **sampled** -- the majority-vote policy the app ships: draw best-of-N candidates
  at a non-zero temperature and play the most common *legal* move. If every sample
  is illegal the policy forfeits, just like greedy -- no random move is
  substituted. This is the honest, ChessLLM-comparable number -- ChessLLM samples
  up to ten times per move and plays the first legal one, so comparing our greedy
  worst case to their sampled best case understated us for free.

For each policy it reports:

* **completion rate** -- the fraction of games the model finished itself, i.e. did
  not forfeit. Sampling helps only by finding a legal move among N candidates; it
  is never rescued by a random move, so the number reflects real model strength.
* **forfeit-ply distribution** -- for games that forfeited, at which ply. Games
  lengthening (forfeiting at ply 35 instead of ply 10) is real progress even
  before completion rate moves.
* **match score** -- win/draw/loss score (win=1, draw=0.5) so a run that both
  finishes *and* plays well is distinguishable from one that merely survives.

It reuses the shared move-policy path from :mod:`evaluate`, so the numbers here
are directly comparable to how the model plays in eval and in the app. Run it
standalone (prints greedy vs sampled)::

    python -m chess_trainer.completion_benchmark

sweep the sampling budget (sample count x temperature) to find the cheapest
setting that maximizes completion::

    COMPLETION_SWEEP=1 python -m chess_trainer.completion_benchmark

or run it after an RL chunk (see :mod:`rl_train`) by setting ``RL_COMPLETION_CHECK=1``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import campaign_resume
from chess_trainer import stockfish_engine as sf
from chess_trainer.evaluate import (
    BatchMovePolicy,
    MovePolicy,
    load_sampling_client,
    greedy_policy,
    greedy_batch_policy,
    sampled_policy,
    sampled_batch_policy,
    play_policy_game,
    stockfish_opponent,
)


# Blunder thresholds (centipawn loss vs Stockfish's best move). A "blunder"
# throws away a pawn's worth of eval; a "severe" one throws away a piece. Only
# the model's OWN legal moves are graded (from_model -- fallback/harness moves
# are excluded, consistent with the honest-completion rule).
BLUNDER_CP = 100
SEVERE_BLUNDER_CP = 300


class BlunderScorer:
    """Grade each model move's cp-loss vs Stockfish best and count blunders.

    Passed as the ``on_model_move`` hook of the game runners. ``take()``
    returns and resets the counters, so one scorer can serve a sequence of
    games (per-game deltas) or a whole bench half.

    Alongside the counters it keeps a per-move record ``{ply, phase, cp_loss}``
    (task #441). The aggregate blunder rate cannot answer "did the endgame
    specialist actually beat the generalist *in endgames*?" or "do blunders
    cluster around a router handoff?" -- both need the loss of each individual
    move plus where on the board-clock it happened. Recording it here costs
    nothing extra (the Stockfish analysis already ran) and keeps every bench
    replayable, since the records ride along in the per-game cache."""

    def __init__(self, engine, depth: int | None = None) -> None:
        self.engine = engine
        self.depth = depth
        self.scored_moves = 0
        self.blunders = 0
        self.severe_blunders = 0
        self.records: list[dict] = []

    def __call__(self, board: chess.Board, move: chess.Move) -> None:
        from chess_trainer.game_phase import phase_of, ply_of

        loss = sf.move_cp_loss(self.engine, board, move, depth=self.depth)
        self.scored_moves += 1
        if loss >= BLUNDER_CP:
            self.blunders += 1
        if loss >= SEVERE_BLUNDER_CP:
            self.severe_blunders += 1
        self.records.append(
            {"ply": ply_of(board), "phase": phase_of(board), "cp_loss": int(loss)}
        )

    def take(self) -> tuple[int, int, int]:
        out = (self.scored_moves, self.blunders, self.severe_blunders)
        self.scored_moves = self.blunders = self.severe_blunders = 0
        return out

    def take_records(self) -> list[dict]:
        """Pop the per-move records accumulated since the last call."""
        out = self.records
        self.records = []
        return out


def blunder_scoring_enabled() -> bool:
    """Blunder grading is on by default in the completion benches; set
    ``BENCH_BLUNDERS=0`` to skip the extra Stockfish analyses."""
    return os.environ.get("BENCH_BLUNDERS", "1") != "0"


@dataclass
class GameOutcome:
    """The result of one full game, from the model's point of view."""

    result: str  # "win" | "draw" | "loss" | "illegal"

    plies: int   # total half-moves played before the game ended

    forfeit_ply: int | None  # ply at which the model forfeited, else None
    # Blunder grading (over the model's own legal moves; 0s when not scored).
    scored_moves: int = 0
    blunders: int = 0
    severe_blunders: int = 0
    # Fallback-rescue bookkeeping (task #207): of the model's played moves, how
    # many were only recovered by the fallback last-legal-UCI scanner
    # (format_ok=False) rather than a clean-format parse. Always 0 for terse
    # arms; for reasoning arms a high share means the completion rate was
    # propped up by rescued spam, not clean answers.
    model_moves: int = 0
    fallback_moves: int = 0
    # Replayability (task #380): the full UCI move list + which colour the
    # model played, persisted into the per-game bench cache so archived games
    # can be replayed with python-chess afterwards (draw mechanism, final
    # material). Old cache records without these fields rehydrate to the
    # defaults -- resume behavior is unchanged.
    moves: list[str] = field(default_factory=list)
    model_is_white: bool | None = None
    # Per-model-move grading records (task #441): one
    # ``{"ply": int, "phase": str, "cp_loss": int}`` per scored move, in play
    # order. Empty when the bench ran without blunder scoring, and absent from
    # cache records written before #441 (they rehydrate to []). This is what
    # per-phase bench splits and the router handoff check are computed from --
    # neither is derivable from the aggregate counters above.
    move_records: list[dict] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        """Did the model finish the game -- reach a real termination without
        forfeiting? Holds for both policies: sampling can only forfeit if *all* N
        candidates were illegal, and there is no random move to paper over it."""
        return self.result != "illegal"

    @property
    def fallback_share(self) -> float:
        """Fraction of this game's played model moves that were fallback-rescued."""
        return self.fallback_moves / self.model_moves if self.model_moves else 0.0


@dataclass
class CompletionReport:
    """Aggregate of a completion benchmark run -- the comparable-across-checkpoints
    signal that on-policy RL is (or isn't) helping the engine finish games.

    Works for both the strict *greedy* policy and the *sampled* (best-of-N legal /
    majority-vote) policy the app ships. Both forfeit when they cannot produce a
    legal move -- sampling has no random fallback -- so ``completion_rate`` is the
    honest fraction of games the model finished itself under either policy."""

    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    forfeits: int = 0
    forfeit_plies: list[int] = field(default_factory=list)
    game_plies: list[int] = field(default_factory=list)
    # Blunder grading (cp-loss vs Stockfish best over the model's own legal
    # moves; fallback-rescued moves are never scored). All 0 when the bench
    # ran with blunder scoring off.
    scored_moves: int = 0
    blunders: int = 0
    severe_blunders: int = 0
    # Task #207: aggregate fallback-rescue counts across all games, plus the
    # per-game shares so a single rescued-spam game is visible even when the
    # aggregate looks tame.
    model_moves: int = 0
    fallback_moves: int = 0
    game_fallback_shares: list[float] = field(default_factory=list)
    # Finishing / conversion (task #387). Move quality (match score, blunder
    # rate) says nothing about whether the model *closes out* the games it is
    # winning -- the axis the Lichess audit found decides real games. These
    # counters replay each finished game (engine-free, material as the
    # winning proxy) so every bench reports conversion next to move quality.
    # 0 for benches whose games predate move logging (nothing to replay).
    reached_winning: int = 0
    won_from_winning: int = 0
    mate_in_one_offered: int = 0
    mate_in_one_played: int = 0

    @property
    def completion_rate(self) -> float:
        """Fraction of games finished without forfeiting on an illegal move. Under
        sampling a forfeit means every one of the N candidates was illegal, so this
        stays an honest strength signal -- no random move inflates it."""
        return (self.games - self.forfeits) / self.games if self.games else float("nan")

    @property
    def score(self) -> float:
        """Match score (win=1, draw=0.5) as a fraction of games -- the actual
        result of the games as played (the shipped policy's performance). Forfeits
        count as losses, same convention as :class:`evaluate.MatchResult`."""
        return (self.wins + 0.5 * self.draws) / self.games if self.games else float("nan")

    @property
    def avg_game_plies(self) -> float:
        return (sum(self.game_plies) / len(self.game_plies)) if self.game_plies else float("nan")

    @property
    def blunder_rate(self) -> float:
        """Fraction of the model's own legal moves with cp-loss >= BLUNDER_CP."""
        return self.blunders / self.scored_moves if self.scored_moves else float("nan")

    @property
    def severe_blunder_rate(self) -> float:
        """Fraction of the model's own legal moves with cp-loss >= SEVERE_BLUNDER_CP."""
        return self.severe_blunders / self.scored_moves if self.scored_moves else float("nan")

    @property
    def fallback_move_rate(self) -> float:
        """Fraction of all played model moves that were fallback-rescued
        (format_ok=False). 0.0 for terse arms; any meaningfully nonzero value on
        a reasoning arm means its completion rate leaned on the last-legal-UCI
        rescue scanner, not clean-format answers."""
        return self.fallback_moves / self.model_moves if self.model_moves else 0.0

    @property
    def max_game_fallback_share(self) -> float:
        """The worst single game's fallback share -- flags one rescued-spam game
        even when the aggregate rate looks tame."""
        return max(self.game_fallback_shares) if self.game_fallback_shares else 0.0

    @property
    def conversion_rate(self) -> float:
        """Of the games that ever reached a winning position, the share won.

        The finishing counterpart of ``blunder_rate``: a checkpoint can play
        accurate moves and still fail to convert (task #387's audit found the
        shipped engine winning only ~57% of the games it reached +300 in).
        NaN when no game ever reached a winning position."""
        return (self.won_from_winning / self.reached_winning
                if self.reached_winning else float("nan"))

    @property
    def mate_conversion_rate(self) -> float:
        """Of the plies where a mate in one was available, the share taken."""
        return (self.mate_in_one_played / self.mate_in_one_offered
                if self.mate_in_one_offered else float("nan"))

    def add_outcome_blunders(self, outcome: GameOutcome) -> None:
        self.scored_moves += outcome.scored_moves
        self.blunders += outcome.blunders
        self.severe_blunders += outcome.severe_blunders

    def add_outcome_conversion(self, outcome: GameOutcome) -> None:
        """Fold one game's finishing facts in (task #387).

        Replays the game's own move list with python-chess -- the same
        primitive the archive forensics use, so bench and archive always
        agree. Games without a move list or without a recorded colour (cache
        records written before task #380) are skipped rather than guessed."""
        from chess_trainer.bench_forensics import game_conversion

        if not outcome.moves or outcome.model_is_white is None:
            return
        conv = game_conversion(outcome.moves, outcome.model_is_white)
        self.mate_in_one_offered += conv["mate_in_one_offered"]
        self.mate_in_one_played += conv["mate_in_one_played"]
        if conv["ever_winning"]:
            self.reached_winning += 1
            if outcome.result == "win":
                self.won_from_winning += 1

    def as_metrics(self) -> dict:
        """Compact, JSON-serialisable headline metrics (for logs / the registry)."""
        m = {
            "completion_rate": round(self.completion_rate, 4),
            "match_score": round(self.score, 4),
            "avg_game_plies": round(self.avg_game_plies, 1),
            "games": self.games,
            "fallback_move_rate": round(self.fallback_move_rate, 4),
        }
        if self.fallback_moves:
            m["max_game_fallback_share"] = round(self.max_game_fallback_share, 4)
        if self.forfeit_plies:
            m["median_forfeit_ply"] = _median(self.forfeit_plies)
        if self.scored_moves:
            m["scored_moves"] = self.scored_moves
            m["blunder_rate"] = round(self.blunder_rate, 4)
            m["severe_blunder_rate"] = round(self.severe_blunder_rate, 4)
        # Finishing (task #387): reported next to move quality so an arm can
        # be judged on converting won games, not only on playing good moves.
        if self.reached_winning:
            m["reached_winning"] = self.reached_winning
            m["won_from_winning"] = self.won_from_winning
            m["conversion_rate"] = round(self.conversion_rate, 4)
        if self.mate_in_one_offered:
            m["mate_in_one_offered"] = self.mate_in_one_offered
            m["mate_in_one_played"] = self.mate_in_one_played
            m["mate_conversion_rate"] = round(self.mate_conversion_rate, 4)
        return m


def outcome_from_record(rec: dict) -> "GameOutcome":
    """Rehydrate a GameOutcome from a per-game cache record (ignores extra
    keys a caller may have stashed alongside the outcome fields)."""
    from dataclasses import fields

    names = {f.name for f in fields(GameOutcome)}
    return GameOutcome(**{k: v for k, v in rec.items() if k in names})


def _median(xs: list[int]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def play_completion_game(
    policy: MovePolicy,
    opponent,
    model_is_white: bool,
    *,
    max_plies: int | None = None,
    scorer: BlunderScorer | None = None,
) -> GameOutcome:
    """Play one full game under ``policy`` and record *where* it ended.

    Delegates the move loop to :func:`evaluate.play_policy_game` (the one shared
    game runner), then keeps the ply bookkeeping we report on: the forfeit-ply
    distribution, our "games are getting longer" progress signal. Pass a
    ``scorer`` to grade the model's own legal moves for blunders."""
    g = play_policy_game(
        policy, opponent, model_is_white, max_plies=max_plies, on_model_move=scorer
    )
    records = scorer.take_records() if scorer is not None else []
    scored, blunders, severe = scorer.take() if scorer is not None else (0, 0, 0)
    return GameOutcome(
        result=g.result, plies=g.plies, forfeit_ply=g.forfeit_ply,
        scored_moves=scored, blunders=blunders, severe_blunders=severe,
        model_moves=g.model_moves, fallback_moves=g.fallback_moves,
        moves=g.moves, model_is_white=g.model_is_white,
        move_records=records,
    )


@dataclass
class _LiveGame:
    """Bookkeeping for one game inside the lockstep concurrent runner."""

    board: chess.Board
    model_is_white: bool
    plies: int = 0
    model_moves: int = 0
    fallback_moves: int = 0
    outcome: GameOutcome | None = None
    scored_moves: int = 0
    blunders: int = 0
    severe_blunders: int = 0
    move_records: list[dict] = field(default_factory=list)


def _finish(g: _LiveGame) -> GameOutcome:
    """Map a naturally-terminated board to a GameOutcome (mirrors
    :func:`evaluate.play_policy_game`'s end-of-game handling)."""
    outcome = g.board.outcome()
    model_color = chess.WHITE if g.model_is_white else chess.BLACK
    moves = [m.uci() for m in g.board.move_stack]
    if outcome is None or outcome.winner is None:
        return GameOutcome(result="draw", plies=g.plies, forfeit_ply=None,
                           model_moves=g.model_moves, fallback_moves=g.fallback_moves,
                           moves=moves, model_is_white=g.model_is_white)
    won = outcome.winner == model_color
    return GameOutcome(result="win" if won else "loss", plies=g.plies, forfeit_ply=None,
                       model_moves=g.model_moves, fallback_moves=g.fallback_moves,
                       moves=moves, model_is_white=g.model_is_white)


def play_completion_games_lockstep(
    batch_policy: BatchMovePolicy,
    opponent,
    games: int,
    *,
    max_plies: int | None = None,
    concurrency: int = 8,
    progress_callback: Callable[[int, int], None] | None = None,
    scorer: BlunderScorer | None = None,
    game_cache: str | None = None,
    ckpt: str | None = None,
    owner_run: str | None = None,
) -> list[GameOutcome]:
    """Play ``games`` full games with the model's moves sampled **in batches**.

    Sequential benchmarking pays one network round-trip per ply per game -- the
    dominant wall-clock cost. Following Tinker's own throughput guidance (keep
    many sampling requests in flight), this runner steps up to ``concurrency``
    games in lockstep: every iteration it advances each live game one ply, and
    all games waiting on the *model* are answered by a single batched sampling
    call. Opponent (Stockfish) moves are played serially -- they're local and
    cheap. Game semantics are identical to the sequential path: forfeit on no
    legal move, ``max_plies`` ends a runaway game as a draw, colors alternate.

    ``game_cache`` (a JSONL path, keyed by checkpoint name via ``ckpt`` -- see
    :mod:`campaign_resume`) makes the run reboot-proof at *wave* granularity:
    each finished wave's outcomes are appended to disk, and a restarted run
    replays them and resumes at the first unplayed wave (colours stay aligned
    because game ``i`` always plays white iff ``i`` is even). Waves finish
    out of order internally, so records land only at wave boundaries; a
    partial trailing wave is discarded on resume.
    """
    all_games = [
        _LiveGame(board=chess.Board(), model_is_white=(i % 2 == 0)) for i in range(games)
    ]
    wave_size = max(1, concurrency)
    resume_at = 0
    if game_cache:
        raw = campaign_resume.load_bench_games(game_cache, ckpt)
        cached = raw[:games]
        # Only whole waves are ever appended, but be defensive: resume at the
        # last complete wave boundary (a shorter final wave is fine when it
        # completes the run).
        resume_at = len(cached) if len(cached) >= games else (
            len(cached) // wave_size) * wave_size
        if len(raw) > resume_at:
            # Stale records past the accepted prefix (a reboot mid-wave, or a
            # cache longer than this run): truncate them NOW, otherwise the
            # replayed wave appends after them and a later restart restores
            # the wrong games in their place.
            campaign_resume.rewrite_bench_games(game_cache, ckpt, cached[:resume_at])
        for i in range(resume_at):
            all_games[i].outcome = outcome_from_record(cached[i])
        if resume_at:
            print(f"  lockstep bench: resumed at game {resume_at + 1}/{games} "
                  f"({resume_at} cached games restored from {game_cache})")
            if progress_callback is not None:
                progress_callback(resume_at, games)
    for start in range(resume_at, games, wave_size):
        active = list(all_games[start : start + wave_size])
        while active:
            model_turn: list[_LiveGame] = []
            for g in active:
                if g.board.is_game_over():
                    g.outcome = _finish(g)
                elif max_plies is not None and g.plies >= max_plies:
                    g.outcome = GameOutcome(
                        result="draw", plies=g.plies, forfeit_ply=None,
                        model_moves=g.model_moves, fallback_moves=g.fallback_moves,
                        moves=[m.uci() for m in g.board.move_stack],
                        model_is_white=g.model_is_white,
                    )
                elif (g.board.turn == chess.WHITE) == g.model_is_white:
                    model_turn.append(g)
                else:
                    g.board.push(opponent(g.board))
                    g.plies += 1
            if model_turn:
                moves = batch_policy([g.board for g in model_turn])
                if len(moves) != len(model_turn):
                    raise RuntimeError(
                        f"batch policy returned {len(moves)} moves for "
                        f"{len(model_turn)} boards -- provider dropped requests?"
                    )
                for g, pm in zip(model_turn, moves):
                    if pm.forfeit or pm.move is None:
                        g.outcome = GameOutcome(
                            result="illegal", plies=g.plies, forfeit_ply=g.plies,
                            model_moves=g.model_moves, fallback_moves=g.fallback_moves,
                            moves=[m.uci() for m in g.board.move_stack],
                            model_is_white=g.model_is_white,
                        )
                    else:
                        if scorer is not None and pm.from_model:
                            scorer(g.board, pm.move)
                            g.move_records.extend(scorer.take_records())
                            scored, blunders, severe = scorer.take()
                            g.scored_moves += scored
                            g.blunders += blunders
                            g.severe_blunders += severe
                        g.board.push(pm.move)
                        g.plies += 1
                        g.model_moves += 1
                        if not pm.format_ok:
                            g.fallback_moves += 1
            active = [g for g in active if g.outcome is None]
            if progress_callback is not None:
                progress_callback(
                    sum(g.outcome is not None for g in all_games),
                    games,
                )
        # Wave finished: fold in the blunder counters, then persist the wave
        # (records land only at wave boundaries -- games inside a wave finish
        # out of order, but the wave as a whole is ordered by index).
        wave = all_games[start : start + wave_size]
        for g in wave:
            assert g.outcome is not None
            g.outcome.scored_moves = g.scored_moves
            g.outcome.blunders = g.blunders
            g.outcome.severe_blunders = g.severe_blunders
            g.outcome.move_records = g.move_records
        if game_cache:
            from dataclasses import asdict

            for g in wave:
                campaign_resume.append_bench_game(game_cache, ckpt, asdict(g.outcome),
                                                  owner_run=owner_run)
    return [g.outcome for g in all_games]  # type: ignore[misc]


def run_completion_benchmark(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    skill_level: int = 0,
    *,
    policy: MovePolicy | None = None,
    batch_policy: BatchMovePolicy | None = None,
    max_plies: int | None = None,
    concurrency: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    game_cache: str | None = None,
    ckpt: str | None = None,
    owner_run: str | None = None,
) -> CompletionReport:
    """Play ``games`` full games vs Stockfish ``skill_level`` (default 0),
    alternating colors for fairness, and aggregate the completion signal.

    Defaults to the strict *greedy* policy, run through the **concurrent
    lockstep runner** (games stepped in waves, model moves sampled in batches --
    the big wall-clock win). Pass a ``batch_policy`` (e.g.
    :func:`evaluate.sampled_batch_policy`) for a different batched policy, or a
    single-board ``policy`` (e.g. a value-harness policy) to fall back to the
    sequential one-game-at-a-time path. A ``max_plies`` cap ends a runaway
    (endlessly shuffling) game as a draw so eval never hangs.

    ``game_cache`` (a JSONL path) makes the bench reboot-proof: each finished
    game is appended to disk keyed by the checkpoint name (``ckpt`` -- see
    :mod:`campaign_resume`), and a restarted bench resumes at the first
    unplayed game (per game on the sequential path, per wave on the lockstep
    path). The cache is consumed when the bench lands."""
    opponent = stockfish_opponent(engine, skill_level)
    scorer = BlunderScorer(engine) if blunder_scoring_enabled() else None
    report = CompletionReport()
    if policy is None:
        if batch_policy is None:
            batch_policy = greedy_batch_policy(sampling_client, tokenizer, config)
        outcomes = play_completion_games_lockstep(
            batch_policy,
            opponent,
            games,
            max_plies=max_plies,
            concurrency=config.completion_concurrency if concurrency is None else concurrency,
            progress_callback=progress_callback,
            scorer=scorer,
            game_cache=game_cache,
            ckpt=ckpt,
            owner_run=owner_run,
        )
    else:
        outcomes = []
        start = 0
        if game_cache:
            cached = campaign_resume.load_bench_games(game_cache, ckpt)[:games]
            outcomes = [outcome_from_record(rec) for rec in cached]
            start = len(outcomes)
            if start:
                print(f"  bench: resumed at game {start + 1}/{games} "
                      f"({start} cached games restored from {game_cache})")
                if progress_callback is not None:
                    progress_callback(start, games)
        for i in range(start, games):
            outcome = play_completion_game(
                policy,
                opponent,
                model_is_white=(i % 2 == 0),
                max_plies=max_plies,
                scorer=scorer,
            )
            outcomes.append(outcome)
            if game_cache:
                from dataclasses import asdict

                campaign_resume.append_bench_game(game_cache, ckpt, asdict(outcome),
                                                  owner_run=owner_run)
            if progress_callback is not None:
                progress_callback(i + 1, games)
    if game_cache:
        # Bench landed; the per-game log is superseded and must not leak into
        # a future bench of a different checkpoint.
        campaign_resume.clear_bench_games(game_cache)
    for outcome in outcomes:
        report.games += 1
        report.game_plies.append(outcome.plies)
        report.add_outcome_blunders(outcome)
        report.add_outcome_conversion(outcome)
        report.model_moves += outcome.model_moves
        report.fallback_moves += outcome.fallback_moves
        report.game_fallback_shares.append(outcome.fallback_share)
        if outcome.result == "win":
            report.wins += 1
        elif outcome.result == "draw":
            report.draws += 1
        elif outcome.result == "illegal":
            report.forfeits += 1
            report.losses += 1
            if outcome.forfeit_ply is not None:
                report.forfeit_plies.append(outcome.forfeit_ply)
        else:
            report.losses += 1
    return report




def print_report(report: CompletionReport, skill_level: int, policy_label: str = "greedy") -> None:
    print(f"\n== Full-game completion vs Stockfish skill {skill_level} ({policy_label}) ==")
    print(f"  games          : {report.games}")
    print(
        f"  completion rate: {report.completion_rate:.0%}  "
        f"({report.games - report.forfeits}/{report.games} finished without forfeiting)"
    )
    print(
        f"  match score    : {report.score:.2f}  "
        f"(W{report.wins}/D{report.draws}/L{report.losses}, forfeits={report.forfeits})"
    )
    print(f"  avg game length: {report.avg_game_plies:.0f} plies")
    if report.fallback_moves:
        print(
            f"  fallback moves : {report.fallback_move_rate:.0%} of played moves "
            f"({report.fallback_moves}/{report.model_moves}) were rescued by the "
            f"last-legal-UCI scanner (format_ok=False); worst game: "
            f"{report.max_game_fallback_share:.0%}"
        )
    elif report.model_moves:
        print("  fallback moves : none -- every played move was a clean-format parse")
    if report.forfeit_plies:
        fp = sorted(report.forfeit_plies)
        print(
            f"  forfeit plies  : {fp}  "
            f"(min={fp[0]}, median={_median(fp):.0f}, max={fp[-1]})"
        )
    else:
        print("  forfeit plies  : none -- no forfeits this run")
    if report.scored_moves:
        print(
            f"  blunders       : {report.blunder_rate:.1%} of {report.scored_moves} "
            f"model moves lost >={BLUNDER_CP}cp; severe (>={SEVERE_BLUNDER_CP}cp): "
            f"{report.severe_blunder_rate:.1%} ({report.blunders}/{report.severe_blunders})"
        )
    if report.reached_winning or report.mate_in_one_offered:
        conv = (f"{report.conversion_rate:.0%}" if report.reached_winning else "n/a")
        mate = (f"{report.mate_conversion_rate:.0%}"
                if report.mate_in_one_offered else "n/a")
        print(
            f"  conversion     : {conv} of {report.reached_winning} winning games "
            f"won ({report.won_from_winning}); mate in one taken {mate} "
            f"({report.mate_in_one_played}/{report.mate_in_one_offered} plies)"
        )


def run_both_policies(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    skill_level: int = 0,
) -> tuple[CompletionReport, CompletionReport]:
    """Run the benchmark under BOTH the greedy and the shipped sampled policy so
    the two signals stay side by side. Returns ``(greedy_report, sampled_report)``."""
    greedy = run_completion_benchmark(
        sampling_client, tokenizer, engine, config, games, skill_level
    )
    sampled = run_completion_benchmark(
        sampling_client, tokenizer, engine, config, games, skill_level,
        batch_policy=sampled_batch_policy(sampling_client, tokenizer, config),
        max_plies=config.completion_max_plies,
    )
    return greedy, sampled


def sweep_sampling_budget(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    games: int,
    sample_counts: list[int],
    temperatures: list[float],
    skill_level: int = 0,
) -> list[tuple[int, float, CompletionReport]]:
    """Measure completion rate + match score across a grid of sample counts and
    temperatures, to find the cheapest setting that maximizes completion and
    record the honest, ChessLLM-comparable baseline. Returns one
    ``(n, temperature, report)`` per grid cell.

    A count of 1 at temperature 0 reproduces greedy; higher counts are the app's
    best-of-N legal vote. Non-greedy cells use the ``completion_max_plies`` safety
    cap so a runaway game can't hang the sweep."""
    results: list[tuple[int, float, CompletionReport]] = []
    print(f"\n== Sampling-budget sweep vs Stockfish skill {skill_level} ({games} games/cell) ==")
    print("   n   temp   completion   score   forfeits   avg_plies")
    for temp in temperatures:
        for n in sample_counts:
            greedy_cell = (n <= 1 and temp == 0.0)
            batch_policy = (
                greedy_batch_policy(sampling_client, tokenizer, config)
                if greedy_cell
                else sampled_batch_policy(
                    sampling_client, tokenizer, config, n_samples=n, temperature=temp
                )
            )
            report = run_completion_benchmark(
                sampling_client, tokenizer, engine, config, games, skill_level,
                batch_policy=batch_policy,
                max_plies=None if greedy_cell else config.completion_max_plies,
            )
            results.append((n, temp, report))
            print(
                f"  {n:>2}  {temp:>4.1f}   {report.completion_rate:>9.0%}   "
                f"{report.score:>5.2f}   {report.forfeits:>8}   "
                f"{report.avg_game_plies:>8.0f}"
            )
    return results


def _parse_grid(env: str, default: list[str], cast) -> list:
    raw = os.environ.get(env, "").strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()] if raw else default
    return [cast(p) for p in parts]


def benchmark_default(
    config: Config = CONFIG, games: int | None = None, skill_level: int = 0
) -> tuple[CompletionReport, CompletionReport]:
    """Load the best available checkpoint and run the benchmark under both the
    greedy and the shipped sampled policy, printing them side by side. With
    ``COMPLETION_SWEEP=1`` it also sweeps the sample count / temperature grid.
    Returns ``(greedy_report, sampled_report)``."""
    games = games or config.completion_games
    sampling_client, _ = load_sampling_client(config)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, config, games, skill_level
        )
        print_report(greedy, skill_level, policy_label="greedy")
        n, t = config.eval_sampled_samples, config.eval_sampled_temperature
        print_report(sampled, skill_level, policy_label=f"sampled: best-of-{n} legal @ T={t}")

        if os.environ.get("COMPLETION_SWEEP") == "1":
            sample_counts = _parse_grid("COMPLETION_SWEEP_SAMPLES", ["1", "4", "8", "16"], int)
            temperatures = _parse_grid(
                "COMPLETION_SWEEP_TEMPS", [str(config.eval_sampled_temperature)], float
            )
            sweep_sampling_budget(
                sampling_client, tokenizer, engine, config, games,
                sample_counts, temperatures, skill_level,
            )
    return greedy, sampled


def main(config: Config = CONFIG) -> None:
    benchmark_default(config)


if __name__ == "__main__":
    main()
