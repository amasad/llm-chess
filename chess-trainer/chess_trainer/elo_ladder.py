"""
elo_ladder -- an Elo number the chess papers can be compared against
--------------------------------------------------------------------

Every chess-LLM paper reports **Elo** (ChessLLM: 1788; ChessBench similar), but
our benchmarks report completion / match rates against a single Stockfish skill
level -- a number nobody outside this project can place on a scale. This module
adds the missing scoreboard: play the engine against Stockfish at *calibrated*
strengths and fit a single rating.

Three design decisions matter, and each is easy to get wrong:

* **Calibrated opponents, not skill levels.** Stockfish's ``Skill Level`` knob
  (0-20) is NOT a calibrated scale -- nobody can tell you what "skill 3" means in
  Elo. Its ``UCI_LimitStrength`` + ``UCI_Elo`` options *are* calibrated
  (1320-3190 on Stockfish 16): the engine deliberately plays at the requested
  rating. We ladder over ~4 such levels, ~50 games each, colors alternated.

* **Score the policy we ship.** The policy comes from the same shared factory
  the webapp serves (``engine_policy.shipped_config()``, task #500): terse
  engines play the always-score argmax with opening variance, CoT-style
  engines the best-of-N legal vote, each with its fallback so a game never
  stalls. That policy -- not plain greedy, not forfeit-on-illegal -- is what a
  player faces. To keep the harness from hiding model regressions, every game
  records how often the fallback fired, each level reports **honest
  completions** (games where it never fired), and RANDOM-move substitutions
  are counted separately from model-derived rescue moves: a fit built on
  random-fallback play is flagged SUSPECT rather than published as model Elo
  (the honest-rating floor, mirroring the legal-rate plausibility floor). The
  raw greedy/sampled completion numbers (from the standard benchmark) remain
  the training progress signal; this Elo is the long-run scoreboard.

* **An honest fit.** One logistic fit across levels turns per-level scores into
  a rating: the expected score against an opponent rated ``E`` for a model rated
  ``R`` is ``1 / (1 + 10^((E - R)/400))``. We maximise the binomial
  log-likelihood over ``R`` and take the ~95% confidence interval from the
  likelihood curve. If the engine scores ~0 even at the lowest calibrated level,
  we report "< 1320" honestly rather than extrapolating below the ladder.

Expectation setting: until raw completion is much higher, this number will be
*low* -- an engine that needs the fallback to finish games is donating moves to
a random-move player mid-game. That is fine. The point is a stable, literature-
comparable scoreboard that can only be climbed by real strength.

Run it under a workflow (disarmed launcher), never as a backgrounded shell::

    ELO_CHECKPOINT_ID=rl-fc3dca2a ELO_GAMES=50 \
    PYTHONPATH=chess-trainer python -m chess_trainer.elo_ladder

Env:
  ELO_CHECKPOINT_ID  registry id to rate (looked up for its sampler_path)
  ELO_SAMPLER        raw sampler path (overrides ELO_CHECKPOINT_ID's lookup)
  ELO_LEVELS         comma-separated rungs: UCI_Elo numbers and/or calibrated
                     weak-rung names (default sf-n2,sf-n16,1320,1500,1700,1900)
  ELO_GAMES          games per level (default 50)
  ELO_THINK_TIME     opponent seconds per move (default 0.05, like skill_move)
  ELO_EXTEND         reuse a checkpoint's recorded levels, playing only new
                     rungs and re-fitting across all (default 1; 0 = replay all)
  ELO_EARLY_STOP     1 (default): stop climbing after ELO_STOP_RUNGS
                     consecutive rungs at or below ELO_STOP_SCORE -- higher
                     rungs are recorded as "not played -- below threshold"
                     and the rating is fitted from the rungs played (verified
                     to move the fit <5 Elo on stored full ladders); 0 forces
                     the full sweep for a model expected to be strong
  ELO_STOP_SCORE     shutout threshold per rung (default 0.05)
  ELO_STOP_RUNGS     consecutive shutout rungs before stopping (default 2)
  ELO_SF_THREADS     Stockfish threads for this lane (default 1) -- the knob
                     ``elo_lanes`` uses to keep concurrent ladders inside one
                     machine budget
  RUN_ID             run-status doc name (default elo_<checkpoint id>)

Several checkpoints at once (A/B, campaign arms): ``elo_lanes`` fans these
runs out under a shared core budget and compares the arms in one command.

One-off rung calibration (writes artifacts/elo_calibration.json)::

    PYTHONPATH=chess-trainer python -m chess_trainer.elo_ladder calibrate
"""

from __future__ import annotations

import math
import json
import os
import random
from dataclasses import dataclass, field

import chess

from chess_trainer.config import CONFIG
from chess_trainer import checkpoints
from chess_trainer import stockfish_engine as sf
from chess_trainer.evaluate import BatchMovePolicy, sampled_batch_policy
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.run_status import RunStatus

# Stockfish 16's calibrated range. Below UCI_ELO_MIN the option simply does not
# go -- which is exactly why the fit must say "< 1320" instead of extrapolating.
UCI_ELO_MIN = 1320
UCI_ELO_MAX = 3190

# --------------------------------------------------------------------------- #
# Sub-1320 rungs: Stockfish's UCI_Elo floor is 1320 and node starvation does
# NOT weaken it (first-iteration bestmove is strong), so weaker opponents mix
# random legal moves into Skill Level 0 under a hard node cap. Each rung's
# rating comes from a chained calibration match (see ``calibrate``) written to
# elo_calibration.json -- the ladder refuses to field an uncalibrated rung.
# --------------------------------------------------------------------------- #
WEAK_RUNGS: dict[str, dict] = {
    "sfmix-10": {"skill": 0, "nodes": 16, "p_random": 0.10},
    "sfmix-20": {"skill": 0, "nodes": 16, "p_random": 0.20},
}
# (rung, anchor) pairs, calibrated in order: the first anchors on UCI_Elo 1320,
# each later rung anchors on the previously fitted one.
CALIBRATION_CHAIN: list[tuple[str, str]] = [
    ("sfmix-10", "1320"),
    ("sfmix-20", "sfmix-10"),
]
CALIBRATION_PATH = os.path.join("chess-trainer", "artifacts", "elo_calibration.json")
# 2100/2300 rungs (task #425): UCI_Elo is native above 1320, and the road to
# the 2000-Elo goal needs measurable headroom above the 1900 rung.
DEFAULT_LEVELS = "sfmix-20,sfmix-10,1320,1500,1700,1900,2100,2300"
_WEAK_RNG = random.Random()


# --------------------------------------------------------------------------- #
# Calibrated opponent
# --------------------------------------------------------------------------- #
def elo_move(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    elo: int,
    think_time: float = 0.05,
) -> chess.Move:
    """Pick a move at a *calibrated* strength via ``UCI_LimitStrength``/``UCI_Elo``.

    The twin of :func:`stockfish_engine.skill_move`, but on the calibrated
    scale: Stockfish deliberately plays like a player of the requested rating.
    We configure, move, and (politely) reset so a shared engine handle is never
    left weakened for the next caller.
    """
    elo = max(UCI_ELO_MIN, min(UCI_ELO_MAX, int(elo)))
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
    try:
        result = engine.play(board, chess.engine.Limit(time=think_time))
        assert result.move is not None
        return result.move
    finally:
        engine.configure({"UCI_LimitStrength": False})


def elo_opponent(engine, elo: int, think_time: float = 0.05):
    """Opponent factory on the calibrated ladder (mirrors ``stockfish_opponent``)."""
    return lambda board: elo_move(engine, board, elo, think_time)

def weak_move(engine: chess.engine.SimpleEngine, board: chess.Board, rung: str) -> chess.Move:
    """Move for a named sub-1320 rung: random-legal with ``p_random``, else
    Skill Level 0 under a hard node cap."""
    spec = WEAK_RUNGS[rung]
    if _WEAK_RNG.random() < spec.get("p_random", 0.0):
        return _WEAK_RNG.choice(list(board.legal_moves))
    engine.configure({"Skill Level": spec["skill"]})
    try:
        result = engine.play(board, chess.engine.Limit(nodes=spec["nodes"]))
        assert result.move is not None
        return result.move
    finally:
        engine.configure({"Skill Level": 20})
@dataclass
class LadderOutcome:
    """One full game under the shipped policy, with the harness kept honest:
    ``fallback_fires`` counts the model plies where the policy produced no
    move and the fallback moved instead. ``random_fires`` (task #500) is the
    subset of those where the substitute was a RANDOM legal move -- the
    harness playing instead of the model. A model-derived rescue fire is the
    shipped degrade path; a random fire is not model strength at all, and
    ratings built on random-fire games get flagged by the honest-rating
    floor. ``honest`` means no fallback of either kind ever fired."""

    result: str  # "win" | "draw" | "loss"
    plies: int
    model_plies: int
    fallback_fires: int
    random_fires: int = 0   # default keeps older callers/tests constructing by kwargs

    @property
    def honest(self) -> bool:
        return self.fallback_fires == 0


@dataclass
class _LiveGame:
    board: chess.Board
    model_is_white: bool
    plies: int = 0
    model_plies: int = 0
    fallback_fires: int = 0
    random_fires: int = 0
    outcome: LadderOutcome | None = None


def _finish(g: _LiveGame, result: str | None = None) -> LadderOutcome:
    if result is None:
        outcome = g.board.outcome()
        model_color = chess.WHITE if g.model_is_white else chess.BLACK
        if outcome is None or outcome.winner is None:
            result = "draw"
        else:
            result = "win" if outcome.winner == model_color else "loss"
    return LadderOutcome(
        result=result,
        plies=g.plies,
        model_plies=g.model_plies,
        fallback_fires=g.fallback_fires,
        random_fires=g.random_fires,
    )


def _held_out_openings() -> list[list[str]] | None:
    """Optional frozen opening set (``ELO_OPENINGS`` = JSON file with an
    ``openings`` list of UCI histories). Game ``i`` starts from opening
    ``i // 2`` with colours alternating, so every history is played once with
    each colour. Unset means the standard start position, as before."""
    path = os.environ.get("ELO_OPENINGS", "").strip()
    if not path:
        return None
    import json

    with open(path) as f:
        return [row["history_uci"] for row in json.load(f)["openings"]]


def _opening_board(openings, i: int) -> chess.Board:
    board = chess.Board()
    if openings:
        for uci in openings[(i // 2) % len(openings)]:
            board.push_uci(uci)
    return board


def play_ladder_games(
    batch_policy: BatchMovePolicy,
    opponent,
    games: int,
    *,
    max_plies: int,
    concurrency: int = 8,
    rng: random.Random | None = None,
    on_progress=None,
    rescue=None,
) -> list[LadderOutcome]:
    """Play ``games`` full games under the **shipped app policy**.

    Same lockstep-concurrency shape as
    :func:`completion_benchmark.play_completion_games_lockstep` (all games
    waiting on the model are answered by one batched sampling call), with one
    deliberate semantic difference: when the vote produces no legal move the
    game does **not** forfeit -- the fallback moves and the fire is counted,
    exactly like the webapp's ``_engine_move``. When ``rescue`` (a
    ``board -> Move`` callable) is given, the fallback is the constrained
    argmax-legal rescue (deterministic, model-derived); otherwise it is a
    random legal move. Either way the fire is counted identically. Games therefore end
    only by real termination or the runaway ``max_plies`` cap (scored a draw).
    """
    rng = rng or random.Random(0)
    openings = _held_out_openings()
    all_games = [
        _LiveGame(board=_opening_board(openings, i), model_is_white=(i % 2 == 0))
        for i in range(games)
    ]
    done = 0
    wave_size = max(1, concurrency)
    for start in range(0, games, wave_size):
        active = list(all_games[start : start + wave_size])
        while active:
            model_turn: list[_LiveGame] = []
            for g in active:
                if g.board.is_game_over():
                    g.outcome = _finish(g)
                elif g.plies >= max_plies:
                    g.outcome = _finish(g, result="draw")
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
                        # The shipped fallback: rescue if available, else
                        # random-legal; count the fire either way. Random
                        # substitutions are ALSO counted separately (task
                        # #500): a rescue move is model-derived, a random
                        # move is the harness playing instead of the model,
                        # and the Elo fit refuses to pass one off as model
                        # strength (see honest_rating_suspect).
                        fb = None
                        if rescue is not None:
                            try:
                                fb = rescue(g.board)
                            except Exception as exc:  # degrade, never crash a rung
                                print(f"  rescue failed, playing random-legal: {exc}")
                        if fb is None:
                            fb = rng.choice(list(g.board.legal_moves))
                            g.random_fires += 1
                        g.board.push(fb)
                        g.fallback_fires += 1
                    else:
                        g.board.push(pm.move)
                    g.plies += 1
                    g.model_plies += 1
            newly_done = [g for g in active if g.outcome is not None]
            if newly_done and on_progress:
                done += len(newly_done)
                on_progress(done)
            active = [g for g in active if g.outcome is None]
    return [g.outcome for g in all_games]  # type: ignore[misc]


@dataclass
class LevelReport:
    """One rung of the ladder, aggregated. Forfeits cannot happen under the
    shipped policy (the fallback moves instead), so W/D/L covers every game;
    the honesty accounting is what keeps the harness from hiding regressions."""

    opponent_elo: int
    opponent: str | None = None    # named sub-1320 rung, if not a UCI_Elo level
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    fallback_games: int = 0        # games where the fallback fired at least once
    fallback_fires: int = 0        # total fires across all games
    random_fires: int = 0          # fires where a RANDOM move substituted (task #500)
    random_fallback_games: int = 0  # games with at least one random substitution
    model_plies: int = 0           # total model moves (fire-rate denominator)
    honest_completions: int = 0    # games finished without a single fire
    game_plies: list[int] = field(default_factory=list)

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else float("nan")

    @property
    def fallback_fire_rate(self) -> float:
        """Fires per model move -- how often the harness, not the model, moved."""
        return self.fallback_fires / self.model_plies if self.model_plies else float("nan")

    def as_metrics(self) -> dict:
        return {
            **({"opponent": self.opponent} if self.opponent else {}),
            "opponent_elo": self.opponent_elo,
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "score": round(self.score, 4),
            "fallback_games": self.fallback_games,
            "fallback_fire_rate": round(self.fallback_fire_rate, 4),
            "random_fires": self.random_fires,
            "random_fallback_games": self.random_fallback_games,
            "honest_completions": self.honest_completions,
            "avg_game_plies": round(sum(self.game_plies) / len(self.game_plies), 1)
            if self.game_plies
            else 0,
        }


def aggregate_level(
    opponent_elo: int, outcomes: list[LadderOutcome], opponent: str | None = None
) -> LevelReport:
    rep = LevelReport(opponent_elo=opponent_elo, opponent=opponent)
    for o in outcomes:
        rep.games += 1
        rep.game_plies.append(o.plies)
        if o.result == "win":
            rep.wins += 1
        elif o.result == "draw":
            rep.draws += 1
        else:
            rep.losses += 1
        rep.model_plies += o.model_plies
        rep.fallback_fires += o.fallback_fires
        rep.random_fires += getattr(o, "random_fires", 0)
        if getattr(o, "random_fires", 0):
            rep.random_fallback_games += 1
        if o.fallback_fires:
            rep.fallback_games += 1
        else:
            rep.honest_completions += 1
    return rep


# --------------------------------------------------------------------------- #
# Honest-rating floor (task #500)
# --------------------------------------------------------------------------- #
DEFAULT_HONEST_FLOOR = 0.30


def honest_floor() -> float:
    """Minimum fraction of fitted games that must be free of RANDOM-move
    substitution before the fitted rating is published unflagged.

    The ladder never forfeits: when the policy produces nothing, a fallback
    moves instead (the constrained rescue when the policy has one, else a
    random legal move). A rescue move is model-derived -- it IS the shipped
    degrade path -- but a random move is the harness playing instead of the
    model. An engine whose policy fails every ply still climbs to a
    random-mover rating, and before this floor the fit published that as
    model Elo with only a fine-print fallback count. Mirrors the legal-rate
    plausibility floor (``run_status.legality_floor``): flag at the choke
    point, keep the numbers, make the flag survive into every consumer.

    ``ELO_HONEST_FLOOR`` overrides (0 disables)."""
    raw = os.environ.get("ELO_HONEST_FLOOR", "").strip()
    try:
        return float(raw) if raw else DEFAULT_HONEST_FLOOR
    except ValueError:
        print(f"ELO_HONEST_FLOOR={raw!r} is not a number -- "
              f"using default {DEFAULT_HONEST_FLOOR}")
        return DEFAULT_HONEST_FLOOR


def honest_completion_summary(level_metrics: list[dict]) -> dict:
    """Aggregate the random-substitution accounting across fitted levels.

    Levels stored before the random/rescue split lack
    ``random_fallback_games``; for those ``fallback_games`` stands in. That is
    exact for always-score and vote ladders (neither has a rescue, so every
    fire WAS a random substitution) and merely conservative for stored
    greedy+rescue rungs -- flagging too eagerly is the safe direction for a
    plausibility floor."""
    total = 0
    random_games = 0
    for l in level_metrics:
        games = int(l.get("games") or 0)
        if not games:
            continue  # skipped rungs carry no games and no evidence
        total += games
        rg = l.get("random_fallback_games")
        if rg is None:
            rg = l.get("fallback_games") or 0
        random_games += int(rg)
    return {
        "games": total,
        "random_fallback_games": random_games,
        "honest_completion_rate": (
            round((total - random_games) / total, 4) if total else None
        ),
    }


def honest_rating_suspect(
    level_metrics: list[dict], floor: float | None = None
) -> str | None:
    """Reason string when the fitted rating rests on harness play, else None.

    The *model's* fallback contaminating its own rating is what's flagged
    here; the deliberate random-move mixing inside sub-1320 OPPONENT rungs
    (``weak_move``) is calibration of the opponent and is not touched."""
    if floor is None:
        floor = honest_floor()
    if floor <= 0:
        return None
    s = honest_completion_summary(level_metrics)
    rate = s["honest_completion_rate"]
    if s["games"] and rate is not None and rate < floor:
        return (
            f"honest-completion rate {rate:.0%} is below the floor "
            f"{floor:.0%}: {s['random_fallback_games']}/{s['games']} fitted "
            "games contain random-move substitution (the harness moved when "
            "the policy produced nothing), so the fitted Elo rates fallback "
            "play, not the model. ELO_HONEST_FLOOR=0 disables this floor."
        )
    return None


# --------------------------------------------------------------------------- #
# The logistic Elo fit
# --------------------------------------------------------------------------- #
def _expected_score(rating: float, opponent_elo: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, (opponent_elo - rating) / 400.0))


def _log_likelihood(rating: float, levels: list[tuple[int, int, float]]) -> float:
    """Binomial log-likelihood of the observed per-level scores at ``rating``.

    Each level contributes ``score`` "wins" out of ``games`` trials (a draw is
    half a win -- the standard reduction), with success probability given by the
    Elo logistic. Probabilities are clamped away from 0/1 so a shutout level
    stays finite (its information lives in *how* fast the likelihood falls)."""
    ll = 0.0
    for opp, n, s in levels:
        p = min(1.0 - 1e-9, max(1e-9, _expected_score(rating, opp)))
        ll += s * math.log(p) + (n - s) * math.log(1.0 - p)
    return ll


@dataclass
class EloFit:
    """The fitted rating with its ~95% CI, plus the honesty flags: when the
    data cannot support a two-sided estimate we say so instead of extrapolating."""

    elo: float | None
    ci_low: float | None
    ci_high: float | None
    below_floor: bool  # scored ~0 even at the lowest level: report "< min level"
    above_ceiling: bool  # scored ~max even at the highest level
    display: str

    def as_metrics(self) -> dict:
        m: dict = {"display": self.display}
        if self.elo is not None:
            m["elo"] = round(self.elo)
        if self.ci_low is not None:
            m["ci_low"] = round(self.ci_low)
        if self.ci_high is not None:
            m["ci_high"] = round(self.ci_high)
        if self.below_floor:
            m["below_floor"] = True
        if self.above_ceiling:
            m["above_ceiling"] = True
        return m


# The fit scans a rating grid rather than doing calculus: the likelihood is
# smooth and one-dimensional, a 1-Elo grid is far below the noise floor of a
# few hundred games, and a scan makes the profile-likelihood CI trivial.
_GRID_LO, _GRID_HI = 0, 4000
# chi^2(1, 0.95)/2 -- the standard profile-likelihood drop for a 95% CI.
_CI_DROP = 1.92


def fit_elo(levels: list[tuple[int, int, float]]) -> EloFit:
    """Fit one rating from ``(opponent_elo, games, score)`` rungs.

    * Maximum-likelihood estimate over a 1-Elo grid.
    * ~95% CI from the profile likelihood (all ratings within ``_CI_DROP`` of
      the max) -- this is the "confidence interval from binomial noise".
    * **No extrapolation past the ladder**: a total shutout (score 0
      everywhere) means the data only says "weaker than the easiest opponent",
      so we report ``< min_level`` with no point estimate; a clean sweep
      likewise reports ``> max_level``.
    """
    levels = [(int(o), int(n), float(s)) for o, n, s in levels if n > 0]
    if not levels:
        raise ValueError("fit_elo needs at least one level with games > 0")
    min_level = min(o for o, _, _ in levels)
    max_level = max(o for o, _, _ in levels)
    total_score = sum(s for _, _, s in levels)
    total_games = sum(n for _, n, _ in levels)

    if total_score <= 0:
        return EloFit(
            elo=None, ci_low=None, ci_high=None,
            below_floor=True, above_ceiling=False,
            display=f"< {min_level}",
        )
    if total_score >= total_games:
        return EloFit(
            elo=None, ci_low=None, ci_high=None,
            below_floor=False, above_ceiling=True,
            display=f"> {max_level}",
        )

    best_r, best_ll = _GRID_LO, -math.inf
    lls: list[float] = []
    for r in range(_GRID_LO, _GRID_HI + 1):
        ll = _log_likelihood(float(r), levels)
        lls.append(ll)
        if ll > best_ll:
            best_r, best_ll = r, ll

    in_ci = [r for r, ll in zip(range(_GRID_LO, _GRID_HI + 1), lls) if ll >= best_ll - _CI_DROP]
    ci_low, ci_high = float(in_ci[0]), float(in_ci[-1])

    # A point estimate below the weakest fielded opponent is extrapolation --
    # the logistic model is doing the talking, not any opponent we actually
    # fielded. Keep the fit (it is the best summary of the data) but flag it in
    # the display so nobody quotes "Elo 900" as if a 900-rated opponent
    # existed. With the calibrated sub-1320 rungs on the ladder, the floor is
    # theirs, not Stockfish's 1320 -- fits that used to be flagged now land
    # inside the ladder.
    display = f"{best_r} (95% CI {ci_low:.0f}-{ci_high:.0f})"
    below = best_r < min_level
    if below:
        display = f"{best_r} (95% CI {ci_low:.0f}-{ci_high:.0f}; below the {min_level} calibration floor)"
    return EloFit(
        elo=float(best_r), ci_low=ci_low, ci_high=ci_high,
        below_floor=below, above_ceiling=False, display=display,
    )


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _resolve() -> tuple[str, str | None]:
    """Resolve the sampler path (and registry id, if any) to rate."""
    raw = os.environ.get("ELO_SAMPLER", "").strip()
    ckpt_id = os.environ.get("ELO_CHECKPOINT_ID", "").strip() or None
    if raw:
        return raw, ckpt_id
    if not ckpt_id:
        raise SystemExit("set ELO_CHECKPOINT_ID=<registry id> or ELO_SAMPLER=<path>")
    entry = checkpoints.get_checkpoint(ckpt_id)
    if not entry:
        raise SystemExit(f"checkpoint id not found in registry: {ckpt_id}")
    if entry.get("archived"):
        # Exact-id targeting deliberately still works on archived entries;
        # just make it loud so re-rating a retired lane is never silent.
        print(
            f"NOTICE: {ckpt_id} is ARCHIVED"
            + (f" ({entry.get('archived_reason')})" if entry.get("archived_reason") else "")
            + " -- rating it anyway because it was explicitly targeted."
        )
    path = entry.get("sampler_path")
    if not path:
        raise SystemExit(f"registry entry {ckpt_id} has no sampler_path")
    # Rate the checkpoint on the prompt format it was trained on (task #437).
    from chess_trainer import chess_core

    if chess_core.set_perception_from_entry(entry):
        print(f"  prompt format: perception block ON for {ckpt_id}")
    return path, ckpt_id


def _make_client(path: str):
    """Build a sampling client for an explicit sampler path, provider-checked.

    The batched sampling the ladder relies on routes through ``provider_io``'s
    *global* provider binding, so the launcher must run with a matching
    ``CHESS_PROVIDER`` -- we verify instead of silently sampling a base model."""
    from chess_trainer.provider_io import PROVIDER, is_fireworks_path, is_river_path

    if is_fireworks_path(path):
        if PROVIDER != "fireworks":
            raise SystemExit(
                "fireworks:// checkpoint: run with CHESS_PROVIDER=fireworks "
                "(batched sampling routes through the global provider)"
            )
        from chess_trainer.fireworks_io import FireworksSamplingClient, resolve_model_for_path

        return FireworksSamplingClient(model=resolve_model_for_path(path))
    if is_river_path(path):
        raise SystemExit("river:// checkpoints are not supported by the Elo ladder yet")
    if PROVIDER != "tinker":
        raise SystemExit(
            f"tinker:// checkpoint: run with CHESS_PROVIDER=tinker (got {PROVIDER})"
        )
    from chess_trainer.tinker_io import ResilientSamplingClient

    # Resilient wrapper: a hung sampling session gets a watchdog timeout +
    # automatic session recreation instead of freezing the bench mid-half.
    return ResilientSamplingClient(model_path=path)

@dataclass
class _Rung:
    """One rung to field: a UCI_Elo number or a named calibrated weak rung."""

    key: str            # "1500" or "sf-n16" -- identity for merge/skip
    elo: int            # rating used by the fit (calibrated for weak rungs)
    name: str | None    # weak-rung name, None for UCI_Elo levels


def _regenerate_learn_content() -> None:
    """Rebuild the learn site's generated content after a rating lands.

    The walkthrough's Elo scoreboard is rendered from the checkpoint registry
    by ``artifacts/learn/scripts/content-gen.mjs`` -- rerunning it here means
    the scoreboard never lags a fresh ladder result. Best-effort: a missing
    node or a generator bug must not fail a finished (and expensive) ladder
    run, so failures are printed loudly instead of raised.
    """
    import subprocess

    script = os.path.join("artifacts", "learn", "scripts", "content-gen.mjs")
    if not os.path.exists(script):
        print(f"learn content-gen: {script} not found -- skipping regeneration.")
        return
    try:
        out = subprocess.run(
            ["node", script], capture_output=True, text=True, timeout=300
        )
        if out.returncode == 0:
            print(f"learn content-gen: {out.stdout.strip() or 'regenerated.'}")
        else:
            print(
                "learn content-gen FAILED (scoreboard may lag; rerun "
                f"`node {script}` by hand): {out.stderr.strip()[-2000:]}"
            )
    except Exception as e:  # noqa: BLE001 -- best-effort by design
        print(f"learn content-gen FAILED (rerun `node {script}` by hand): {e}")


def _is_terse_config() -> bool:
    """Does the run's config use the terse prompt format (rescue-capable)?"""
    return not (CONFIG.rl_cot or CONFIG.native_thinking
                or CONFIG.dense_cot or CONFIG.pick_format)


def _shipped_policy_label(terse: bool | None = None) -> str:
    """The label of the shipped policy this ladder run measures. Terse engines
    ship the always-score argmax (ARGMAX_EVERY_MOVE_VERDICT.md; the same
    ENGINE_ALWAYS_SCORE switch the webapp reads, so the ladder can never rate
    a policy the app doesn't play). With the switch off they ship greedy +
    the constrained argmax-legal rescue (task #246). CoT-style engines still
    ship the vote with the random-legal fallback. Stored rungs recorded under
    a different label are discarded, never mixed (see _existing_levels).

    ``terse`` overrides the CONFIG-derived format detection so callers that
    know a checkpoint's format (e.g. the webapp, from its registry stage) can
    ask "what would the ladder measure *today* for this checkpoint?".

    Terse labels carry the live finishing-guard set (task #386): the guards
    change which move gets played, so a rating earned under a different safety
    net is a different rating and must be replayed, not reused. Two-ply search
    (task #439) and the multi-checkpoint ensemble (task #440) are carried the
    same way and for the same reason -- a searched or ensembled rating and a
    single-model one-ply rating are different ratings. Opening variance
    (task #500) is carried too: the webapp has shipped it since task #326
    while the ladder silently rated pure argmax, so always-score ratings
    recorded without it are stale against the shipped app and replay."""
    if terse is None:
        terse = _is_terse_config()
    if terse:
        from chess_trainer.engine_policy import opening_variance_enabled
        from chess_trainer.ensemble import ensemble_policy_label
        from chess_trainer.evaluate import (
            ALWAYS_SCORE_POLICY_LABEL,
            always_score_enabled,
            finishing_guard_label,
        )
        from chess_trainer.search import search_policy_label

        extra = (f"{finishing_guard_label()}{ensemble_policy_label()}"
                 f"{search_policy_label()}")
        if always_score_enabled():
            ov = " + opening variance" if opening_variance_enabled() else ""
            return f"shipped {ALWAYS_SCORE_POLICY_LABEL}{ov}{extra}"
        return ("shipped greedy (1 sample @ T=0) + "
                "constrained argmax-legal rescue fallback" + extra)
    n, t = CONFIG.eval_sampled_samples, CONFIG.eval_sampled_temperature
    return f"shipped vote (best-of-{n} legal @ T={t}) + random-legal fallback"


def shipped_policy_label_for_stage(stage: str | None) -> str:
    """The *current* shipped-policy label a checkpoint with this registry stage
    would be measured under if the ladder ran today. Terse checkpoints ship
    greedy + the constrained argmax-legal rescue; reasoning-style checkpoints
    (CoT / dense / R1-Zero) still ship the vote. The webapp compares this
    against a stored ladder's recorded ``policy`` to flag stale ratings."""
    s = (stage or "").lower()
    terse = not ("cot" in s or "dense" in s or "r1z" in s)
    return _shipped_policy_label(terse=terse)


def _persist_result(path: str, payload: dict) -> None:
    """Atomically publish a campaign-owned ladder result."""
    write_json_atomic(path, payload)


def main() -> None:
    # Serving-side guard arm (task #386): rate a named finishing-guard
    # configuration instead of the live defaults. Applied first -- it changes
    # the policy label, which keys both the rung cache and the registry's
    # recorded levels, so an arm never reuses another arm's rungs.
    arm = os.environ.get("ELO_GUARD_ARM", "").strip()
    if arm:
        from chess_trainer.evaluate import apply_guard_arm

        env = apply_guard_arm(arm)
        print(f"Guard arm {arm!r}: "
              + " ".join(f"{k}={v}" for k, v in sorted(env.items())))

    # Task #441: rate the phase router as a policy. There is no single
    # checkpoint behind it, so it gets a synthetic sampler label (which keys
    # the rung cache), no registry id (a router is not a checkpoint and must
    # never annotate one), and a policy label of its own -- rungs played by a
    # router are not exchangeable with rungs played by one set of weights.
    router_spec = os.environ.get("ELO_PHASE_ROUTER", "").strip()
    router = None
    if router_spec:
        from chess_trainer import phase_router

        spec = phase_router.parse_spec(router_spec)
        router = phase_router.RoutedClients(spec)
        sampler_path, checkpoint_id = f"phase-router:{spec.encode()}", None
    else:
        sampler_path, checkpoint_id = _resolve()
    rungs = _parse_levels(os.environ.get("ELO_LEVELS", DEFAULT_LEVELS))
    games = int(os.environ.get("ELO_GAMES", "50"))
    think_time = float(os.environ.get("ELO_THINK_TIME", "0.05"))
    run_id = os.environ.get("RUN_ID") or (
        "elo_phase_router" if router is not None else f"elo_{checkpoint_id or 'adhoc'}"
    )
    if arm and not run_id.endswith(f"_{arm}"):
        run_id = f"{run_id}_{arm}"  # own status doc + own rung cache

    native_model = (sampler_path[len("native:"):] if sampler_path.startswith("native:")
                    else None)
    policy_label = _shipped_policy_label()
    if native_model:
        from chess_trainer import native_ladder_policy

        policy_label = native_ladder_policy.policy_label(native_model)
        checkpoint_id = None  # never annotate the Qwen registry with a native rating
    if router is not None:
        policy_label = f"{policy_label} + phase-router"
    if os.environ.get("ELO_OPENINGS", "").strip():
        # A rung played from frozen openings is a different measurement from
        # one played from the start position: never mix them in the cache.
        policy_label += f" + openings {os.path.basename(os.environ['ELO_OPENINGS'].strip())}"
    existing = _existing_levels(checkpoint_id, policy_label)

    # Per-rung resume cache: the registry annotation only lands when the
    # WHOLE ladder finishes, so a mid-run process death (platform reap,
    # workflow restart) used to throw away every completed rung of the
    # session. Each finished rung is appended to a JSONL sidecar keyed by
    # checkpoint name; a relaunch replays cached rungs (same policy only)
    # and plays just the missing ones. Consumed when the ladder lands.
    from chess_trainer import campaign_resume

    rung_cache = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "artifacts", "runs",
        f"{run_id}.rungs.jsonl",
    ))
    cached_rungs = load_cached_rungs(rung_cache, sampler_path, policy_label)
    for key, lvl in cached_rungs.items():
        existing.setdefault(key, lvl)

    kept = [existing[r.key] for r in rungs if r.key in existing]
    to_play = [r for r in rungs if r.key not in existing]
    early_stop, stop_score, stop_rungs = early_stop_settings()
    if early_stop:
        # Climb in opponent-strength order so "clearly out of its depth" is
        # well-defined regardless of ELO_LEVELS token order.
        to_play = sorted(to_play, key=lambda r: r.elo)
    if cached_rungs:
        print(f"  resumed: {sorted(cached_rungs)} restored from {rung_cache}")

    print(f"Elo ladder: {games} games/level vs {[r.key for r in rungs]}")
    if kept:
        print(f"  reusing recorded levels: {[l.get('opponent') or l.get('opponent_elo') for l in kept]}")
    print(f"  sampler: {sampler_path}")

    calib = load_calibration()
    rs = RunStatus(run_id, kind="bench", total_steps=max(1, len(to_play) * games))
    # Inference price of the policy under test (task #439): a rating earned at
    # 4x the scoring calls is a price, not a free win, so the ladder meters
    # calls/tokens/seconds per engine move over the rungs it actually plays.
    from chess_trainer import move_cost

    move_cost.reset()
    try:
        if router is not None:
            router.warm()  # fail fast on a bad id, before any Stockfish time
            client = tokenizer = None
        elif native_model:
            client = tokenizer = None
        else:
            client = _make_client(sampler_path)
            tokenizer = client.get_tokenizer()

        # The shipped policy: terse engines play the always-score argmax
        # (ARGMAX_EVERY_MOVE_VERDICT.md — echo-score every legal move on every
        # ply, play the sequence-logprob argmax; never forfeits), with opening
        # variance per the serving knob. With ENGINE_ALWAYS_SCORE=0 they play
        # greedy (1 sample @ T=0) with the constrained argmax-legal rescue as
        # the fallback (task #246). CoT-style engines keep the vote +
        # random-legal fallback (scored policies only support the terse
        # prompt format).
        from chess_trainer import engine_policy

        rescue = None
        if native_model:
            policy = native_ladder_policy.NativeBatchPolicy(native_model)
        elif router is not None:
            # Same shipped always-score policy, one client chosen per
            # position; opening variance follows the shipped config so the
            # policy label stays honest (task #500).
            policy = phase_router.routed_batch_policy(
                router, CONFIG,
                opening_variance=engine_policy.opening_variance_enabled())
        elif _is_terse_config():
            from chess_trainer.evaluate import (
                always_score_enabled,
                constrained_terse_argmax,
            )

            if always_score_enabled():
                # Task #500: the policy comes from the same shared factory the
                # webapp serves -- opening variance included, which this
                # ladder used to silently omit while the app shipped it.
                policy = engine_policy.batch_always_score_policy(
                    client, tokenizer)
                # The policy never forfeits, so no rescue is needed.
            else:
                policy = sampled_batch_policy(
                    client, tokenizer, CONFIG, n_samples=1, temperature=0.0
                )

                def rescue(board, _c=client, _t=tokenizer):
                    return constrained_terse_argmax(_c, board, tokenizer=_t)
        else:
            policy = sampled_batch_policy(client, tokenizer, CONFIG)
        print(f"  policy : {policy_label}")
        _inner_policy = policy

        def policy(boards, _p=_inner_policy):
            # Meter after every model wave (throttled by RunStatus), so a spend
            # guard watching this run sees cost accrue mid-game, not per game.
            out = _p(boards)
            rs.update(scoring_tokens=move_cost.snapshot()["scoring_tokens"])
            return out

        level_metrics: list[dict] = list(kept)
        skipped_levels: list[dict] = []
        played: list[_Rung] = []
        # Rungs already resolved (reused levels count: they are the same
        # policy vs the same opponent, so they inform the depth check).
        resolved: list[tuple[int, float]] = [
            (l["opponent_elo"], l["score"])
            for l in level_metrics
            if l.get("games") and l.get("score") is not None
        ]
        with sf.open_engine() as engine:
            # Ladders now run several at a time under one machine budget
            # (elo_lanes): pin this lane's engine so a rung can never quietly
            # take every core away from a sibling lane. One thread is also
            # what keeps a fixed-limit search reproducible.
            threads = max(1, int(os.environ.get("ELO_SF_THREADS", "1") or 1))
            engine.configure({"Threads": threads})
            for li, rung in enumerate(to_play):
                if early_stop and out_of_depth(resolved, rung.elo, stop_score, stop_rungs):
                    skipped_levels.append({
                        **({"opponent": rung.name} if rung.name else {}),
                        "opponent_elo": rung.elo,
                        "rung_key": rung.key,
                        "games": 0,
                        "reason": "not played -- below threshold",
                    })
                    print(
                        f"  vs {rung.key}: not played -- {stop_rungs} consecutive "
                        f"lower rungs scored <= {stop_score} "
                        "(ELO_EARLY_STOP=0 forces the full sweep)"
                    )
                    continue
                rs.update(step=li * games, phase=f"vs {rung.key}", force=True)
                opponent = (
                    weak_opponent(engine, rung.name)
                    if rung.name
                    else elo_opponent(engine, rung.elo, think_time)
                )
                outcomes = play_ladder_games(
                    policy,
                    opponent,
                    games,
                    max_plies=CONFIG.completion_max_plies,
                    concurrency=CONFIG.completion_concurrency,
                    rng=random.Random(rung.elo),
                    rescue=rescue,
                    on_progress=lambda done, li=li, key=rung.key: rs.update(
                        step=li * games + done,
                        metrics={"level": key, "games_done": done},
                        # live meter for the experiment loop's spend guard
                        scoring_tokens=move_cost.snapshot()["scoring_tokens"],
                    ),
                )
                rep = aggregate_level(rung.elo, outcomes, opponent=rung.name)
                level_metrics.append(rep.as_metrics())
                played.append(rung)
                resolved.append((rung.elo, rep.score))
                campaign_resume.append_bench_game(rung_cache, sampler_path, owner_run=run_id, game={
                    "policy": policy_label,
                    "rung_key": rung.key,
                    "level": rep.as_metrics(),
                })
                print(
                    f"  vs {rung.key}: score={rep.score:.3f} "
                    f"(W{rep.wins}/D{rep.draws}/L{rep.losses})  "
                    f"fallback: {rep.fallback_games}/{rep.games} games, "
                    f"fire rate {rep.fallback_fire_rate:.1%}/move, "
                    f"honest completions {rep.honest_completions}/{rep.games}"
                    + (f", RANDOM-substituted games {rep.random_fallback_games}"
                       if rep.random_fallback_games else "")
                )

        fit = fit_elo(
            [
                (l["opponent_elo"], l["games"], l["wins"] + 0.5 * l["draws"])
                for l in level_metrics
            ]
        )
        # Honest-rating floor (task #500): the fit consumes every game,
        # including ones the harness finished with random-move substitution.
        # A rating built on those is a random-mover rating wearing the
        # model's name -- publish it loudly flagged, never silently.
        honest = honest_completion_summary(level_metrics)
        suspect_reason = honest_rating_suspect(level_metrics)
        elo_metrics = fit.as_metrics()
        if suspect_reason:
            elo_metrics["suspect"] = True
            elo_metrics["suspect_reason"] = suspect_reason
            elo_metrics["display"] = (
                f"{fit.display} [SUSPECT: rating rests on random-fallback play]"
            )
            print("\n" + "!" * 74)
            print("SUSPECT RATING -- " + suspect_reason)
            print("!" * 74)
        print(f"\nShipped-policy Elo: {fit.display}"
              + (" [SUSPECT: random-fallback play]" if suspect_reason else ""))

        level_metrics.sort(key=lambda l: l["opponent_elo"])
        ladder_metrics = {
            "policy": policy_label,
            "levels": level_metrics,
            "elo": elo_metrics,
            "honest_completion": honest,
        }
        if suspect_reason:
            ladder_metrics["suspect"] = True
            ladder_metrics["suspect_reason"] = suspect_reason
        if router is not None or _is_terse_config():
            # Task #500: the exact serving-knob set behind the policy label,
            # from the same factory the webapp and the wide bench consume.
            ladder_metrics["policy_config"] = engine_policy.config_stamp(
                engine_policy.shipped_config())
        if skipped_levels:
            # Skipped rungs are recorded explicitly, never mixed into the
            # fitted levels: the fit uses only rungs actually played.
            ladder_metrics["skipped_levels"] = sorted(
                skipped_levels, key=lambda l: l["opponent_elo"]
            )
            print(
                "  skipped (below threshold): "
                + ", ".join(l["rung_key"] for l in ladder_metrics["skipped_levels"])
            )
        cost = move_cost.snapshot()
        if cost.get("moves"):
            # Only covers rungs played in *this* session (reused levels were
            # priced when they were played), so it is reported next to the
            # rung count it came from.
            cost["rungs_measured"] = [r.key for r in played]
            ladder_metrics["move_cost"] = cost
            searched = cost.get("searched_moves", 0)
            print(
                f"  cost   : {cost['calls_per_move']} scoring calls/move, "
                f"{cost['tokens_per_move']} tokens/move, "
                f"{cost['seconds_per_move']}s/move "
                f"({cost['moves']} engine moves"
                # Search silently degrades to one ply on budget/error, so the
                # searched fraction is part of the price -- a "search" arm that
                # fell back half the time is not the policy we think we rated.
                + (f", {searched} searched" if searched else "") + ")"
            )
        used_rungs = sorted({l["opponent"] for l in level_metrics if l.get("opponent")})
        if used_rungs:
            ladder_metrics["weak_rungs"] = {
                r: {k: calib[r][k] for k in ("elo", "ci_low", "ci_high", "anchor", "spec")}
                for r in used_rungs
            }
        suspect_kwargs = (
            {"suspect": True, "suspect_reason": suspect_reason}
            if suspect_reason else {}
        )
        rs.record_bench(
            max(1, len(to_play) * games),
            elo_ladder=ladder_metrics,
            sampler_path=sampler_path,
            source="elo_ladder",
            **suspect_kwargs,
        )
        if checkpoint_id:
            # annotate_checkpoint REPLACES metrics -- merge with the existing ones.
            entry = checkpoints.get_checkpoint(checkpoint_id) or {}
            merged = dict(entry.get("metrics") or {})
            merged["elo_ladder"] = ladder_metrics
            checkpoints.annotate_checkpoint(checkpoint_id, metrics=merged)
            print(f"Annotated registry entry {checkpoint_id} with elo_ladder metrics.")
            _regenerate_learn_content()
        # Task #441: hand the fitted rating back to a campaign driver without
        # it having to scrape the console or the status doc.
        result_path = os.environ.get("ELO_RESULT_PATH", "").strip()
        if result_path:
            payload = dict(ladder_metrics)
            payload["sampler_path"] = sampler_path
            payload["checkpoint_id"] = checkpoint_id
            if router is not None:
                payload["routing"] = router.routing_metrics()
            _persist_result(result_path, payload)
            print(f"Wrote elo result to {result_path}")
        campaign_resume.clear_bench_games(rung_cache)  # ladder landed; consumed
        rs.finish(note=f"elo ladder done: {fit.display}")
    except BaseException as e:  # report the failure, then re-raise
        rs.fail(str(e))
        raise


def early_stop_settings() -> tuple[bool, float, int]:
    """Early-stop knobs (task #478): a model that scores ~0 at one rung will
    score ~0 at every rung above it -- those games add nothing to the fit but
    cost hours of wall clock and provider spend (and restarts replay the
    in-flight rung, so the hours can be paid twice).

    Env:
      ELO_EARLY_STOP  1 (default) stops the climb once the model is clearly
                      out of its depth; 0 forces the full sweep (use when a
                      model is expected to be strong).
      ELO_STOP_SCORE  per-rung score at or below which a rung counts as a
                      shutout (default 0.05 -- e.g. the pilot's 0.02 rungs).
      ELO_STOP_RUNGS  consecutive shutout rungs required before stopping
                      (default 2 -- one bad rung can be variance).
    """
    enabled = os.environ.get("ELO_EARLY_STOP", "1") == "1"
    threshold = float(os.environ.get("ELO_STOP_SCORE", "0.05"))
    consecutive = max(1, int(os.environ.get("ELO_STOP_RUNGS", "2")))
    return enabled, threshold, consecutive


def out_of_depth(
    resolved: list[tuple[int, float]],
    rung_elo: int,
    threshold: float,
    consecutive: int,
) -> bool:
    """Is a rung at ``rung_elo`` above the model's depth, given the
    ``(opponent_elo, score)`` pairs of rungs already resolved (played this
    session or reused from a stored ladder)?

    True when the ``consecutive`` strongest resolved rungs *below* this one
    all scored at or below ``threshold`` -- the Elo logistic is monotone, so a
    model shut out by two easier opponents in a row has nothing to say against
    a harder one. Only lower rungs are consulted, so a reused strong result
    above never masks a shutout streak below it."""
    below = sorted(
        (e, s) for e, s in resolved
        if e < rung_elo and isinstance(s, (int, float)) and s == s  # NaN-safe
    )
    if len(below) < consecutive:
        return False
    return all(s <= threshold for _, s in below[-consecutive:])


def load_cached_rungs(rung_cache: str, sampler_path: str | None,
                      policy_label: str | None) -> dict[str, dict]:
    """Per-rung resume records for this checkpoint, keyed like ``_Rung.key``.

    Rungs recorded under a different shipped policy are NOT exchangeable and
    are skipped (same rule as ``_existing_levels``). A ckpt-name mismatch is
    a miss (handled by ``campaign_resume.load_bench_games``)."""
    from chess_trainer import campaign_resume

    out: dict[str, dict] = {}
    for rec in campaign_resume.load_bench_games(rung_cache, sampler_path):
        if rec.get("policy") == policy_label and rec.get("rung_key"):
            out[rec["rung_key"]] = rec["level"]
    return out


def _existing_levels(
    checkpoint_id: str | None, policy_label: str | None = None
) -> dict[str, dict]:
    """Previously recorded per-level results, keyed like ``_Rung.key``.

    Re-rating a checkpoint on an extended ladder must not re-buy the rungs it
    already played: games under the same shipped policy against the same
    opponent are exchangeable, so we merge stored levels with the new ones and
    fit across all of them (``ELO_EXTEND=0`` opts out for a from-scratch run).

    Games under a *different* shipped policy are NOT exchangeable: when the
    stored ladder's recorded policy differs from ``policy_label`` (e.g. rungs
    rated under the retired vote+random-fallback policy), all stored levels
    are discarded and the ladder replays from scratch."""
    if os.environ.get("ELO_EXTEND", "1") != "1" or not checkpoint_id:
        return {}
    entry = checkpoints.get_checkpoint(checkpoint_id) or {}
    ladder = (entry.get("metrics") or {}).get("elo_ladder") or {}
    stored_policy = ladder.get("policy")
    if policy_label is not None and stored_policy and stored_policy != policy_label:
        print(
            f"  stored ladder levels were rated under a different policy "
            f"({stored_policy!r}) -- replaying all rungs under {policy_label!r}."
        )
        return {}
    out: dict[str, dict] = {}
    for lvl in ladder.get("levels", []):
        key = lvl.get("opponent") or str(lvl.get("opponent_elo"))
        out[key] = lvl
    return out

def calibrate(games: int = 120, think_time: float = 0.05) -> None:
    """Run the one-off calibration chain and write elo_calibration.json.

    Each rung is fitted with :func:`fit_elo` from its match against a known
    anchor -- UCI_Elo 1320 for the first rung, the previously fitted rung after
    that. A rung that gets shut out (score 0) cannot be rated and aborts loudly:
    pick a bigger node budget rather than shipping a "< x" opponent.
    """
    import json
    from datetime import datetime, timezone

    max_plies = CONFIG.completion_max_plies
    rungs: dict[str, dict] = {}
    for rung, anchor in CALIBRATION_CHAIN:
        if anchor == "1320":
            anchor_elo = float(UCI_ELO_MIN)
            anchor_mover = lambda engine, board: elo_move(engine, board, UCI_ELO_MIN, think_time)
        else:
            anchor_elo = rungs[anchor]["elo"]
            anchor_mover = lambda engine, board, a=anchor: weak_move(engine, board, a)
        print(f"calibrating {rung} vs {anchor} (Elo {anchor_elo:.0f}), {games} games ...")
        n, s = _engine_match(rung, anchor_mover, games, max_plies)
        fit = fit_elo([(int(round(anchor_elo)), n, s)])
        if fit.elo is None:
            raise SystemExit(
                f"calibration failed: {rung} scored {s}/{n} vs {anchor} -- "
                "a shutout/sweep cannot be rated; adjust the rung's node budget"
            )
        print(f"  {rung}: score {s}/{n} -> Elo {fit.display}")
        rungs[rung] = {
            "elo": float(fit.elo),
            "ci_low": fit.ci_low,
            "ci_high": fit.ci_high,
            "games": n,
            "score": s,
            "anchor": anchor,
            "anchor_elo": anchor_elo,
            "spec": WEAK_RUNGS[rung],
            "method": "logistic ML fit of a match vs the anchor (colors alternated)",
            "created": datetime.now(timezone.utc).isoformat(),
        }
    os.makedirs(os.path.dirname(CALIBRATION_PATH), exist_ok=True)
    with open(CALIBRATION_PATH, "w") as f:
        json.dump({"rungs": rungs}, f, indent=2)
        f.write("\n")
    print(f"wrote {CALIBRATION_PATH}")

def _parse_levels(spec: str) -> list[_Rung]:
    """Parse ``ELO_LEVELS`` tokens: integers are UCI_Elo levels, names are
    calibrated sub-1320 rungs looked up in elo_calibration.json. Uncalibrated
    names abort -- the ladder never fields an opponent with a made-up rating."""
    calib = load_calibration()
    rungs: list[_Rung] = []
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        if tok.lstrip("-").isdigit():
            rungs.append(_Rung(key=tok, elo=int(tok), name=None))
        elif tok in WEAK_RUNGS:
            if tok not in calib:
                raise SystemExit(
                    f"rung {tok!r} is not calibrated -- run "
                    "`python -m chess_trainer.elo_ladder calibrate` first"
                )
            rungs.append(_Rung(key=tok, elo=int(round(calib[tok]["elo"])), name=tok))
        else:
            raise SystemExit(f"unknown ELO_LEVELS token {tok!r} (rungs: {sorted(WEAK_RUNGS)})")
    return rungs

def _engine_match(rung: str, anchor_mover, games: int, max_plies: int, workers: int = 8) -> tuple[int, float]:
    """Play ``games`` between a weak rung and an anchor mover, colors alternated.

    Returns ``(games, score_points)`` from the *rung's* perspective. Each worker
    opens its own engine (UCI engines are not thread-safe); both sides can share
    one handle because every mover configures and resets around its own call.
    """
    from concurrent.futures import ThreadPoolExecutor

    def one_game(i: int) -> float:
        rung_is_white = i % 2 == 0
        board = chess.Board()
        with sf.open_engine() as engine:
            while not board.is_game_over() and board.ply() < max_plies:
                if (board.turn == chess.WHITE) == rung_is_white:
                    board.push(weak_move(engine, board, rung))
                else:
                    board.push(anchor_mover(engine, board))
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            return 0.5
        rung_color = chess.WHITE if rung_is_white else chess.BLACK
        return 1.0 if outcome.winner == rung_color else 0.0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = list(pool.map(one_game, range(games)))
    return games, sum(scores)

def load_calibration() -> dict:
    import json

    try:
        with open(CALIBRATION_PATH) as f:
            return json.load(f).get("rungs", {})
    except FileNotFoundError:
        return {}

def weak_opponent(engine, rung: str):
    return lambda board: weak_move(engine, board, rung)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        calibrate(
            games=int(os.environ.get("ELO_CALIB_GAMES", "120")),
            think_time=float(os.environ.get("ELO_THINK_TIME", "0.05")),
        )
    else:
        main()
