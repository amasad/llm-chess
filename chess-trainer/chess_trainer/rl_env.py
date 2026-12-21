"""
rl_env -- the chess environment and its rewards
===============================================

Supervised training teaches the model to *imitate* Stockfish's move choices.
Reinforcement learning does something different and more powerful: it lets the
model *try* moves and learn from the consequences. To do that we need to answer
one question well:

    Given a position and the move the model chose, how good was that move?

That single number -- the **reward** -- is the entire teaching signal in RL, so
its design deserves care. We keep the environment as simple as possible: **one
decision per episode.** The model is shown a position, it makes a single move, we
score it, done. (This "bandit-style" setup is far cheaper than playing full games
during training, and it directly targets the thing we care about: choosing good
moves.)

Reward design (and the reasoning behind each piece)
---------------------------------------------------
* **Illegal or malformed move -> big negative reward (-1).** The single most
  important thing separating our model from a generic chat model is that it
  should never hallucinate an illegal move. We make that mistake unambiguously the
  worst outcome, so RL crushes it first.
* **Legal move -> a score in (0, 1] based on how close it is to the best move.**
  We ask Stockfish for the position's best-play evaluation *before* the move, and
  for the evaluation *after* the move, both from the mover's point of view. The
  gap between them is the move's **centipawn loss** -- how much value it gave up
  versus best play -- which we squash through a logistic. The best move scores
  ~1.0 and a blunder ~0.
  We deliberately do *not* score by the raw win-probability of the resulting
  position. That saturates -- near 0.5 in balanced positions, near 0/1 in lopsided
  ones -- so within a GRPO group every legal move looks almost identical and the
  only variance left is legal-vs-illegal. The model then learns to be *legal* but
  not *good*, and settles into lazy-but-legal habits like shuffling wing pawns.
  Centipawn loss stays discriminative in every position, so each group always
  carries a real quality gradient.
* **Delivering checkmate -> the maximum (2.0).** No reason to be subtle about the
  best possible move.

Because we use GRPO (see ``rl_train``), only the *relative* ordering of rewards
within a group matters -- but a clean absolute scale still makes logs readable.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core
from chess_trainer import stockfish_engine as sf


@dataclass
class RLPosition:
    """One RL "problem": a board to move from, plus its rendered prompt."""

    board: chess.Board
    prompt: str


@dataclass
class MoveReward:
    """The outcome of scoring one candidate move -- reward plus the diagnostics
    we log and turn into training metrics (legality rate, etc.)."""

    reward: float
    well_formed: bool
    legal: bool
    move_uci: str


def _render_rl_prompt(board: chess.Board, config: Config) -> str:
    """The one seam that decides which prompt an RL rollout/reward sees: the
    harness-enumerated pick prompt when ``config.pick_format`` is on (legal
    moves listed by the harness), otherwise the terse/CoT prompt."""
    if config.pick_format:
        return chess_core.render_pick_prompt(board)
    return chess_core.render_prompt(board, config.rl_cot)


def _parse_rl_move(text: str, board: chess.Board, config: Config):
    """Parse twin of :func:`_render_rl_prompt`. In pick mode an off-list pick
    comes back ``legal=False`` -- a wrong answer graded at the reward floor,
    exactly like an illegal raw-text move."""
    if config.pick_format:
        return chess_core.parse_pick_move(text, board)
    return chess_core.parse_move(text, board, config.rl_cot)


def _winprob_from_cp(cp: int) -> float:
    """Map centipawns to a win probability in (0, 1) with the standard logistic
    used across computer chess. +400cp ~ 0.91, 0cp = 0.5, -400cp ~ 0.09."""
    return 1.0 / (1.0 + math.pow(10.0, -cp / 400.0))


# Any |cp| at or above this is a forced-mate score rather than an evaluation:
# python-chess encodes ``Mate(n)`` as ``MATE_VALUE_CP - n`` (and ``Mate(-n)`` as
# ``-MATE_VALUE_CP + n``), so the mate distance falls straight out of the score
# and needs no second engine call. 1000 plies of slack is far more than any real
# mate line, and far above any positional evaluation Stockfish returns.
MATE_SCORE_FLOOR = sf.MATE_VALUE_CP - 1000


def mate_distance(cp: int) -> int | None:
    """Forced-mate distance (in moves) encoded in a centipawn score, or ``None``.

    Positive = the side the score belongs to mates in that many moves; negative
    = it is being mated. ``0`` means mate is already on the board.
    """
    if abs(cp) < MATE_SCORE_FLOOR:
        return None
    return sf.MATE_VALUE_CP - cp if cp > 0 else -(sf.MATE_VALUE_CP + cp)


def conversion_shaping(
    baseline_cp: int, cp_mover: int, config: Config = CONFIG
) -> tuple[float, float]:
    """``(drop_penalty, mate_credit)`` for one legal, non-terminal candidate.

    Both are non-negative and computed from evaluations the reward already
    holds: ``baseline_cp`` (the position before the move, mover's view) and
    ``cp_mover`` (after the move, still the mover's view). See
    ``config.rl_conversion_reward`` for why cp-loss alone cannot express this.

    * **drop** -- fires only when the position *was* winning
      (``>= rl_conversion_winning_cp``) and no longer is. It ramps from 0 at the
      threshold to the full ``rl_conversion_drop_penalty`` once the advantage is
      gone entirely (<= 0), so "slipped just under the line" and "threw the win"
      are graded differently. Unlike cp-loss (measured against the *best* move)
      this is measured against the absolute winning line, which is exactly the
      distinction the saturating logistic destroys.
    * **mate credit** -- fires only when Stockfish had a forced mate for the
      mover before the move: full ``rl_conversion_mate_bonus`` when the mate
      distance shortened, ``rl_conversion_mate_stall`` of it when a mate is
      still on the board but no closer, and nothing when the mate was lost.
    """
    win = max(1, config.rl_conversion_winning_cp)
    drop = 0.0
    if baseline_cp >= win and cp_mover < win:
        severity = min(1.0, (win - cp_mover) / win)
        drop = max(0.0, config.rl_conversion_drop_penalty) * severity
    mate = 0.0
    before = mate_distance(baseline_cp)
    if before is not None and before > 0:
        after = mate_distance(cp_mover)
        if after is not None and after > 0:
            scale = 1.0 if after < before else max(0.0, config.rl_conversion_mate_stall)
            mate = max(0.0, config.rl_conversion_mate_bonus) * scale
    return drop, mate


def position_baseline_cp(engine, board: chess.Board, config: Config = CONFIG) -> int:
    """Stockfish's evaluation of ``board`` for the side to move, assuming best
    play. This is the yardstick a candidate move is graded against: matching
    Stockfish's best move keeps this score, a worse move gives some of it back.
    Depends only on the position, so it is computed once and shared across the
    whole GRPO group rather than recomputed for every candidate move."""
    return sf.evaluate_cp(engine, board, depth=config.rl_reward_depth)


def compute_reward(
    engine,
    board: chess.Board,
    move_text: str,
    config: Config = CONFIG,
    baseline_cp: int | None = None,
    *,
    evaluate=None,
) -> MoveReward:
    """Score the model's raw ``move_text`` for ``board``.

    ``engine`` is an already-open Stockfish handle (opening one per move would be
    far too slow). ``board`` is *not* mutated -- we score on a copy.

    ``evaluate`` is an optional ``Callable[[chess.Board], int]`` returning a
    centipawn score (side-to-move view) for a board. It is the *only* seam through
    which this function touches Stockfish, which is what lets scoring be
    parallelized (see :func:`score_batch`) or faked in tests without duplicating
    the reward math below. When omitted it defaults to a serial call on ``engine``
    at ``config.teacher_depth`` -- the historical behavior.

    A legal move is graded by its **centipawn loss versus Stockfish's best move**,
    not by the raw win probability of the position it reaches. Win probability
    saturates -- it sits near 0.5 in balanced positions and near 0/1 in lopsided
    ones -- so within a GRPO group every legal move scores almost the same and the
    only variance left is legal-vs-illegal. That teaches the model to be legal but
    not to be *good*, and it settles into lazy-but-legal habits like shuffling wing
    pawns. Centipawn loss stays discriminative in every position: the best move
    scores ~1.0 and a blunder ~0, regardless of who is winning, so each group
    always carries a quality gradient to learn from.
    """
    if evaluate is None:
        def evaluate(b: chess.Board) -> int:
            return sf.evaluate_cp(engine, b, depth=config.rl_reward_depth)

    # In CoT mode the "move text" is a whole reasoning trace; pull the delimited
    # final move out of it instead of taking the first token.
    parsed = _parse_rl_move(move_text, board, config)

    if not parsed.legal or parsed.move is None:
        # Illegal / malformed: the outcome we most want to eliminate. Under the
        # v2 regret reward, output with no move-like token at all sits a notch
        # below a parsable-but-illegal move (two-tier illegal band) -- the
        # lexicographic floor (every illegal < every legal) is preserved.
        floor = -1.0
        if config.rl_regret_reward and not parsed.well_formed:
            floor = min(config.rl_unparsable_reward, -1.0)
        return MoveReward(reward=floor, well_formed=parsed.well_formed, legal=False, move_uci=parsed.raw)

    after = board.copy()
    after.push(parsed.move)

    if after.is_checkmate():
        reward = 2.0
    elif after.is_game_over():
        # Stalemate / draw: neutral-ish, treated like a moderately lossy move.
        reward = 0.5
        if config.rl_conversion_reward:
            # ...unless we were *winning*: ending a won game in anything but
            # checkmate throws the whole point away (the audit's stalemate- and
            # repetition-while-ahead bucket), so it takes the full drop penalty.
            if baseline_cp is None:
                baseline_cp = evaluate(board)
            if baseline_cp >= max(1, config.rl_conversion_winning_cp):
                reward -= max(0.0, min(1.0, config.rl_conversion_drop_penalty))
    else:
        # Eval after our move. It is now the opponent's turn, so the score comes
        # back from the *opponent's* view; negate it to get our perspective.
        cp_mover = -evaluate(after)
        # Eval before we moved, from our perspective = what best play would have
        # kept. The gap (never negative) is how much this move gave up.
        if baseline_cp is None:
            baseline_cp = evaluate(board)
        cp_loss = max(0, baseline_cp - cp_mover)
        conversion_drop, conversion_mate = (
            conversion_shaping(baseline_cp, cp_mover, config)
            if config.rl_conversion_reward else (0.0, 0.0)
        )
        if config.rl_regret_reward:
            # v2 regret curve (see docs/research/R1ZERO_V2_DESIGN.md):
            # clip extreme regrets (a -3000cp blunder is not 4x worse than an
            # already-lost -800cp one), then subtract a flat zone so
            # engine-equivalent moves (and depth noise) all score 1.0 and no
            # gradient is wasted separating them. Blunder/mate cliffs are
            # inherent: hanging material drives the logistic toward 0, losing a
            # forced mate hits MATE_VALUE_CP -> clip -> ~0, preserving a forced
            # mate keeps the baseline matched -> 1.0.
            clipped = min(cp_loss, max(1, config.rl_regret_clip_cp))
            eff = max(0, clipped - max(0, config.rl_regret_flat_cp))
            reward = 2.0 * _winprob_from_cp(-eff)
        else:
            reward = 2.0 * _winprob_from_cp(-cp_loss)
        # Conversion shaping (task #411), applied on the legal, non-terminal
        # branch only: the deduction is capped below 1.0 and the base reward is
        # non-negative, so a legal move can never reach the -1.0 illegal floor,
        # and the credit is capped below the 2.0 checkmate reward, so delivering
        # the mate stays strictly better than keeping it.
        reward += conversion_mate - min(1.0, conversion_drop)

    # CoT-only shaping on top of the move-quality reward: a small format-compliance
    # and length penalty. These never invert the core ordering (a legal move stays
    # above the -1.0 illegal floor) -- they just discourage un-delimited answers
    # and reasoning padded to inflate the per-token advantage. See _cot_penalty.
    if config.rl_cot:
        if config.rl_regret_reward:
            # v2: reasoning-presence is folded into strict *format* enforcement
            # (an empty/absent think span is malformed), and the length-target
            # bonus/penalty pair is removed -- the per-token entropy bonus and
            # collapse-rate monitoring are the anti-collapse guards. The total
            # deduction is capped at 0.5 so a legal move can never cross the
            # -1.0 illegal floor.
            penalty = 0.0
            if not parsed.format_ok:
                penalty += config.cot_format_penalty
            if len(_reasoning_span(move_text)) < max(0, config.cot_reason_min_chars):
                penalty += config.cot_format_penalty
            reward -= min(0.5, penalty)
            # The legality-gated reason bonus composes with the regret reward
            # too (the mixed-RL campaign, task #215): it is applied only on
            # this legal branch, so it can never lift an illegal completion
            # above a legal one, and the default COT_REASON_BONUS=0 keeps the
            # pure-v2 reward byte-for-byte unchanged.
            reward += _cot_reason_bonus(move_text, config)
        else:
            reward -= _cot_penalty(move_text, parsed, config)
            # ...and a reasoning-aware *bonus* that pulls the other way, so a
            # move-only reward cannot collapse the reasoning out (see _cot_reason_bonus).
            reward += _cot_reason_bonus(move_text, config)

    return MoveReward(
        reward=reward,
        well_formed=True,
        legal=True,
        move_uci=parsed.move.uci(),
    )


def _cot_penalty(move_text: str, parsed, config: Config) -> float:
    """The (small, non-negative) reward deduction applied to a *legal* CoT move.

    Two light pressures, deliberately capped so a legal move can never fall below
    an illegal one (-1.0):

    * **Format:** if the final move was recovered by the fallback scanner rather
      than a proper ``<move></move>`` tag, deduct ``cot_format_penalty``. This
      teaches the parseable format without punishing the move choice itself.
    * **Length:** completions past ``cot_length_free_chars`` lose reward, ramping
      linearly to the full ``cot_length_penalty`` at twice that length. GRPO
      repeats a move's advantage across every action token, so an over-long
      positive-advantage completion would otherwise collect more total gradient --
      i.e. the model could learn to *pad* rather than to play better. This closes
      that loophole.
    """
    penalty = 0.0
    if not parsed.format_ok:
        penalty += config.cot_format_penalty
    free = max(1, config.cot_length_free_chars)
    over = max(0, len(move_text) - free)
    penalty += config.cot_length_penalty * min(1.0, over / free)
    return penalty


def _reasoning_span(move_text: str) -> str:
    """The reasoning a completion wrote *before* committing to a move: the text
    ahead of the first ``<move>`` tag (stripped). This is what should survive RL;
    a collapsed bare-move completion leaves it near-empty."""
    lower = move_text.lower()
    idx = lower.find("<move>")
    return (move_text[:idx] if idx != -1 else move_text).strip()


def _cot_reason_bonus(move_text: str, config: Config) -> float:
    """A (small, non-negative) bonus that keeps reasoning alive under RL.

    Applied only where :func:`compute_reward` calls it -- on the *legal* branch,
    after the illegal-move floor -- so it can never lift an illegal, rambling
    completion above a legal one. It scales ``cot_reason_bonus`` by how much
    genuine reasoning precedes the ``<move>`` tag, saturating at
    ``cot_reason_target_chars``. A move-only reward makes terse collapse the
    cheapest path to reward; this makes *keeping the reasoning* the cheaper path
    among equally-legal moves, directly countering that collapse. Returns 0 when
    the feature is disabled (``cot_reason_bonus == 0``), preserving the historical
    move-only reward exactly.
    """
    if config.cot_reason_bonus <= 0.0:
        return 0.0
    target = max(1, config.cot_reason_target_chars)
    span = len(_reasoning_span(move_text))
    return config.cot_reason_bonus * min(1.0, span / target)


def score_batch(
    pool,
    batch: list[tuple[chess.Board, list[str]]],
    config: Config = CONFIG,
) -> list[list[MoveReward]]:
    """Score many (board, candidate move_texts) groups at once, in parallel.

    This is semantically identical to calling :func:`compute_reward` on every
    candidate serially -- it *reuses that exact function* for the reward math, so
    there is a single source of truth -- but it front-loads every Stockfish
    evaluation into one parallel batch on ``pool`` (a
    :class:`stockfish_engine.EnginePool`) instead of thousands of serial engine
    calls. Returns a list aligned with ``batch``: one list of ``MoveReward`` per
    position, in candidate order.

    How it stays exact: it runs the real reward code path twice. Pass 1 uses a
    *recording* evaluator to discover which boards need evaluating (the set of
    boards evaluated never depends on the score returned, so the recorded value is
    irrelevant). Those unique boards are evaluated in parallel. Pass 2 re-runs the
    same code path with a *lookup* evaluator, so the returned rewards are computed
    entirely by ``compute_reward`` from cached, deterministic evaluations.
    """
    depth = config.rl_reward_depth

    needed: dict[str, chess.Board] = {}

    def _record(b: chess.Board) -> int:
        needed.setdefault(b.fen(), b)
        return 0

    for board, texts in batch:
        for text in texts:
            compute_reward(None, board, text, config, baseline_cp=None, evaluate=_record)

    fens = list(needed)
    cps = pool.evaluate_many([needed[f] for f in fens], depth)
    cache = dict(zip(fens, cps))

    def _lookup(b: chess.Board) -> int:
        return cache[b.fen()]

    return [
        [compute_reward(None, board, text, config, baseline_cp=None, evaluate=_lookup) for text in texts]
        for board, texts in batch
    ]


# --------------------------------------------------------------------------- #
# Outcome/completion-aware reward (break the completion wall)
#
# The per-move cp-loss reward above grades a move *locally*. This path blends in a
# *completion-aware* term: how well the model can carry the game on from the
# position the candidate move reaches -- played out greedily against the weak
# rollout opponent, exactly the way completion is measured. It credits moves that
# lead into positions the model can sustain legally to a game end and penalises
# moves that lead into positions it forfeits from quickly. Entirely opt-in
# (``config.rl_outcome_reward``); when off, the terse per-move reward path is
# untouched and byte-for-byte reproducible.
# --------------------------------------------------------------------------- #
@dataclass
class _OutcomeGame:
    """One greedy self-continuation used to score a single candidate move.

    ``board`` starts at the position *after* the candidate move (so it is the
    opponent's turn first). We step it in lockstep with every other candidate's
    continuation -- see :func:`_continue_outcome_games` -- so all the model's
    follow-up moves at a given ply go out as one batched sampling call.
    """

    board: chess.Board
    model_color: chess.Color
    budget: int
    plies_done: int = 0
    forfeited: bool = False
    reached_terminal: bool = False
    result: str | None = None  # "win" | "draw" | "loss" (model's view), if terminal
    done: bool = False


def _game_result(board: chess.Board, model_color: chess.Color) -> str:
    """Result of a finished ``board`` from the model's point of view."""
    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return "draw"
    return "win" if outcome.winner == model_color else "loss"


def _continue_outcome_games(games, engine, config: Config, move_sampler) -> None:
    """Play every continuation forward in lockstep, mutating each game's state.

    Mirrors :func:`_play_games`: at each ply, every game with the model to move
    contributes its prompt to a *single* batched greedy sampling call, so N
    continuations advance concurrently instead of one blocking request at a time.
    Opponent (weak Stockfish) moves are cheap and played inline. A game ends when
    it reaches a real termination (``reached_terminal``), when the model emits an
    illegal move (``forfeited`` -- the completion-killing event we grade against),
    or when it survives the whole ``budget`` window.
    """
    max_budget = max((g.budget for g in games), default=0)
    for _ply in range(max_budget):
        pending: list[_OutcomeGame] = []
        for g in games:
            if g.done:
                continue
            if g.plies_done >= g.budget:
                g.done = True  # survived the full window without forfeiting
                continue
            if g.board.is_game_over():
                g.reached_terminal = True
                g.result = _game_result(g.board, g.model_color)
                g.done = True
                continue
            if g.board.turn == g.model_color:
                pending.append(g)
            else:
                g.board.push(sf.skill_move(engine, g.board, skill_level=config.rl_opponent_skill))
                g.plies_done += 1

        if not pending:
            continue

        texts = move_sampler([_render_rl_prompt(g.board, config) for g in pending])
        if len(texts) != len(pending):
            raise ValueError(
                f"move_sampler returned {len(texts)} texts for {len(pending)} prompts"
            )
        for g, text in zip(pending, texts):
            parsed = _parse_rl_move(text, g.board, config)
            if not parsed.legal or parsed.move is None:
                # The model can no longer keep the game legal -- the exact failure
                # that forfeits real games. End the continuation here.
                g.forfeited = True
                g.done = True
            else:
                g.board.push(parsed.move)
                g.plies_done += 1


def _outcome_term(game: _OutcomeGame, config: Config) -> float:
    """Map one finished continuation to a reward term in [0, 1].

    Ordering (all legal ends beat any forfeit): win > draw > survive-the-window >
    legal loss > forfeit. A forfeit is scaled by how long the model survived
    before it, so "dies at ply 12" outscores "dies at ply 2" -- a smooth gradient
    pushing the policy toward moves that keep the game finishable for longer.

    The forfeit ramp is capped *below every legal outcome*: ``completion_rate``
    -- the metric this term exists to move -- counts any non-forfeit as a
    completed game, so a continuation that ends in a legal loss must outrank one
    that forfeits on the last ply. The historical ramp scale (``survive_value``)
    violated that for late forfeits (0.6 * 7/8 = 0.525 > loss 0.5), flattening
    the gradient exactly in the zone where a maturing policy's continuations
    live (the r1zero attempt-2 autopsy).
    """
    if game.reached_terminal:
        if game.result == "win":
            return config.rl_outcome_win_value
        if game.result == "draw":
            return config.rl_outcome_draw_value
        return config.rl_outcome_loss_value
    if game.forfeited:
        cap = min(config.rl_outcome_survive_value, config.rl_outcome_loss_value)
        return cap * (game.plies_done / max(1, game.budget))
    return config.rl_outcome_survive_value  # survived the whole window, no forfeit


def score_batch_outcome(
    pool,
    batch: list[tuple[chess.Board, list[str]]],
    config: Config,
    engine,
    move_sampler,
    diagnostics: list | None = None,
) -> list[list[MoveReward]]:
    """Like :func:`score_batch`, but blends a completion-aware term into the reward.

    Steps:

    1. Score every candidate with the exact per-move cp-loss reward
       (:func:`score_batch`) -- same legality flags, same source of truth.
    2. For each *legal, non-terminal* candidate, play a short greedy self-
       continuation (the model, via ``move_sampler``, vs the weak Stockfish
       ``engine``) and turn how it ended into an outcome term (:func:`_outcome_term`).
       All continuations across the whole batch are stepped in lockstep so the
       model's follow-up moves are sampled in batches.
    3. Blend: ``reward = (1-w)*cp_loss_reward + w*outcome_term`` where
       ``w = config.rl_outcome_weight``. Illegal moves keep the -1.0 floor and
       moves that *immediately* end the game keep their terminal reward (checkmate
       2.0, draw 0.5) -- they have already "finished", so there is nothing to
       continue.

    Returns a list aligned with ``batch`` (one ``MoveReward`` list per position),
    identical in shape to :func:`score_batch`.

    ``diagnostics``, when given, is appended with one dict per continuation
    played (per legal, non-terminal candidate): position/candidate indices and
    how the continuation ended (``survived`` / ``forfeited`` / ``terminal`` +
    ``result``, ``plies``). Callers use it to watch the term's dynamic range --
    when nearly every continuation survives the window, the completion lever has
    saturated and the window should grow.
    """
    base = score_batch(pool, batch, config)

    # Build one continuation per legal, non-terminal candidate, remembering where
    # to write its blended reward back.
    games: list[_OutcomeGame] = []
    slots: list[tuple[int, int]] = []  # (position index, candidate index)
    budget = max(1, config.rl_outcome_rollout_plies)
    for pi, (board, texts) in enumerate(batch):
        for ci, text in enumerate(texts):
            mr = base[pi][ci]
            if not mr.legal:
                continue
            parsed = _parse_rl_move(text, board, config)
            if parsed.move is None:
                continue
            after = board.copy()
            after.push(parsed.move)
            if after.is_game_over():
                continue  # already finished -- keep the terminal reward as-is
            games.append(
                _OutcomeGame(board=after, model_color=board.turn, budget=budget)
            )
            slots.append((pi, ci))

    if games:
        _continue_outcome_games(games, engine, config, move_sampler)

    if diagnostics is not None:
        for game, (pi, ci) in zip(games, slots):
            diagnostics.append({
                "pi": pi,
                "ci": ci,
                "survived": not game.forfeited and not game.reached_terminal,
                "forfeited": game.forfeited,
                "terminal": game.reached_terminal,
                "result": game.result,
                "plies": game.plies_done,
            })

    # Start from the base rewards and overwrite the blended ones.
    out: list[list[MoveReward]] = [list(group) for group in base]
    w = config.rl_outcome_weight
    for game, (pi, ci) in zip(games, slots):
        mr = base[pi][ci]
        blended = (1.0 - w) * mr.reward + w * _outcome_term(game, config)
        out[pi][ci] = MoveReward(
            reward=blended,
            well_formed=mr.well_formed,
            legal=mr.legal,
            move_uci=mr.move_uci,
        )
    return out


def sample_positions(
    config: Config = CONFIG,
    n: int | None = None,
    seed: int = 0,
    sampling_client=None,
    tokenizer=None,
    engine=None,
) -> list[RLPosition]:
    """Produce a pool of positions to train on.

    There are two very different ways to build this pool, and which one you use
    turns out to matter enormously:

    * **On-policy (preferred for RL).** If a ``sampling_client`` (and its
      ``tokenizer`` and an open Stockfish ``engine``) are supplied and
      ``config.rl_onpolicy`` is set, we generate positions by *playing the current
      model against a weak Stockfish* and harvesting the positions those games
      visit -- see :func:`generate_onpolicy_positions`. This closes the training/
      evaluation **distribution gap**: full games wander into deep middlegames and
      endgames the model was never RL-trained on (that is why it can be 83%
      legal per move yet forfeit almost every full game). Training on exactly the
      positions it reaches in real play is what fixes that.

    * **Static (fallback).** Otherwise we reuse the SFT dataset's positions when
      available (already diverse and legal), or, failing that, generate quick
      random-ish games. Cheap and needs no model, but it only ever shows the model
      opening / early-middlegame positions.
    """
    from chess_trainer import data_pipeline

    n = n or (config.rl_batch_size * 8)

    # An explicit position corpus wins over both builders below: a lane that
    # targets a *specific* distribution (e.g. the won positions of the
    # conversion lane, task #411) must never silently fall back to on-policy or
    # random openings, which is the whole experiment.
    if config.rl_conversion_positions:
        from chess_trainer import conversion_corpus

        return conversion_corpus.load_positions(config, n=n, seed=seed)

    # Preferred: on-policy positions from the model's own games.
    if sampling_client is not None and config.rl_onpolicy:
        if tokenizer is None or engine is None:
            raise ValueError(
                "on-policy sampling requires both a tokenizer and an open Stockfish engine"
            )
        return generate_onpolicy_positions(sampling_client, tokenizer, engine, config, n, seed)

    positions: list[RLPosition] = []

    # Static option 1: sample FENs from the SFT dataset if it exists.
    try:
        rows = data_pipeline.load_dataset()
        rng = random.Random(seed)
        rng.shuffle(rows)
        for r in rows[:n]:
            board = chess.Board(r["fen"])
            positions.append(RLPosition(board=board, prompt=_render_rl_prompt(board, config)))
        if positions:
            return positions
    except FileNotFoundError:
        pass

    # Static option 2: generate positions by playing short random games.
    rng = random.Random(seed)
    while len(positions) < n:
        board = chess.Board()
        depth = rng.randint(2, config.max_plies)
        for _ in range(depth):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            positions.append(RLPosition(board=board, prompt=_render_rl_prompt(board, config)))
    return positions


@dataclass
class _RolloutGame:
    """Mutable state for one in-flight rollout game (used by :func:`_play_games`)."""

    board: chess.Board
    model_color: chess.Color
    target_plies: int
    collected: list[RLPosition]
    done: bool = False


def _make_default_move_sampler(sampling_client, tokenizer, config: Config, temperature: float | None = None):
    """Build the production move sampler: given a list of prompts, return one
    sampled move *text* per prompt, generated concurrently via Tinker.

    Exposed as an injectable seam so :func:`generate_onpolicy_positions` can be
    driven by a deterministic fake in tests (no Tinker), while production fans the
    requests out through :func:`tinker_io.batch_sample_moves`.

    ``temperature`` defaults to ``config.rl_temperature`` (the exploration
    temperature used when *harvesting* on-policy positions). The outcome-reward
    continuation passes ``0.0`` instead, so it plays out the *greedy* line -- the
    same policy the completion benchmark and the live app use -- making the outcome
    signal a faithful proxy for "can the model finish this game greedily?".
    """
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

    sp = make_sampling_params(
        config, temperature=config.rl_temperature if temperature is None else temperature
    )

    def sampler(prompts: list[str]) -> list[str]:
        groups = batch_sample_moves(sampling_client, tokenizer, prompts, 1, sp)
        return [group[0].text for group in groups]

    return sampler


_FEN_LINE_RE = re.compile(r"FEN:\s*([^\n]+)")


def _board_from_prompt(prompt: str) -> chess.Board:
    """Recover the board a prompt describes from its ``FEN:`` line.

    Every prompt template (terse and CoT) embeds the position's FEN, so the vote
    sampler can judge candidate legality and tally the vote without threading the
    live board through the ``move_sampler`` seam (which stays ``prompts -> texts``,
    the same shape the greedy continuation sampler and every test fake use).
    """
    m = _FEN_LINE_RE.search(prompt)
    if not m:
        raise ValueError(f"no FEN line in prompt: {prompt!r}")
    return chess.Board(m.group(1).strip())


def make_vote_move_sampler(sampling_client, tokenizer, config: Config, *, sample_fn=None):
    """Build a continuation sampler that plays the **shipped sampled policy**:
    best-of-N legal majority vote, one voted move per prompt.

    This is the heart of the vote-aware reward (``config.rl_vote_reward``). The
    greedy continuation sampler asks "can *argmax* finish this game?" -- a signal
    that happily rewards sharpening the distribution onto one move, which is
    exactly what starved the app's majority vote in past campaigns. This sampler
    instead plays each candidate's continuation the way the app actually plays:
    draw ``config.rl_vote_samples`` candidates at ``config.rl_vote_temperature``,
    keep the legal ones, and commit to the most common (ties break like
    :func:`evaluate.sampled_model_move`: first to reach the top count). If every
    sample is illegal the returned text parses as illegal downstream, so the
    continuation forfeits -- the same honest no-random-fallback rule the 20+20
    benchmark uses.

    ``sample_fn`` is the injectable seam for tests: ``(prompts, n) ->
    list[list[str]]`` (n candidate texts per prompt). Production fans requests
    out through :func:`tinker_io.batch_sample_moves`, so the whole lockstep ply
    across every continuation stays one batched call.
    """
    from collections import Counter

    if sample_fn is None:
        from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params

        sp = make_sampling_params(config, temperature=config.rl_vote_temperature)

        def sample_fn(prompts: list[str], n: int) -> list[list[str]]:
            groups = batch_sample_moves(sampling_client, tokenizer, prompts, n, sp)
            return [[s.text for s in g] for g in groups]

    n_samples = max(1, config.rl_vote_samples)

    def sampler(prompts: list[str]) -> list[str]:
        all_texts = sample_fn(prompts, n_samples)
        if len(all_texts) != len(prompts):
            raise ValueError(
                f"sample_fn returned {len(all_texts)} groups for {len(prompts)} prompts"
            )
        out: list[str] = []
        for prompt, texts in zip(prompts, all_texts):
            board = _board_from_prompt(prompt)
            votes: Counter[str] = Counter()
            first_text: dict[str, str] = {}
            for t in texts:
                p = _parse_rl_move(t, board, config)
                if p.legal and p.move is not None:
                    uci = p.move.uci()
                    votes[uci] += 1
                    first_text.setdefault(uci, t)
            if votes:
                # Return the *text* of the winning move so the downstream parse in
                # _continue_outcome_games replays exactly the voted move.
                out.append(first_text[votes.most_common(1)[0][0]])
            else:
                # Every candidate illegal: pass one through so the continuation
                # forfeits, mirroring the sampled policy's honest forfeit rule.
                out.append(texts[0])
        return out

    return sampler


def _play_games(
    games: list[_RolloutGame],
    engine,
    config: Config,
    rng: random.Random,
    move_sampler,
) -> None:
    """Advance a batch of games in lockstep, mutating each game's state.

    Stepping ply-by-ply across all games at once is what unlocks the speedup: at
    each ply, every game that has the model to move contributes its prompt to a
    *single* batched sampling call, so N games' model moves are generated
    concurrently rather than one blocking request at a time. Opponent (weak
    Stockfish) moves are cheap and played inline.

    The per-game semantics are identical to a serial rollout: for a model ply we
    snapshot the position first (from ``rl_prefix_min_plies`` onward), then play
    the sampled move -- or a random legal move if it was illegal/malformed, so the
    game still advances into the deep positions we want. A substituted move is
    never a training target because we only record the position *before* moving.
    """
    max_target = max((g.target_plies for g in games), default=0)
    for ply in range(max_target):
        pending: list[_RolloutGame] = []  # games with the model to move this ply
        for g in games:
            if g.done:
                continue
            if ply >= g.target_plies or g.board.is_game_over():
                g.done = True
                continue
            if g.board.turn == g.model_color:
                if ply >= config.rl_prefix_min_plies:
                    # board.copy keeps the move stack, so render_prompt shows the
                    # real "moves so far" the model sees during evaluation.
                    snapshot = g.board.copy()
                    g.collected.append(
                        RLPosition(board=snapshot, prompt=_render_rl_prompt(snapshot, config))
                    )
                pending.append(g)
            else:
                g.board.push(sf.skill_move(engine, g.board, skill_level=config.rl_opponent_skill))

        if not pending:
            continue

        # One batched sampling call for every model move at this ply.
        texts = move_sampler([_render_rl_prompt(g.board, config) for g in pending])
        if len(texts) != len(pending):
            # Fail fast: a misaligned batch would silently pair moves with the
            # wrong games and corrupt the rollout.
            raise ValueError(
                f"move_sampler returned {len(texts)} texts for {len(pending)} prompts"
            )
        for g, text in zip(pending, texts):
            parsed = (
                chess_core.parse_pick_move(text, g.board)
                if config.pick_format
                else chess_core.parse_model_move(text, g.board)
            )
            move = (
                parsed.move
                if (parsed.legal and parsed.move is not None)
                else rng.choice(list(g.board.legal_moves))
            )
            g.board.push(move)


def generate_onpolicy_positions(
    sampling_client,
    tokenizer,
    engine,
    config: Config,
    n: int,
    seed: int = 0,
    move_sampler=None,
) -> list[RLPosition]:
    """Build a pool of ``n`` on-policy positions by playing rollout games.

    Games are played in concurrent waves of ``config.rl_rollout_concurrency`` and
    stepped in lockstep so the model's moves are sampled in batches (see
    :func:`_play_games`). Each game contributes up to
    ``config.rl_positions_per_game`` positions, spread evenly across the depths it
    reached, so one deep line doesn't dominate a batch. We keep playing fresh waves
    -- randomising each game's color and length -- until we have enough positions.

    ``move_sampler`` is an optional ``Callable[[list[str]], list[str]]`` (one move
    text per prompt); it defaults to the concurrent Tinker sampler and exists so
    tests can drive rollouts deterministically without a model.
    """
    if move_sampler is None:
        move_sampler = _make_default_move_sampler(sampling_client, tokenizer, config)

    rng = random.Random(seed)
    positions: list[RLPosition] = []
    cap = max(1, config.rl_positions_per_game)
    max_games = max(4, n * 4)  # safety net against pathological short games
    concurrency = max(1, config.rl_rollout_concurrency)

    games_played = 0
    while len(positions) < n and games_played < max_games:
        wave_size = min(concurrency, max_games - games_played)
        wave = [
            _RolloutGame(
                board=chess.Board(),
                model_color=chess.WHITE if rng.random() < 0.5 else chess.BLACK,
                target_plies=rng.randint(config.rl_prefix_min_plies + 1, config.rl_prefix_max_plies),
                collected=[],
            )
            for _ in range(wave_size)
        ]
        games_played += wave_size
        _play_games(wave, engine, config, rng, move_sampler)
        for g in wave:
            positions.extend(_spread(g.collected, cap))

    return positions[:n]


def _spread(items: list[RLPosition], cap: int) -> list[RLPosition]:
    """Take at most ``cap`` items, evenly spaced across the list.

    Applied per game so we keep a *range* of depths (early to deep) rather than
    only the first few (shallow) positions."""
    if len(items) <= cap:
        return items
    idxs = sorted({round(i * (len(items) - 1) / (cap - 1)) for i in range(cap)})
    return [items[i] for i in idxs]


if __name__ == "__main__":
    # Offline demo: score a few moves by hand so the reward shape is tangible.
    board = chess.Board()
    with sf.open_engine() as eng:
        for mv in ["e2e4", "g1f3", "a2a3", "e2e5", "banana"]:
            r = compute_reward(eng, board, mv, CONFIG)
            print(f"{mv:8} -> reward={r.reward:+.3f} legal={r.legal} well_formed={r.well_formed}")
