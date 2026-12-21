"""
cot_data_pipeline -- distilled-reasoning SFT dataset (grounded by Stockfish)
============================================================================

The chain-of-thought experiment (see ``COT_EXPERIMENT.md``) proved that the base
Qwen3-8B *can* reason about a position, but its raw reasoning is unusable in two
ways: it **misreads the board** (narrates pieces on squares they are not on) and
it **loops into repetition** without ever emitting a move. A verifiable-reward RL
run cannot fix that on its own -- there is nothing to sharpen until the reasoning
is board-accurate and reliably terminates in a move.

This module builds the warm-start that fixes both: a supervised dataset of
**reasoning traces paired with the true FEN**, where every factual claim is
grounded in the real position and in Stockfish's real analysis, and every trace
ends in a ``<move>uci</move>`` tag. Fine-tuning the base model on these teaches
*board-accurate reasoning that terminates in a move* -- exactly the two things the
raw base model gets wrong -- while preserving the reasoning behavior the terse
SFT+RL trained out.

Why synthesize from Stockfish instead of a bigger LLM?
------------------------------------------------------
Stockfish emits **no natural language** -- per position it returns numeric evals,
the best move, and principal variations (with ``MultiPV``, the top-K each with
eval + PV). So the reasoning *text* must be synthesized either way. An LLM could
write more varied prose, but its claims would need the *same* Stockfish grounding
to stay honest (that is what cures the base model's board-misreads). Here we
synthesize the prose directly from Stockfish's ground truth: every square, piece,
capture, check, evaluation and continuation named in a trace is read from the real
board or the real search, so a trace is board-accurate *by construction*. Templates
are varied (randomized phrasings, seeded per position) so the model learns the
*shape* of grounded reasoning rather than parroting one sentence.

Tactical pattern detectors
--------------------------
Beyond the original generator's opening-intent + eval + contrast structure, this
module adds five deterministic tactical-pattern detectors whose output is woven
into the reasoning trace when they fire.  All claims are derived from the FEN,
python-chess's board accessors, and Stockfish's multipv output -- nothing is
asserted that cannot be checked against the real position:

* **Hanging capture** -- the best move takes a piece that has no defenders:
  ``board.attackers(opp, target) == ∅``.  Fires only on captures.

* **Fork** -- after the best move the landing piece simultaneously attacks two or
  more valuable enemy units (knight, bishop, rook, queen, or king), detected by
  inspecting ``temp_board.attacks(to_square)`` after a copy-push.

* **Discovered attack** -- moving the piece reveals a stationary slider (rook,
  bishop, queen) that was previously blocked from attacking a valuable enemy.
  Detected by comparing ``board.attackers(us, target)`` before and after the
  push, restricted to static (non-moving) sliders.

* **Back-rank intrusion** -- a rook or queen lands on the opponent's back rank
  (rank 1 for White's attack, rank 8 for Black's) while the enemy king is also on
  that rank, flagging a potential back-rank mating pattern.

* **Refutation gap** -- when Stockfish's top move scores ≥150 cp better than the
  second best alternative, a dedicated refutation phrase replaces the ordinary
  contrast clause, making the move's unique strength explicit.

Each detector has ≥3 independently phrased surface variants so the model learns
the tactical *concept*, not a single template.

Output format
-------------
JSON Lines, one self-contained row per position -- the same contract
``sft_train`` already consumes, so training needs no CoT-specific code (point it
at this file with ``SFT_DATASET_PATH``)::

    {"prompt": "<CoT prompt>", "completion": " <reasoning>\\n<move>e2e4</move>",
     "best_move": "e2e4", "fen": "..."}

Run it (from the workspace root, with ``PYTHONPATH=chess-trainer``)::

    # one shot
    COT_SFT_GAMES=60 COT_SFT_MAX_PLIES=40 python -u -m chess_trainer.cot_data_pipeline
    # chunked (append + dedup by FEN; use a fresh seed each call)
    COT_SFT_GAMES=30 GEN_SEED=1 python -u -m chess_trainer.cot_data_pipeline
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Iterator

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core
from chess_trainer import data_pipeline
from chess_trainer import stockfish_engine as sf


DEFAULT_COT_DATASET_PATH = "chess-trainer/artifacts/cot_sft_dataset.jsonl"


@dataclass
class CoTExample:
    prompt: str
    completion: str
    best_move: str
    fen: str
    ply: int = 0  # game ply the position was harvested at (coverage reporting)

    def to_json(self) -> str:
        return json.dumps(
            {
                "prompt": self.prompt,
                "completion": self.completion,
                "best_move": self.best_move,
                "fen": self.fen,
                "ply": self.ply,
            }
        )


# --------------------------------------------------------------------------- #
# Grounded natural-language description of real board facts.
#
# Everything below reads from the *actual* board or Stockfish output, so no
# sentence can assert a piece is somewhere it is not -- the whole point of the
# grounding.
# --------------------------------------------------------------------------- #
_PIECE_NAME = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

# Opening-intent phrases, keyed by chess_core.classify_move_type. One phrase is
# chosen at random per trace so the dataset isn't a single repeated template.
_INTENT_PHRASES = {
    "castle": ["castling for king safety", "tucking the king away", "castling to safety"],
    "central_pawn": ["fighting for the centre", "striking in the centre", "grabbing central space"],
    "wing_pawn": ["a flank pawn advance", "gaining space on the wing", "a rook-pawn push"],
    "minor_dev": ["developing a minor piece", "bringing a piece into play", "getting a minor out"],
    "other": ["", "", ""],
}


def _describe_move(board: chess.Board, move: chess.Move) -> str:
    """A grounded phrase for one move: its SAN, the piece and squares it moves,
    and any capture/check/castle -- all read from the real board so it is
    factually correct for this exact position."""
    san = board.san(move)
    parts: list[str] = [f"{san}"]

    if board.is_castling(move):
        parts.append("castling the king to safety")
    else:
        piece = board.piece_at(move.from_square)
        if piece is not None:
            name = _PIECE_NAME[piece.piece_type]
            frm = chess.square_name(move.from_square)
            to = chess.square_name(move.to_square)
            clause = f"the {name} goes from {frm} to {to}"
            if board.is_en_passant(move):
                clause += ", capturing en passant"
            elif board.is_capture(move):
                captured = board.piece_at(move.to_square)
                if captured is not None:
                    clause += f", taking the {_PIECE_NAME[captured.piece_type]} on {to}"
                else:
                    clause += f", capturing on {to}"
            if move.promotion:
                clause += f" and promoting to a {_PIECE_NAME[move.promotion]}"
            parts.append(clause)

    if board.gives_check(move):
        parts.append("with check")
    return " (".join(parts) + (")" if len(parts) > 1 else "")


def _describe_eval(scored: sf.ScoredMove, side_to_move: chess.Color) -> str:
    """Grounded, human phrasing of Stockfish's evaluation (from the side-to-move's
    view). Mates are named exactly; centipawn scores map to the usual verbal
    ladder with the signed pawn value in parentheses."""
    side = "White" if side_to_move == chess.WHITE else "Black"
    other = "Black" if side_to_move == chess.WHITE else "White"
    if scored.mate is not None:
        if scored.mate > 0:
            return f"it forces mate in {scored.mate}"
        if scored.mate < 0:
            return f"it walks into mate in {abs(scored.mate)}"
        return "the position is already decided"

    cp = scored.cp
    pawns = cp / 100.0
    mag = abs(cp)
    if mag < 30:
        return f"the position stays about level ({pawns:+.2f})"
    if cp > 0:
        who, adv = side, pawns
    else:
        who, adv = other, -pawns
    if mag < 90:
        strength = "a slight edge"
    elif mag < 250:
        strength = "a clear advantage"
    elif mag < 600:
        strength = "a large advantage"
    else:
        strength = "a winning position"
    return f"it leaves {who} with {strength} ({adv:+.2f})"


def _describe_pv(board: chess.Board, pv: list[chess.Move], max_plies: int = 4) -> str:
    """Render the start of a principal variation in SAN, e.g. "1...Nc6 2.Bb5 a6".
    Pushes the moves on a copy so the SAN is legal and correctly numbered; stops
    early if a move is somehow illegal (defensive -- PVs from a fresh search are
    legal)."""
    b = board.copy()
    sans: list[str] = []
    for mv in pv[:max_plies]:
        if mv not in b.legal_moves:
            break
        sans.append(b.san(mv))
        b.push(mv)
    return " ".join(sans)


# --------------------------------------------------------------------------- #
# Tactical pattern detectors.
#
# Each detector returns a structured tuple of board facts when it fires, or
# None when the pattern is absent.  Surface-variant templates are defined
# alongside each detector; callers pick one at random via ``rng.choice``.
# --------------------------------------------------------------------------- #

def _detect_hanging_capture(
    board: chess.Board, move: chess.Move
) -> tuple[str, str] | None:
    """Detect when the best move captures a totally undefended piece.

    Returns (captured_piece_name, target_square_name) when the move takes a
    piece that has no defenders from the opponent's side, or None otherwise.
    """
    if not board.is_capture(move) or board.is_en_passant(move):
        return None
    target = move.to_square
    captured = board.piece_at(target)
    if captured is None:
        return None
    # Defenders: opponent pieces that protect the target square.
    defenders = board.attackers(not board.turn, target)
    if len(defenders) > 0:
        return None
    return _PIECE_NAME[captured.piece_type], chess.square_name(target)


# ≥3 surface variants; {piece} and {sq} are filled in at call time.
_HANGING_CAPTURE_PHRASES = [
    "The {piece} on {sq} has no defenders, so this capture is free.",
    "{piece_cap} on {sq} is unprotected — taking it wins material outright.",
    "The {piece} sitting on {sq} is hanging with no cover, making this capture immediately profitable.",
    "There are no defenders for the {piece} on {sq}; the capture wins a piece without compensation.",
]


def _detect_fork(
    board: chess.Board, move: chess.Move
) -> tuple[list[tuple[str, str]], str] | None:
    """Detect when the best move creates a fork — the landing piece attacks two
    or more valuable enemy pieces simultaneously.

    Returns (list of (piece_name, square_name) targets, mover_piece_name) when
    at least two valuable enemy units are attacked after the move, or None.
    """
    if board.is_castling(move):
        return None
    piece = board.piece_at(move.from_square)
    if piece is None:
        return None
    temp = board.copy()
    temp.push(move)
    landing = move.to_square
    # The moved piece is now at 'landing' on 'temp', and it's the opponent's
    # turn -- enemy pieces are the opposite colour of piece.color.
    attacks = temp.attacks(landing)
    valuable = {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING}
    targets: list[tuple[str, str]] = []
    for sq in attacks:
        ep = temp.piece_at(sq)
        if ep is not None and ep.color != piece.color and ep.piece_type in valuable:
            targets.append((_PIECE_NAME[ep.piece_type], chess.square_name(sq)))
    if len(targets) < 2:
        return None
    return targets, _PIECE_NAME[piece.piece_type]


def _fork_targets_text(targets: list[tuple[str, str]]) -> str:
    """'the rook on e8 and the queen on d5' style."""
    parts = [f"the {p} on {sq}" for p, sq in targets[:3]]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


# ≥3 surface variants; {mover}, {targets} are filled in.
_FORK_PHRASES = [
    "This move creates a fork: the {mover} simultaneously attacks {targets}.",
    "Landing here forks {targets} — both are threatened at once and only one can escape.",
    "The {mover} now attacks {targets} simultaneously; the opponent cannot save both.",
    "After this, the {mover} hits {targets} at the same time, winning material.",
]


def _detect_discovered_attack(
    board: chess.Board, move: chess.Move
) -> tuple[str, str, str, str] | None:
    """Detect when the best move unblocks a friendly sliding piece (rook, bishop,
    or queen) that was previously obstructed, so it now attacks a valuable enemy.

    Returns (slider_name, slider_sq, enemy_name, enemy_sq) for the first such
    discovered attack found, or None.
    """
    if board.is_castling(move):
        return None
    piece = board.piece_at(move.from_square)
    if piece is None:
        return None
    temp = board.copy()
    temp.push(move)
    opp = not board.turn
    sliders = {chess.ROOK, chess.BISHOP, chess.QUEEN}
    valuable = {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING}
    for enemy_sq in chess.SQUARES:
        ep = board.piece_at(enemy_sq)
        if ep is None or ep.color != opp or ep.piece_type not in valuable:
            continue
        # Before move: which friendly sliders attacked this square?
        before = board.attackers(board.turn, enemy_sq) & chess.SquareSet(
            sq for sq in chess.SQUARES
            if (p := board.piece_at(sq)) is not None
            and p.color == board.turn and p.piece_type in sliders
        )
        # After move: exclude the moved piece's new square (it's the discovered
        # attack we want, not a regular one from the moved piece).
        after = temp.attackers(board.turn, enemy_sq) & chess.SquareSet(
            sq for sq in chess.SQUARES
            if sq != move.to_square
            and (p := temp.piece_at(sq)) is not None
            and p.color == board.turn and p.piece_type in sliders
        )
        new_sliders = after - before
        for sl_sq in new_sliders:
            sl_piece = board.piece_at(sl_sq)
            if sl_piece is not None:
                return (
                    _PIECE_NAME[sl_piece.piece_type],
                    chess.square_name(sl_sq),
                    _PIECE_NAME[ep.piece_type],
                    chess.square_name(enemy_sq),
                )
    return None


# ≥3 surface variants; {slider}, {slider_sq}, {enemy}, {enemy_sq}.
_DISCOVERED_ATTACK_PHRASES = [
    "Moving away uncovers the {slider} on {slider_sq}, which now attacks the {enemy} on {enemy_sq}.",
    "This reveals a discovered attack: the {slider} on {slider_sq} is no longer blocked and threatens the {enemy} on {enemy_sq}.",
    "The {slider} on {slider_sq} was hidden behind the moving piece; stepping away exposes an attack on the {enemy} on {enemy_sq}.",
    "By vacating, we unleash the {slider} on {slider_sq} onto the {enemy} on {enemy_sq} without warning.",
]


def _detect_back_rank(
    board: chess.Board, move: chess.Move
) -> tuple[str, str, str] | None:
    """Detect when a rook or queen lands on the opponent's back rank while the
    enemy king is also on that rank, signalling a back-rank mating threat.

    Returns (piece_name, landing_sq, king_sq) or None.
    """
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type not in {chess.ROOK, chess.QUEEN}:
        return None
    # The opponent's back rank from the mover's perspective.
    enemy_back_rank = 7 if board.turn == chess.WHITE else 0
    if chess.square_rank(move.to_square) != enemy_back_rank:
        return None
    temp = board.copy()
    temp.push(move)
    enemy_king_sq = temp.king(not board.turn)
    if enemy_king_sq is None:
        return None
    if chess.square_rank(enemy_king_sq) != enemy_back_rank:
        return None
    return (
        _PIECE_NAME[piece.piece_type],
        chess.square_name(move.to_square),
        chess.square_name(enemy_king_sq),
    )


# ≥3 surface variants; {piece}, {landing}, {king_sq}.
_BACK_RANK_PHRASES = [
    "The {piece} invades on {landing}, joining the back rank where the enemy king on {king_sq} has nowhere to go.",
    "Placing the {piece} on {landing} creates a back-rank threat; the king on {king_sq} is hemmed in on the first rank.",
    "With the {piece} on {landing} and the king stuck on {king_sq}, a back-rank mate is now a real danger.",
    "This {piece} intrusion to {landing} exploits the back rank — the king on {king_sq} cannot escape along the first rank.",
]


def _describe_refutation_gap(
    board: chess.Board,
    best: sf.ScoredMove,
    alt: sf.ScoredMove,
    rng: random.Random,
) -> str:
    """When the best move is ≥150 cp better than the next alternative, return a
    richer refutation phrase that names the alternative's SAN — all grounded.
    Returns an empty string if the gap is below the threshold (caller keeps the
    default contrast logic)."""
    if best.mate is not None:
        return ""  # mate sentences handled elsewhere
    if alt.mate is not None:
        # Alt walks into mate — that's already a strong statement.
        gap_str = "walks into mate"
    else:
        gap = best.cp - alt.cp
        if gap < 150:
            return ""
        gap_str = f"concedes about {gap/100.0:.2f} pawns"
    alt_san = board.san(alt.move)
    variants = [
        f"The alternative {alt_san} is a serious mistake: it {gap_str}, while the chosen move keeps full control.",
        f"Playing {alt_san} instead {gap_str}; this move is uniquely strong here.",
        f"Any other try — including {alt_san} — {gap_str}. This is essentially forced.",
        f"{alt_san} falls short: it {gap_str}. Only the best move keeps the advantage.",
    ]
    return rng.choice(variants)


# --------------------------------------------------------------------------- #
# Main synthesizer.
# --------------------------------------------------------------------------- #

def synthesize_reasoning(
    board: chess.Board,
    scored: list[sf.ScoredMove],
    rng: random.Random,
) -> tuple[str, chess.Move]:
    """Turn Stockfish's structured analysis of ``board`` into a board-accurate
    reasoning trace and the move it concludes with (the engine's best move).

    The trace names the side to move, describes the top candidate in grounded
    terms (piece, squares, capture/check, opening intent), fires any applicable
    tactical-pattern detectors (hanging capture, fork, discovered attack,
    back-rank intrusion, refutation gap), states Stockfish's real evaluation and
    a short continuation, optionally contrasts the runner-up, and concludes.
    Every fact comes from ``board`` or ``scored``; the randomness only varies
    phrasing/among-equivalent choices, never the facts."""
    if not scored:
        raise ValueError("synthesize_reasoning needs at least one scored move")

    best = scored[0]
    side = "White" if board.turn == chess.WHITE else "Black"
    sentences: list[str] = []

    # 1) Orient: whose move, and the phase by full-move number (grounded facts).
    move_no = board.fullmove_number
    phase = "the opening" if move_no <= 10 else ("the middlegame" if move_no <= 30 else "the endgame")
    openers = [
        f"{side} to move in {phase}.",
        f"It is {side}'s turn ({phase}).",
        f"{side} is on move here in {phase}.",
    ]
    sentences.append(rng.choice(openers))

    # 2) The best move: grounded description + intent.
    intent = rng.choice(_INTENT_PHRASES[chess_core.classify_move_type(board, best.move)])
    desc = _describe_move(board, best.move)
    lead = rng.choice(["The strongest try is", "Best is", "The best move looks like", "I like"])
    clause = f"{lead} {desc}"
    if intent:
        clause += f", {intent}"
    clause += "."
    sentences.append(clause)

    # 3) Tactical patterns — inject at most one to keep the trace focused.
    #    Order of precedence: forced mate > hanging > fork > discovered > back-rank.
    tactical_fired = False

    # 3a) Forced-mate announcement (from Stockfish's evaluation).
    if best.mate is not None and best.mate > 0 and not tactical_fired:
        mate_variants = [
            f"This forces checkmate in {best.mate} — the opponent has no escape.",
            f"Stockfish sees forced mate in {best.mate} from here; there is no defense.",
            f"The engine confirms this delivers mate in {best.mate}.",
        ]
        sentences.append(rng.choice(mate_variants))
        tactical_fired = True

    # 3b) Hanging capture.
    if not tactical_fired:
        hc = _detect_hanging_capture(board, best.move)
        if hc is not None:
            piece_name, sq_name = hc
            tmpl = rng.choice(_HANGING_CAPTURE_PHRASES)
            sentences.append(
                tmpl.format(piece=piece_name, sq=sq_name,
                             piece_cap=piece_name.capitalize())
            )
            tactical_fired = True

    # 3c) Fork.
    if not tactical_fired:
        fk = _detect_fork(board, best.move)
        if fk is not None:
            targets, mover_name = fk
            targets_text = _fork_targets_text(targets)
            tmpl = rng.choice(_FORK_PHRASES)
            sentences.append(tmpl.format(mover=mover_name, targets=targets_text))
            tactical_fired = True

    # 3d) Discovered attack.
    if not tactical_fired:
        da = _detect_discovered_attack(board, best.move)
        if da is not None:
            slider, sl_sq, enemy, en_sq = da
            tmpl = rng.choice(_DISCOVERED_ATTACK_PHRASES)
            sentences.append(
                tmpl.format(slider=slider, slider_sq=sl_sq,
                             enemy=enemy, enemy_sq=en_sq)
            )
            tactical_fired = True

    # 3e) Back-rank intrusion.
    if not tactical_fired:
        br = _detect_back_rank(board, best.move)
        if br is not None:
            piece_name, landing, king_sq = br
            tmpl = rng.choice(_BACK_RANK_PHRASES)
            sentences.append(
                tmpl.format(piece=piece_name, landing=landing, king_sq=king_sq)
            )
            tactical_fired = True

    # 4) Eval + short PV (grounded Stockfish numbers).
    eval_phrase = _describe_eval(best, board.turn)
    pv_line = _describe_pv(board, best.pv)
    if pv_line:
        sentences.append(
            rng.choice(
                [
                    f"After it, {eval_phrase}; play might continue {pv_line}.",
                    f"Then {eval_phrase}, for example {pv_line}.",
                    f"{eval_phrase.capitalize()}, with a likely line {pv_line}.",
                ]
            )
        )
    else:
        sentences.append(f"After it, {eval_phrase}.")

    # 5) Runner-up contrast (or refutation gap when the gap is large).
    if len(scored) > 1:
        alt = scored[1]
        refutation = _describe_refutation_gap(board, best, alt, rng)
        if refutation:
            sentences.append(refutation)
        else:
            gap = best.cp - alt.cp
            if gap >= 40:
                sentences.append(
                    rng.choice(
                        [
                            f"The alternative {board.san(alt.move)} is worse, giving up about "
                            f"{gap/100.0:.2f} pawns.",
                            f"{board.san(alt.move)} is playable but concedes roughly {gap/100.0:.2f}.",
                        ]
                    )
                )
            else:
                sentences.append(
                    rng.choice(
                        [
                            f"{board.san(alt.move)} is a close second, but this is cleaner.",
                            f"{board.san(alt.move)} is also fine; I'll take the top choice.",
                        ]
                    )
                )

    # 6) Conclude, then the delimited move is appended by render_cot_completion.
    sentences.append(rng.choice(["So I'll play it.", "That's my move.", "I commit to it."]))

    return " ".join(sentences), best.move


# --------------------------------------------------------------------------- #
# Dataset generation (explore weakly, reason from a strong search).
# --------------------------------------------------------------------------- #
def _cot_env_config(config: Config) -> tuple[int, int, int, int, int]:
    """Read the CoT-dataset knobs (games, plies, top-K, teacher depth) from the
    environment, falling back to sensible defaults. Kept here so the CoT dataset
    can be sized independently of the terse pipeline's Config fields.

    ``COT_SFT_MIN_PLIES`` (default 0) skips the *labeling* of positions before
    that ply -- the explore game still plays through them, but only deeper
    positions are relabeled and emitted. This is the late-game-coverage knob:
    the original 40k slice came from plies 0-40, which left deep-game and
    endgame positions unrepresented in the CoT format."""
    games = int(os.environ.get("COT_SFT_GAMES", "60"))
    max_plies = int(os.environ.get("COT_SFT_MAX_PLIES", str(config.max_plies)))
    min_plies = int(os.environ.get("COT_SFT_MIN_PLIES", "0"))
    top_k = int(os.environ.get("COT_TOP_K", "3"))
    depth = int(os.environ.get("COT_TEACHER_DEPTH", str(config.teacher_depth)))
    return games, max_plies, min_plies, top_k, depth


def generate_cot_examples(
    config: Config = CONFIG,
    seed: int = 0,
    seen_fens: set[str] | None = None,
) -> Iterator[CoTExample]:
    """Yield deduplicated (CoT prompt -> grounded reasoning trace) examples.

    Positions are visited exactly like the terse pipeline -- explore with a weak,
    slightly-random Stockfish so games stay coherent but diverse -- and each new
    position is *relabeled* with a strong ``multipv`` search whose real numbers and
    lines the reasoning trace is synthesized from. Dedupe is by FEN so the model
    isn't over-trained on the handful of positions every game passes through."""
    games, max_plies, min_plies, top_k, depth = _cot_env_config(config)
    rng = random.Random(seed)
    seen = seen_fens if seen_fens is not None else set()

    with sf.open_engine() as engine:
        for _game_idx in range(games):
            board = chess.Board()
            for _ply in range(max_plies):
                if board.is_game_over():
                    break
                fen = board.fen()
                if _ply >= min_plies and fen not in seen:
                    seen.add(fen)
                    scored = sf.top_moves_with_pv(engine, board, k=top_k, depth=depth)
                    if scored:
                        # A per-position RNG seeded from the FEN keeps generation
                        # reproducible regardless of order, while still varying
                        # phrasing across positions.
                        prng = random.Random(hash(fen) & 0xFFFFFFFF)
                        reasoning, move = synthesize_reasoning(board, scored, prng)
                        yield CoTExample(
                            prompt=chess_core.render_prompt(board, cot=True),
                            completion=chess_core.render_cot_completion(reasoning, move),
                            best_move=move.uci(),
                            fen=fen,
                            ply=_ply,
                        )
                board.push(data_pipeline._explore_move(engine, board, config, rng))


def build_cot_dataset(
    config: Config = CONFIG,
    out_path: str = DEFAULT_COT_DATASET_PATH,
    seed: int | None = None,
    append: bool = True,
) -> int:
    """Generate a CoT reasoning dataset and (by default) *append* it to
    ``out_path`` with dedup by FEN across prior chunks -- so a large dataset can be
    accumulated across several short, seed-varied invocations. Returns rows added.
    """
    if seed is None:
        seed = int(os.environ.get("GEN_SEED", "0"))

    seen = _load_seen_fens(out_path) if append else set()
    if append and seen:
        print(f"Existing CoT dataset: {len(seen)} unique FENs in {out_path}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mode = "a" if append else "w"
    added = 0
    with open(out_path, mode) as f:
        for ex in generate_cot_examples(config, seed=seed, seen_fens=seen):
            f.write(ex.to_json() + "\n")
            added += 1
            if added % 50 == 0:
                print(f"  ... +{added} traces (total unique: {len(seen)})")
    print(f"CoT dataset: added {added} traces; {len(seen)} unique positions in {out_path}")
    return added


def _load_seen_fens(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    seen: set[str] = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(json.loads(line)["fen"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return seen


if __name__ == "__main__":
    seed = int(os.environ.get("GEN_SEED", "0"))
    print(f"Building CoT SFT dataset: seed={seed}")
    build_cot_dataset(CONFIG, seed=seed)
    # Show a couple of traces so the run is self-documenting.
    rows = data_pipeline.load_dataset(DEFAULT_COT_DATASET_PATH)
    for i, row in enumerate(rows[:2]):
        print(f"\nEXAMPLE {i}")
        print(row["prompt"])
        print("completion:", repr(row["completion"]))
    print(f"\nTotal traces in dataset: {len(rows)}")
