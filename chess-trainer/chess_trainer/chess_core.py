"""
chess_core -- the "language" the model reads and writes
=======================================================

A language model does not understand chessboards; it understands *text*. So the
very first design decision in this whole project is:

    How do we describe a chess position as a string, and what string do we
    expect back as "the move"?

That choice matters more than almost anything else. Get it wrong and even a
strong model will look hopeless; get it right and a small model can learn quickly.
This module owns that choice, in one place, so both training and playing use the
exact same format. ``python-chess`` is our source of truth for the rules -- we
never re-implement chess logic, we only *format* it.

Design decisions (and why)
--------------------------
* **UCI move notation** (e.g. ``e2e4``, ``g1f3``, ``e7e8q`` for promotion).
  UCI is unambiguous and trivial to parse and validate -- "from-square,
  to-square, optional promotion". SAN (``Nf3``) is prettier but ambiguous to
  generate and annoying to parse. For a *learning* project, unambiguous wins.

* **We give the model both the move history and the FEN.** The move list gives
  context (openings, plans); the FEN (Forsyth-Edwards Notation) is a complete
  snapshot of the position so the model never has to replay the whole game in its
  head to know where the pieces are.

* **We deliberately do NOT list the legal moves in the prompt.** It would make
  the task easier, but our headline goal is for the model to *learn* legality on
  its own -- that is the single biggest edge it will have over a generic chat
  model. Handing it the answer would defeat the lesson.

* **The answer is a single line.** We stop generation at the first newline, so
  the model's job is: read the position, emit one move, stop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chess


# ---------------------------------------------------------------------------
# The prompt format.
#
# Keeping these as module constants (rather than f-strings sprinkled around)
# means the format is documented once and impossible to accidentally vary
# between training and inference -- a mismatch there is a classic, silent cause
# of "why is my fine-tuned model suddenly terrible?".
# ---------------------------------------------------------------------------

INSTRUCTION = (
    "You are a chess engine. Given the position below, respond with the single "
    "best move in UCI notation (for example: e2e4). Respond with only the move."
)

# Note the trailing space after "UCI):" -- the model's answer begins right there.
PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Best move (UCI):"
)

# The same prompt with the engine-free perception block spliced in between the
# position and the answer line (task #437, :mod:`chess_trainer.perception`).
# Opt-in: only corpora and checkpoints that asked for it ever see it.
PERCEPTION_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "{perception}\n"
    "Best move (UCI):"
)

# The completion we train the model to produce: a leading space, the move, and a
# newline that doubles as our stop token. The leading space keeps tokenization
# stable (many tokenizers treat " e2e4" and "e2e4" as different tokens).
COMPLETION_TEMPLATE = " {move}\n"

# Generation stops at a newline: one move per answer.
STOP_SEQUENCES = ["\n"]


# ---------------------------------------------------------------------------
# Chain-of-thought (CoT) prompt format -- the isolated, opt-in experiment.
#
# Instead of "read position -> emit one move -> stop at the first newline", CoT
# invites the model to *reason* (multiple lines are now allowed) and then commit
# to a single final move wrapped in <move>...</move> tags. Two consequences that
# the rest of the pipeline must respect:
#   * we can no longer stop at the first newline (that would truncate the
#     reasoning) -- we stop at the closing </move> tag instead, and
#   * move parsing must pull the *delimited final move* out of a long completion,
#     not the first whitespace token (see :func:`parse_cot_move`).
# The <move></move> delimiter is deliberately unlikely to appear inside prose, so
# the final answer is unambiguous and cheap to extract.
# ---------------------------------------------------------------------------
COT_INSTRUCTION = (
    "You are a chess engine. Think step by step about the position in a few short "
    "sentences, then commit to a single best move. Give that move in UCI notation "
    "wrapped in <move></move> tags, for example: <move>e2e4</move>. Stop right "
    "after the closing </move> tag."
)

# Note: this ends with "Reasoning:" (not "Best move (UCI):") to prime a thinking
# trace rather than an immediate move.
COT_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Reasoning:"
)

# CoT twin of PERCEPTION_PROMPT_TEMPLATE, so a blended (terse + ~8% CoT) corpus
# can carry the perception block on *every* row rather than only the terse ones.
COT_PERCEPTION_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "{perception}\n"
    "Reasoning:"
)

# Generation stops once the model closes the move tag, so any post-move rambling
# is never generated (bounding the token cost of the experiment).
COT_STOP_SEQUENCES = ["</move>"]

# Matches the contents of a <move> tag. The closing tag is optional because the
# sampler's stop sequence (</move>) is stripped from the returned text, so a
# well-behaved completion ends "...<move>e2e4" with no closing tag.
_MOVE_TAG_RE = re.compile(r"<move>\s*([^<\n]+?)\s*(?:</move>|$)", re.IGNORECASE)

# A loose UCI move pattern for the graceful fallback when no tag is present.
_UCI_RE = re.compile(r"[a-h][1-8][a-h][1-8][qrbnQRBN]?")


def board_from_uci_moves(moves_uci: list[str]) -> chess.Board:
    """Replay a list of UCI moves from the standard start position.

    Returns the resulting :class:`chess.Board`. Raises ``ValueError`` if a token
    is not valid UCI *or* if the move is illegal in the current position -- we
    check ``move in board.legal_moves`` explicitly because ``Board.push`` does not
    validate legality on its own. Callers building datasets rely on this to reject
    corrupt games.
    """
    board = chess.Board()
    for uci in moves_uci:
        move = chess.Move.from_uci(uci)  # raises ValueError on malformed UCI
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {uci!r} in position {board.fen()}")
        board.push(move)
    return board


def settled_outcome(board: chess.Board) -> chess.Outcome | None:
    """Game-over test for *serving*: forced ends plus draws that have actually
    happened -- never draws a side merely *could* claim with a hypothetical
    move (task #530).

    ``board.outcome(claim_draw=True)`` declares a draw whenever the side to
    move could reach a third repetition (or the fifty-move mark) with *some*
    legal move. The webapp used it as its game-over test, so a winning engine
    was drawn on the spot the moment one of its legal moves happened to repeat
    -- before the draw-avoidance guard (which excludes exactly that move) ever
    ran. Production game 2026-08-07 drew at +14 material this way with 41
    non-repeating moves available.

    This helper matches how Lichess adjudicates instead: mate / stalemate /
    insufficient material / 75-move / 5-fold via ``board.outcome()``, plus a
    draw only when the current position has *actually* occurred three times or
    the halfmove clock has *actually* reached the fifty-move mark. Repetition
    detection walks the move stack, so callers must pass a board built from
    the full game history (same contract as the draw guard)."""
    out = board.outcome()
    if out is not None:
        return out
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


def perception_default() -> bool:
    """Whether ``render_prompt`` adds the perception block when not told.

    Set once per process from ``CHESS_PERCEPTION`` (see
    :mod:`chess_trainer.perception`) and overridable with
    :func:`set_perception_default`, so a corpus build, an in-training bench, a
    wide bench and a ladder run all agree on the prompt format without every
    call site growing a flag. The webapp does NOT use it: it serves several
    checkpoints from one process, so it passes ``perception=`` explicitly per
    checkpoint.
    """
    global _PERCEPTION_DEFAULT
    if _PERCEPTION_DEFAULT is None:
        from chess_trainer import perception as _perception

        _PERCEPTION_DEFAULT = _perception.enabled_from_env()
    return _PERCEPTION_DEFAULT


def set_perception_default(enabled: bool) -> None:
    """Pin the process-wide perception default (e.g. from a registry entry)."""
    global _PERCEPTION_DEFAULT
    _PERCEPTION_DEFAULT = bool(enabled)


def set_perception_from_entry(entry: dict | None) -> bool:
    """Adopt a checkpoint's own prompt format for this process.

    Single-checkpoint drivers (wide bench, Elo ladder) must render the prompt
    the checkpoint was trained on, or the numbers measure a format mismatch
    rather than the model. An explicit ``CHESS_PERCEPTION`` in the environment
    still wins, so a corpus build or a deliberate cross-format probe can pin
    the format by hand. Returns the resulting default.
    """
    import os

    from chess_trainer import checkpoints, perception as _perception

    if os.environ.get(_perception.ENV_VAR):
        return perception_default()
    set_perception_default(checkpoints.is_perception(entry))
    return perception_default()


_PERCEPTION_DEFAULT: bool | None = None


def render_prompt(
    board: chess.Board, cot: bool = False, perception: bool | None = None
) -> str:
    """Turn a live board into the exact prompt string the model is trained on.

    We reconstruct the move history from ``board.move_stack`` so that a board
    produced *any* way (loaded from FEN + moves, or played out interactively)
    renders identically. With ``cot=True`` we emit the chain-of-thought prompt
    (reason first, then a delimited final move) instead of the terse one. With
    ``perception=True`` (default: :func:`perception_default`) the engine-free
    board diagram / attack map block is spliced in before the answer line.
    """
    moves = " ".join(m.uci() for m in board.move_stack) or "(none)"
    side = "white" if board.turn == chess.WHITE else "black"
    if perception is None:
        perception = perception_default()
    instruction = COT_INSTRUCTION if cot else INSTRUCTION
    if perception:
        from chess_trainer import perception as _perception

        template = COT_PERCEPTION_PROMPT_TEMPLATE if cot else PERCEPTION_PROMPT_TEMPLATE
        return template.format(
            instruction=instruction,
            moves=moves,
            fen=board.fen(),
            side=side,
            perception=_perception.perception_block(board),
        )
    template = COT_PROMPT_TEMPLATE if cot else PROMPT_TEMPLATE
    return template.format(
        instruction=instruction,
        moves=moves,
        fen=board.fen(),
        side=side,
    )


def render_completion(move: chess.Move) -> str:
    """The target string for a given move (used when building SFT examples)."""
    return COMPLETION_TEMPLATE.format(move=move.uci())


# The chain-of-thought SFT target: a reasoning trace, then the final move wrapped
# in a <move> tag on its own line. The leading space keeps tokenization stable
# (the prompt ends with "Reasoning:" and the trace begins right after it), and the
# trailing </move> is the exact token the sampler stops on -- so what we train the
# model to produce and what we let it generate at inference are byte-identical.
COT_COMPLETION_TEMPLATE = " {reasoning}\n<move>{move}</move>"


def render_cot_completion(reasoning: str, move: chess.Move) -> str:
    """The CoT SFT target for a (reasoning, move) pair.

    ``reasoning`` is the board-accurate natural-language trace (see
    :mod:`cot_data_pipeline`); the move is emitted last, in UCI, inside the
    ``<move></move>`` tag that :func:`parse_cot_move` extracts and that
    ``COT_STOP_SEQUENCES`` stops on. We normalise internal whitespace so a trace
    that wandered onto multiple lines still trains as one clean reasoning block
    ending in exactly one tag."""
    reasoning = " ".join(reasoning.split())
    return COT_COMPLETION_TEMPLATE.format(reasoning=reasoning, move=move.uci())


# ---------------------------------------------------------------------------
# Move classification -- one shared definition of "passive vs developing", so
# that the RL collapse diagnostics and the development eval can never silently
# disagree about what "passive" means.
# ---------------------------------------------------------------------------

# Pawn files, classified by opening intent (files are 0=a .. 7=h).
CENTRAL_PAWN_FILES = frozenset({3, 4})          # d, e -- fight for the centre
WING_PAWN_FILES = frozenset({0, 1, 6, 7})       # a, b, g, h -- the wing-pawn habit
# (c and f pawns are neither; they classify as "other".)

# Home squares of the minor pieces, by colour. A knight/bishop leaving one of
# these is "developing"; one that never does has stayed home.
KNIGHT_HOME = {chess.WHITE: {chess.B1, chess.G1}, chess.BLACK: {chess.B8, chess.G8}}
BISHOP_HOME = {chess.WHITE: {chess.C1, chess.F1}, chess.BLACK: {chess.C8, chess.F8}}

# The categories classify_move_type can return, in one place so callers can build
# tallies without hard-coding the strings.
MOVE_TYPES = ("castle", "central_pawn", "wing_pawn", "minor_dev", "other")


def classify_move_type(board: chess.Board, move: chess.Move) -> str:
    """Categorise a *legal* move by opening intent. Returns one of:

    * ``"castle"``       -- the king castles (development + king safety).
    * ``"central_pawn"`` -- a d/e-pawn push (fights for the centre).
    * ``"wing_pawn"``    -- an a/b/g/h-pawn push (the wing-pawn shuffling habit).
    * ``"minor_dev"``    -- a knight/bishop leaving its home square (developing).
    * ``"other"``        -- everything else (c/f pawns, major pieces, king/rook
      repositioning, already-developed minors).

    ``move`` must be legal on ``board`` -- the moving piece is read from
    ``move.from_square``. This is the single shared definition of "passive vs
    developing" used by both the RL collapse diagnostics and the development
    benchmark.
    """
    if board.is_castling(move):
        return "castle"
    piece = board.piece_at(move.from_square)
    if piece is None:
        return "other"
    if piece.piece_type == chess.PAWN:
        f = chess.square_file(move.from_square)
        if f in CENTRAL_PAWN_FILES:
            return "central_pawn"
        if f in WING_PAWN_FILES:
            return "wing_pawn"
        return "other"
    if piece.piece_type == chess.KNIGHT and move.from_square in KNIGHT_HOME[piece.color]:
        return "minor_dev"
    if piece.piece_type == chess.BISHOP and move.from_square in BISHOP_HOME[piece.color]:
        return "minor_dev"
    return "other"


@dataclass
class ParsedMove:
    """The result of trying to interpret the model's raw text output.

    We keep this richer than a bare ``Move | None`` because *why* parsing failed
    is exactly what we want to measure and reward during RL:

    * ``move``      -- the parsed, legal move (or ``None``).
    * ``raw``       -- the model's first token/word, for logging.
    * ``well_formed`` -- did it look like a UCI move at all?
    * ``legal``     -- is it legal in this position?
    * ``format_ok`` -- (CoT only) was the final move recovered from a proper
      ``<move></move>`` tag rather than the fallback scanner? Always ``True`` for
      the terse path, where there is no delimiter to comply with.
    """

    move: chess.Move | None
    raw: str
    well_formed: bool
    legal: bool
    format_ok: bool = True


def parse_model_move(text: str, board: chess.Board) -> ParsedMove:
    """Interpret the model's generated text as a move on ``board``.

    This is intentionally forgiving about *surrounding* noise (whitespace, a
    trailing newline, the model adding a period) but strict about the move
    itself. The order of attempts:

    1. Take the first whitespace-separated token.
    2. Try to read it as UCI. Most of the time this is the whole story.
    3. Fall back to SAN (``Nf3``) in case the model answers in that style.
    4. Whatever we get, check it against the real list of legal moves.

    We never trust the model's claim that a move is legal -- python-chess is the
    referee.
    """
    raw = text.strip().split()[0] if text.strip() else ""
    if not raw:
        return ParsedMove(move=None, raw="", well_formed=False, legal=False)

    # Strip trailing punctuation the model sometimes adds ("e2e4." -> "e2e4").
    cleaned = raw.rstrip(".,;:!")

    move: chess.Move | None = None
    well_formed = False

    # Attempt 1: UCI (our trained format).
    try:
        candidate = chess.Move.from_uci(cleaned.lower())
        well_formed = True
        move = candidate
    except ValueError:
        # Attempt 2: SAN, just in case.
        try:
            candidate = board.parse_san(cleaned)
            well_formed = True
            move = candidate
        except (ValueError, AssertionError):
            move = None

    legal = move is not None and move in board.legal_moves
    if not legal:
        # A well-formed but illegal move is still "not a move we can play".
        # We keep `move` for logging but signal illegality via `legal`.
        pass

    return ParsedMove(move=move if legal else None, raw=raw, well_formed=well_formed, legal=legal)


def parse_cot_move(text: str, board: chess.Board) -> ParsedMove:
    """Interpret a *chain-of-thought* completion as a move on ``board``.

    The terse parser takes the first whitespace token -- exactly wrong here, where
    the first token is the start of the reasoning ("The", "Black", ...). Instead we
    pull the model's *delimited final move* out of the (possibly long) completion:

    1. **Preferred:** the last ``<move>...</move>`` tag. The closing tag is optional
       because the sampler's stop sequence (``</move>``) is stripped from the text,
       so a well-behaved answer ends ``...<move>e2e4``. If the tag holds a
       well-formed move we return it with ``format_ok=True`` (even if it turns out
       illegal -- the model used the format, it just chose a bad move).
    2. **Graceful fallback:** if there is no usable tag, scan the whole completion
       for UCI-looking tokens and return the *last legal* one, marked
       ``format_ok=False`` (a reward penalty nudges the model back to the format).
    3. If nothing legal is found, report the last UCI-ish token (or a snippet) for
       logging, ``legal=False``.
    """
    # 1) Preferred: the last <move> tag.
    tags = _MOVE_TAG_RE.findall(text)
    if tags:
        inner = tags[-1].strip()
        candidate = inner.split()[0] if inner else ""
        parsed = parse_model_move(candidate, board)
        if parsed.well_formed:
            return ParsedMove(
                move=parsed.move,
                raw=candidate,
                well_formed=True,
                legal=parsed.legal,
                format_ok=True,
            )

    # 2) Fallback: last legal UCI-looking token anywhere in the completion.
    found = _UCI_RE.findall(text)
    for tok in reversed(found):
        parsed = parse_model_move(tok, board)
        if parsed.legal:
            return ParsedMove(move=parsed.move, raw=tok, well_formed=True, legal=True, format_ok=False)

    # 3) Nothing legal -- surface the best diagnostic we can for logging.
    if found:
        parsed = parse_model_move(found[-1], board)
        return ParsedMove(
            move=None, raw=found[-1], well_formed=parsed.well_formed, legal=False, format_ok=False
        )
    return ParsedMove(move=None, raw=text.strip()[:16], well_formed=False, legal=False, format_ok=False)


# ---------------------------------------------------------------------------
# Native Qwen3 "thinking" mode -- the *borrowed* reasoning path (opt-in).
#
# Everything above drives Qwen3 as a raw base-completion model: plain-text
# prompts, no chat template, no special tokens. Qwen3 is really a hybrid reasoning
# model, though -- through its instruct chat template it will emit a native
# ``<think>...</think>`` trace and then an answer. This section is the format for
# *that* path, kept here so all prompt/parse decisions still live in one module.
#
# Two differences from the terse/CoT paths:
#   * the prompt is not our plain string but the model's own chat template with
#     ``enable_thinking=True`` (rendered in :func:`render_native_prompt`, which
#     needs the tokenizer -- the chat template is the tokenizer's, not ours), and
#   * the completion is ``<think> ...long reasoning... </think>\n\n<final move>``,
#     so the move is whatever legal UCI token follows the closing ``</think>``
#     (see :func:`parse_native_move`), and generation stops at ``<|im_end|>``.
# ---------------------------------------------------------------------------

# The user-turn content we put through the chat template. Same position facts as
# the terse prompt, but we let the model reason freely and only pin down the
# *answer format* (a UCI move) so the final move is cheap to extract. We do NOT
# list the legal moves -- the whole question is whether native reasoning tracks
# the board and stays legal on its own.
NATIVE_INSTRUCTION = (
    "You are a chess engine. Given the position below, work out the single best "
    "move. After your reasoning, give your final answer as that move in UCI "
    "notation (for example: e2e4) on its own line, and nothing else."
)

# Qwen3 closes the assistant turn with <|im_end|>; that is our stop sequence
# (stopping earlier -- e.g. at a newline -- would truncate the thinking trace).
NATIVE_STOP_SEQUENCES = ["<|im_end|>"]


def render_native_user_content(board: chess.Board) -> str:
    """The plain user-turn text (position facts + answer-format instruction) that
    :func:`render_native_prompt` wraps in the chat template. Kept separate and
    tokenizer-free so it is trivially testable."""
    moves = " ".join(m.uci() for m in board.move_stack) or "(none)"
    side = "white" if board.turn == chess.WHITE else "black"
    return (
        f"{NATIVE_INSTRUCTION}\n"
        f"Moves so far: {moves}\n"
        f"FEN: {board.fen()}\n"
        f"Side to move: {side}"
    )


def render_native_prompt(board: chess.Board, tokenizer) -> str:
    """Render the position through Qwen3's instruct chat template with native
    thinking enabled.

    Unlike the terse/CoT prompts this needs the model's own ``tokenizer`` because
    the chat template (with its ``<|im_start|>``/``<|im_end|>`` special tokens and
    the thinking toggle) belongs to the tokenizer, not to us. ``tokenize=False``
    returns the template as a *string*; our sampler encodes it with
    ``add_special_tokens=False``, which still collapses the literal special-token
    text into the correct single ids.
    """
    messages = [{"role": "user", "content": render_native_user_content(board)}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def parse_native_move(text: str, board: chess.Board) -> ParsedMove:
    """Interpret a native-thinking completion as a move on ``board``.

    The completion is a long ``<think>...</think>`` trace followed by the answer,
    so -- like the CoT parser and unlike the terse one -- we must not read the
    first token. We look for the final move in the *answer* region:

    1. **Preferred:** the text after the closing ``</think>`` tag; take the last
       legal UCI token there and mark ``format_ok=True`` (the model produced a
       clean post-thinking answer).
    2. If that region holds only a well-formed-but-illegal UCI move, report it with
       ``legal=False`` (still ``format_ok`` if the trace was properly closed).
    3. **Fallback:** if the trace never closed (truncated by the token budget) or
       held no move, scan the whole completion for the last legal UCI token,
       ``format_ok=False``.
    4. Nothing legal -- surface the best diagnostic token for logging.
    """
    closed = "</think>" in text
    answer = text.rsplit("</think>", 1)[1] if closed else text

    # 1) Preferred: last legal UCI token in the post-</think> answer. ``format_ok``
    #    tracks whether the trace actually closed -- a legal move recovered from a
    #    *truncated* (never-closed) trace is still not a clean delimited answer.
    in_answer = _UCI_RE.findall(answer)
    for tok in reversed(in_answer):
        parsed = parse_model_move(tok, board)
        if parsed.legal:
            return ParsedMove(move=parsed.move, raw=tok, well_formed=True, legal=True, format_ok=closed)

    # 2) Answer had a well-formed but illegal move -- report it as illegal.
    if in_answer:
        parsed = parse_model_move(in_answer[-1], board)
        return ParsedMove(
            move=None, raw=in_answer[-1], well_formed=parsed.well_formed, legal=False, format_ok=closed
        )

    # 3) Fallback: last legal UCI token anywhere (trace truncated / no clean answer).
    anywhere = _UCI_RE.findall(text)
    for tok in reversed(anywhere):
        parsed = parse_model_move(tok, board)
        if parsed.legal:
            return ParsedMove(move=parsed.move, raw=tok, well_formed=True, legal=True, format_ok=False)

    # 4) Nothing legal -- best diagnostic for logging.
    if anywhere:
        parsed = parse_model_move(anywhere[-1], board)
        return ParsedMove(
            move=None, raw=anywhere[-1], well_formed=parsed.well_formed, legal=False, format_ok=False
        )
    return ParsedMove(move=None, raw=text.strip()[:16], well_formed=False, legal=False, format_ok=False)


# ---------------------------------------------------------------------------
# Action-value format -- the *harness-assisted* policy class (opt-in, separate).
#
# Everything above asks the model "what is the move?" -- the raw-legality
# question this project's headline numbers are about. This section is a
# deliberately different question, from "Grandmaster-Level Chess Without
# Search" (arXiv 2402.04494): given a position AND one candidate move, predict
# a discretized Stockfish win-probability bucket for the position *after* that
# move. At play time the rules engine enumerates every legal move, the model
# scores each candidate, and the harness plays the argmax -- so legality is
# guaranteed *by construction*, not learned. Numbers measured under this policy
# must therefore always be reported as a separate "harness-assisted" class,
# never merged into the raw greedy/majority-vote legality numbers.
#
# The target is a SINGLE bucket letter (A = certain loss .. Z = certain win for
# the side to move) so that scoring a candidate costs one generated token and
# can read the answer distribution straight from first-token logprobs.
# ---------------------------------------------------------------------------

# Number of win-probability buckets. 26 so each bucket is one uppercase letter
# -- a single token under the Qwen tokenizer, which keeps per-candidate scoring
# one token of generation (and lets logprob scoring see all buckets at once).
# The paper uses K=128; at our feasibility scale the letter alphabet is plenty.
VALUE_BUCKETS = 26
VALUE_BUCKET_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Kept minimal: the full task description lives in the *user* prompt so the
# raw-completion and chat-formatted (Fireworks SFT) renderings stay consistent.
VALUE_SYSTEM_PROMPT = "You are a chess position evaluator."

VALUE_INSTRUCTION = (
    "You are a chess position evaluator. Given the position below and one "
    "candidate move, rate the winning chances for the side to move if it plays "
    "that move. Respond with a single letter from A to Z, where A means a "
    "certain loss and Z means a certain win. Respond with only the letter."
)

VALUE_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Candidate move (UCI): {move}\n"
    "Win bucket (A-Z):"
)

# One letter per answer; generation stops at a newline just like the terse path.
VALUE_STOP_SEQUENCES = ["\n"]


def win_prob_to_bucket(win_prob: float) -> int:
    """Map a win probability in [0, 1] to a bucket index 0..VALUE_BUCKETS-1."""
    p = min(max(float(win_prob), 0.0), 1.0)
    return min(int(p * VALUE_BUCKETS), VALUE_BUCKETS - 1)


def bucket_to_win_prob(bucket: int) -> float:
    """The midpoint win probability of a bucket (inverse of the discretization)."""
    b = min(max(int(bucket), 0), VALUE_BUCKETS - 1)
    return (b + 0.5) / VALUE_BUCKETS


def bucket_letter(bucket: int) -> str:
    return VALUE_BUCKET_LETTERS[min(max(int(bucket), 0), VALUE_BUCKETS - 1)]


def letter_to_bucket(letter: str) -> int | None:
    """Bucket index for a single letter, or ``None`` if it isn't one."""
    ch = letter.strip().upper()[:1]
    idx = VALUE_BUCKET_LETTERS.find(ch) if ch else -1
    return idx if idx >= 0 else None


def centipawns_to_win_prob(cp: float) -> float:
    """Stockfish centipawns (side-to-move view) -> win probability in [0, 1].

    The standard logistic used by the ChessBench paper (and Lichess):
    ``1 / (1 + exp(-0.00368208 * cp))``. Used only when we must self-label with
    a local Stockfish because the pre-labeled public source ran dry."""
    import math

    return 1.0 / (1.0 + math.exp(-0.00368208 * max(min(cp, 4000.0), -4000.0)))


def render_value_prompt(board_or_fen, move) -> str:
    """The value-query prompt for one (position, candidate move) pair.

    Accepts a :class:`chess.Board` or a FEN string, and a :class:`chess.Move`
    or UCI string, so the dataset builder (which streams FEN+UCI rows) never
    has to construct boards just to format a prompt."""
    if isinstance(board_or_fen, chess.Board):
        fen = board_or_fen.fen()
    else:
        fen = str(board_or_fen)
    side = "white" if fen.split()[1] == "w" else "black"
    uci = move.uci() if isinstance(move, chess.Move) else str(move)
    return VALUE_PROMPT_TEMPLATE.format(
        instruction=VALUE_INSTRUCTION, fen=fen, side=side, move=uci
    )


def render_value_completion(win_prob: float) -> str:
    """The SFT target for a value example: exactly one bucket letter.

    No leading space / trailing newline: the Fireworks SFT path trains through
    a chat template where the assistant turn is delimited by the template
    itself, so the bare letter is the whole assistant message."""
    return bucket_letter(win_prob_to_bucket(win_prob))


def parse_value_bucket(text: str) -> int | None:
    """Read a bucket index back out of a model completion, or ``None``.

    Forgiving about surrounding noise (whitespace, punctuation) but strict
    about the answer: the first non-space character must be a bucket letter."""
    return letter_to_bucket(text.strip())


# ---------------------------------------------------------------------------
# Dense enumerate-and-score CoT -- the "list every legal move, score each,
# commit the argmax" format (opt-in; the phase-2 experiment).
#
# This merges the value lane's dense within-position ranking signal with the
# policy lane's honest raw-text legality: unlike the harness-assisted value
# policy, the MODEL produces the legal-move list itself, so legality stays a
# learned skill and results can be reported alongside greedy/sampled legality.
#
# Format spec (see also chess-trainer/DENSE_COT_FORMAT.md):
#   * The completion begins with a newline, then ONE line per legal move, in
#     deterministic ascending alphanumeric UCI order (Python string sort):
#         <uci>:<LETTER>
#     where LETTER is one of the 26 win-probability buckets from the value
#     lane (A = certain loss .. Z = certain win for the side to move after
#     playing that move). One uppercase letter = one Qwen token.
#   * Then the final line commits the chosen move: <move>uci</move>. The
#     chosen move is fully derivable from the trace itself: the HIGHEST
#     bucket, ties broken by list order (i.e. alphabetically first).
#   * Generation stops at </move> (same stop as the custom CoT path), so the
#     existing <move>-tag parsers extract the final move unchanged.
# ---------------------------------------------------------------------------

DENSE_INSTRUCTION = (
    "You are a chess engine. First list every legal move in this position, one "
    "per line, in alphabetical order, in the form MOVE:SCORE -- the move in UCI "
    "notation and SCORE a single letter from A to Z rating the winning chances "
    "for the side to move after playing it (A = certain loss, Z = certain win). "
    "Then commit to the move with the best score, in UCI notation wrapped in "
    "<move></move> tags, for example: <move>e2e4</move>. Stop right after the "
    "closing </move> tag."
)

DENSE_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Scored legal moves:"
)

# Same stop as the custom CoT path: generation ends when the move tag closes.
DENSE_STOP_SEQUENCES = ["</move>"]

# One strict line of the enumeration: a UCI move, a colon, one bucket letter.
_DENSE_LINE_RE = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):([A-Z])$")


def render_dense_prompt(board: chess.Board) -> str:
    """The dense enumerate-and-score prompt for a live board."""
    moves = " ".join(m.uci() for m in board.move_stack) or "(none)"
    side = "white" if board.turn == chess.WHITE else "black"
    return DENSE_PROMPT_TEMPLATE.format(
        instruction=DENSE_INSTRUCTION, moves=moves, fen=board.fen(), side=side
    )


def dense_argmax(scored: list[tuple[str, int]]) -> str:
    """The move the dense trace commits to: highest bucket, ties broken by
    list order. With the canonical ascending-UCI ordering this is fully
    deterministic and derivable from the trace alone."""
    if not scored:
        raise ValueError("dense_argmax on an empty move list")
    best_uci, best_bucket = scored[0]
    for uci, bucket in scored[1:]:
        if bucket > best_bucket:
            best_uci, best_bucket = uci, bucket
    return best_uci


def render_dense_completion(scored: list[tuple[str, int]]) -> str:
    """The dense-CoT SFT target for one position.

    ``scored`` maps every legal move (UCI) to its bucket index 0..25; the list
    is sorted here into the canonical ascending-UCI order, so callers may pass
    any order. The committed move is computed by :func:`dense_argmax` -- the
    completion is always self-consistent by construction."""
    ordered = sorted(scored, key=lambda t: t[0])
    lines = "\n".join(f"{uci}:{bucket_letter(b)}" for uci, b in ordered)
    return f"\n{lines}\n<move>{dense_argmax(ordered)}</move>"


@dataclass
class DenseTrace:
    """A strict parse of a dense enumerate-and-score completion.

    * ``moves``          -- (uci, bucket_index) pairs from well-formed lines,
      in the order generated (duplicates preserved for diagnostics).
    * ``malformed_lines``-- non-empty pre-tag lines that did not match the
      strict ``uci:LETTER`` shape.
    * ``final_uci``      -- the committed move from the <move> tag, or None.
    """

    moves: list[tuple[str, int]]
    malformed_lines: int
    final_uci: str | None

    @property
    def listed_ucis(self) -> set[str]:
        return {u for u, _ in self.moves}


def parse_dense_trace(text: str) -> DenseTrace:
    """Strictly parse a dense completion into its enumeration + final move.

    Board-independent by design: the *enumeration-accuracy* metric compares
    ``listed_ucis`` against python-chess's true legal set separately, so this
    parser never consults a board and cannot silently launder an illegal
    enumeration. The final move is taken from the last <move> tag (closing
    tag optional -- the sampler strips its stop sequence)."""
    pre_tag = text.split("<move>", 1)[0]
    moves: list[tuple[str, int]] = []
    malformed = 0
    for line in pre_tag.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _DENSE_LINE_RE.match(line)
        if not m:
            malformed += 1
            continue
        bucket = letter_to_bucket(m.group(2))
        if bucket is None:  # defensive; the regex already enforces A-Z
            malformed += 1
            continue
        moves.append((m.group(1), bucket))
    tags = _MOVE_TAG_RE.findall(text)
    final = tags[-1].strip().split()[0] if tags and tags[-1].strip() else None
    return DenseTrace(moves=moves, malformed_lines=malformed, final_uci=final)


# ---------------------------------------------------------------------------
# Harness-enumerated "pick" format -- the second harness-assisted policy class
# (opt-in, separate; see the action-value section above for the first).
#
# Both dense-lane attempts died on the same wall: when the model must WRITE the
# legal-move list itself, the ~195-token trace tax compounds a 95% per-move
# legality rate into near-certain greedy forfeit. This format flips the
# objective: the harness (python-chess) enumerates the legal moves and puts
# them in the prompt; the model only has to CHOOSE one. Illegality disappears
# by construction, so the entire reward budget goes at strength.
#
# Design decisions:
#   * The legal list is sorted ascending-UCI -- the same deterministic ordering
#     convention as the dense format -- so the prompt is byte-stable per position.
#   * No "Moves so far" line: the FEN is a complete snapshot, and corpus
#     positions built from FEN-only public data have no history anyway; leaving
#     the line out keeps training and play prompts byte-identical in shape.
#   * The completion is exactly one <move>uci</move> tag (a leading space keeps
#     tokenization stable). Generation stops at </move>, so a pick costs a
#     handful of tokens -- no trace tax.
#   * The parser is STRICT about the pick: an off-list (illegal here) move is a
#     WRONG ANSWER (legal=False), never a crash; the harness decides what a
#     wrong answer costs (RL: the -1.0 floor; benchmark play: a substituted
#     move, tallied -- the game itself never forfeits).
#
# Numbers measured under this policy are a separate "harness-assisted" class:
# never merge them with the raw greedy/majority-vote legality numbers.
# ---------------------------------------------------------------------------

PICK_INSTRUCTION = (
    "You are a chess engine. Every legal move in the position below is listed. "
    "Choose the single best one and respond with it in UCI notation wrapped in "
    "<move></move> tags, for example: <move>e2e4</move>. Respond with only that "
    "tag."
)

PICK_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Legal moves: {legal}\n"
    "Best move:"
)

# The pick SFT target / expected completion: one delimited move, nothing else.
PICK_COMPLETION_TEMPLATE = " <move>{move}</move>"

# Generation stops when the tag closes -- a pick is a handful of tokens.
PICK_STOP_SEQUENCES = ["</move>"]


def legal_moves_sorted(board: chess.Board) -> list[str]:
    """Every legal move in canonical ascending-UCI order (the dense-format
    ordering convention) -- the single definition both the prompt renderer and
    any harness bookkeeping share."""
    return sorted(m.uci() for m in board.legal_moves)


def render_pick_prompt(board: chess.Board) -> str:
    """The harness-assisted pick prompt: position facts + the enumerated legal
    moves (sorted UCI). Works for any board with at least one legal move."""
    side = "white" if board.turn == chess.WHITE else "black"
    return PICK_PROMPT_TEMPLATE.format(
        instruction=PICK_INSTRUCTION,
        fen=board.fen(),
        side=side,
        legal=" ".join(legal_moves_sorted(board)),
    )


def render_pick_completion(move: chess.Move | str) -> str:
    """The pick SFT target for one move."""
    uci = move.uci() if isinstance(move, chess.Move) else str(move)
    return PICK_COMPLETION_TEMPLATE.format(move=uci)


def parse_pick_move(text: str, board: chess.Board) -> ParsedMove:
    """Interpret a pick completion as a move on ``board`` -- strictly.

    1. **Preferred:** the last ``<move>...</move>`` tag (closing tag optional --
       the sampler strips its stop sequence). ``format_ok=True``.
    2. **Fallback:** no tag at all -- try the first whitespace token as bare
       UCI, ``format_ok=False`` (a completion like " e2e4" chose a move but
       ignored the tag format).
    3. In both cases the pick is checked against the real legal set: a
       well-formed but off-list pick returns ``legal=False`` -- a *wrong
       answer* the caller penalises/substitutes, never a parse crash. No SAN
       fallback, no scanning prose for move-shaped tokens: the model was
       handed the list; anything but a clean pick is wrong.
    """
    tags = _MOVE_TAG_RE.findall(text)
    if tags:
        inner = tags[-1].strip()
        candidate = inner.split()[0] if inner else ""
        cleaned = candidate.rstrip(".,;:!").lower()
        try:
            move = chess.Move.from_uci(cleaned)
        except ValueError:
            return ParsedMove(move=None, raw=candidate, well_formed=False, legal=False, format_ok=True)
        legal = move in board.legal_moves
        return ParsedMove(
            move=move if legal else None,
            raw=candidate,
            well_formed=True,
            legal=legal,
            format_ok=True,
        )

    raw = text.strip().split()[0] if text.strip() else ""
    cleaned = raw.rstrip(".,;:!").lower()
    if cleaned:
        try:
            move = chess.Move.from_uci(cleaned)
        except ValueError:
            move = None
        if move is not None:
            legal = move in board.legal_moves
            return ParsedMove(
                move=move if legal else None,
                raw=raw,
                well_formed=True,
                legal=legal,
                format_ok=False,
            )
    return ParsedMove(move=None, raw=text.strip()[:16], well_formed=False, legal=False, format_ok=False)


# --------------------------------------------------------------------------- #
# Shortlist-pick format (task #187) -- the harness-assisted policy where the
# ENGINE proposes a top-K shortlist of good candidates and the model reasons
# about the position and picks one. Structurally different from the CLOSED
# full-enumeration pick lane above:
#   * only K near-reasonable candidates (discrimination among near-equals,
#     where reward spread is real by construction), never the full legal list;
#   * a CoT prompt (reasoning first, then <move>uci</move>) with move history,
#     matching the r1zero_v2 strict-format contract;
#   * candidates printed in ascending-UCI order so the ordering leaks no
#     engine ranking, and NO evals/rankings ever appear in the prompt;
#   * the parser matches strictly against the shortlist: an off-list pick --
#     even one legal on the board -- is a wrong answer (legal=False), and the
#     harness only ever plays a shortlist member.
# Design doc: docs/research/SHORTLIST_PICK_DESIGN.md.
# --------------------------------------------------------------------------- #
SHORTLIST_INSTRUCTION = (
    "You are a strong chess player. An engine has shortlisted candidate moves "
    "for the position below. Think step by step about the position, compare "
    "the candidates, then answer with the single best candidate in UCI "
    "notation wrapped in <move></move> tags, for example: <move>e2e4</move>. "
    "Only a listed candidate is a valid answer."
)

SHORTLIST_PROMPT_TEMPLATE = (
    "{instruction}\n"
    "Moves so far: {moves}\n"
    "FEN: {fen}\n"
    "Side to move: {side}\n"
    "Candidates: {candidates}\n"
    "Reasoning:"
)

# Same stop as the CoT path: generation ends when the move tag closes.
SHORTLIST_STOP_SEQUENCES = ["</move>"]


def render_shortlist_prompt(board: chess.Board, candidates: list[str]) -> str:
    """The shortlist-pick prompt: history + position facts + the K candidates
    in ascending-UCI order (order-neutral -- no ranking information leaks)."""
    moves = " ".join(m.uci() for m in board.move_stack) or "(none)"
    side = "white" if board.turn == chess.WHITE else "black"
    return SHORTLIST_PROMPT_TEMPLATE.format(
        instruction=SHORTLIST_INSTRUCTION,
        moves=moves,
        fen=board.fen(),
        side=side,
        candidates=" ".join(sorted(candidates)),
    )


def parse_shortlist_move(text: str, candidates: list[str]) -> ParsedMove:
    """Interpret a shortlist completion -- strictly against the shortlist.

    1. **Preferred:** the last ``<move>...</move>`` tag (``format_ok=True``).
    2. **Fallback:** no tag -- scan for the last UCI-shaped token
       (``format_ok=False``): the model chose a move but ignored the format.
    3. The pick must match a shortlist member exactly: a well-formed but
       off-list pick returns ``legal=False`` -- a *wrong answer* the caller
       penalises/substitutes, never a parse crash. No SAN, no board fallback:
       even a board-legal move is wrong if it is not on the list.
    """
    cand_set = {c.lower() for c in candidates}
    tags = _MOVE_TAG_RE.findall(text)
    if tags:
        inner = tags[-1].strip()
        candidate = inner.split()[0] if inner else ""
        cleaned = candidate.rstrip(".,;:!").lower()
        try:
            move = chess.Move.from_uci(cleaned)
        except ValueError:
            return ParsedMove(move=None, raw=candidate, well_formed=False,
                              legal=False, format_ok=True)
        on_list = cleaned in cand_set
        return ParsedMove(move=move if on_list else None, raw=candidate,
                          well_formed=True, legal=on_list, format_ok=True)

    hits = _UCI_RE.findall(text)
    if hits:
        cleaned = hits[-1].lower()
        try:
            move = chess.Move.from_uci(cleaned)
        except ValueError:  # UCI-shaped but degenerate, e.g. "e7e7"
            return ParsedMove(move=None, raw=cleaned, well_formed=False,
                              legal=False, format_ok=False)
        on_list = cleaned in cand_set
        return ParsedMove(move=move if on_list else None, raw=cleaned,
                          well_formed=True, legal=on_list, format_ok=False)
    return ParsedMove(move=None, raw=text.strip()[:16], well_formed=False,
                      legal=False, format_ok=False)


def parse_move(text: str, board: chess.Board, cot: bool = False) -> ParsedMove:
    """Dispatch to the terse or CoT parser -- the single seam callers use so the
    output format lives in one place. (Native thinking has its own dedicated
    entry point, :func:`parse_native_move`, because its completion shape differs.)"""
    return parse_cot_move(text, board) if cot else parse_model_move(text, board)


def ascii_board(board: chess.Board) -> str:
    """A human-friendly board diagram for the play CLI and debugging."""
    return str(board)


if __name__ == "__main__":
    # A tiny self-check you can run with `python -m chess_trainer.chess_core`.
    b = chess.Board()
    print(render_prompt(b))
    print("---")
    # Simulate a couple of model outputs and see how parsing handles them.
    for sample in ["e2e4", " g1f3\n", "Nf3", "e2e5", "banana", ""]:
        pm = parse_model_move(sample, b)
        print(f"{sample!r:12} -> well_formed={pm.well_formed} legal={pm.legal} move={pm.move}")
