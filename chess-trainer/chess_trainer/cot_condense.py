"""
cot_condense.py -- condense rich frontier CoT traces to their causal core
==========================================================================

Task #227 lever: both frontier-distilled mixes (loose cp<=40 and strict
cp<=15) failed the mix gate on CoT move strength, and the recorded verdict
is that the verbose trace STYLE itself taxes move strength -- the model
spends its token budget narrating board features instead of committing to
the move. The one untested variable is trace LENGTH/FORMAT: keep the same
accepted (already Stockfish-gated) moves and labels, but shrink each trace
to the 1-2 sentences that actually justify the chosen move.

This module is a pure, cheap, local heuristic -- no LLM pass, no Stockfish:

* Split the reasoning span into sentences (move notation like ``9...Rg8``
  or ``8.Qxf7+`` never contains whitespace after the dots, so splitting on
  ``[.!?]`` followed by whitespace is safe).
* Prefer the sentence(s) that mention the chosen move (SAN core, with
  check/mate/annotation glyphs stripped) or that carry an explicit
  recommendation ("should play", "I commit", ...).
* Drop pure scene-setting ("There are no immediate checks ...") and pure
  contrast sentences ("By contrast, ... is inferior") unless nothing else
  mentions the move.
* Cap the result at two sentences.

The output is re-rendered with :func:`chess_core.render_cot_completion`,
so the training target keeps the exact canonical shape (single reasoning
block + one ``<move>uci</move>`` tag).
"""

from __future__ import annotations

import re

import chess

from chess_trainer import chess_core
from chess_trainer import cot_frontier_pipeline

# Sentence boundary: terminal punctuation followed by whitespace. Move
# notation ("9...Rg8", "8.Qxf7+") has no whitespace after its dots.
# NOTE: '?' is deliberately NOT a boundary -- in these traces it is almost
# always a move annotation ("4...e5? is inferior"), and splitting there
# leaves dangling fragments.
_SPLIT_RE = re.compile(r"(?<=[.!])\s+")

# Sentences that only set the scene (the templates' "quiet position" prose).
_SCENE_RE = re.compile(
    r"^(there (are|is) no\b|the position is (quiet|relatively quiet|calm)\b)",
    re.IGNORECASE,
)

# Sentences that argue about the *alternatives*, not the chosen move.
_CONTRAST_RE = re.compile(
    r"^(by contrast\b|in contrast\b|the alternative\b|alternatives?\b|"
    r"for example\b|instead\b|whereas\b|other (moves|tries)\b|"
    r"a king move\b|meanwhile\b|conversely\b)",
    re.IGNORECASE,
)

# Contrast/alternative CONTENT (used to reject follow-up sentences that argue
# about a different move even when they don't start with a contrast marker).
_CONTRAST_CONTENT_RE = re.compile(
    r"\b(inferior|instead|fails? to|misses|less (effective|active|urgent)|"
    r"is worse|merely|whereas|by contrast|would (only|merely)|achiev\w+ much less)\b"
    r"|\?[!\s]|\?$",
    re.IGNORECASE,
)

# Explicit recommendation markers (used when the SAN itself is absent).
_RECOMMEND_RE = re.compile(
    r"\b(should (play|exploit|take|capture|save)|i commit|the strongest|"
    r"the best (move|try)|is the (best|strongest)|wins?\b|is mate\b)",
    re.IGNORECASE,
)


def _sentences(reasoning: str) -> list[str]:
    text = " ".join(reasoning.split())
    return [s.strip() for s in _SPLIT_RE.split(text) if s.strip()]


def _san_core(board: chess.Board, move: chess.Move) -> str:
    """SAN with annotation glyphs stripped: 'Qxf7+' -> 'Qxf7', 'O-O!' -> 'O-O'."""
    san = board.san(move)
    return san.rstrip("+#!?")


def _mentions_move(sentence: str, san_core: str, uci: str) -> bool:
    if san_core and san_core in sentence:
        return True
    if uci and uci in sentence:
        return True
    # Castling prose ("castles", "O-O") -- SAN already covers O-O.
    return False


def condense_reasoning(reasoning: str, board: chess.Board, move: chess.Move) -> str:
    """Return the 1-2 sentence causal core of ``reasoning`` for ``move``.

    Never returns an empty string: falls back to the first non-scene
    sentence, then the first sentence outright.
    """
    sents = _sentences(reasoning)
    if not sents:
        return reasoning.strip()
    san = _san_core(board, move)
    uci = move.uci()

    # 1) The anchor: first sentence that names the chosen move and is not a
    #    contrast sentence; failing that, first recommendation sentence;
    #    failing that, first non-scene non-contrast sentence; else sents[0].
    anchor = None
    for i, s in enumerate(sents):
        if _mentions_move(s, san, uci) and not _CONTRAST_RE.match(s):
            anchor = i
            break
    if anchor is None:
        for i, s in enumerate(sents):
            if _RECOMMEND_RE.search(s) and not _CONTRAST_RE.match(s):
                anchor = i
                break
    if anchor is None:
        for i, s in enumerate(sents):
            if not _SCENE_RE.match(s) and not _CONTRAST_RE.match(s):
                anchor = i
                break
    if anchor is None:
        anchor = 0

    picked = [sents[anchor]]
    # 2) One follow-up sentence, only if it elaborates the chosen move (not a
    #    contrast/scene sentence) and the total stays short.
    if anchor + 1 < len(sents):
        nxt = sents[anchor + 1]
        if (
            not _CONTRAST_RE.match(nxt)
            and not _SCENE_RE.match(nxt)
            and not _CONTRAST_CONTENT_RE.search(nxt)
            and len(picked[0]) + len(nxt) <= 320
        ):
            picked.append(nxt)
    return " ".join(picked)


def condense_row(row: dict) -> dict:
    """Condense one frontier-slice row (in the standard CoT row schema:
    prompt/completion/best_move/fen/ply). The move and prompt are untouched;
    only the completion's reasoning span is condensed and re-rendered."""
    board = chess.Board(row["fen"])
    move = chess.Move.from_uci(row["best_move"])
    reasoning = cot_frontier_pipeline.extract_reasoning(row["completion"])
    condensed = condense_reasoning(reasoning, board, move)
    out = dict(row)
    out["completion"] = chess_core.render_cot_completion(condensed, move)
    return out
