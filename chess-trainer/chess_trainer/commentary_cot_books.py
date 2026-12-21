"""
commentary_cot_books -- commentary CoT rows from public-domain chess books
==========================================================================

Task #369. The live-Lichess crawl (v3-v5) is showing rising overlap; the next
free pool of master-level prose tied to specific moves is public-domain
annotated chess books. Project Gutenberg hosts several classics with a real
text layer (no OCR needed); all predate 1930, so they are unambiguously US
public domain (and their authors died 70+ years ago).

The hard part is notation: these books use ENGLISH DESCRIPTIVE notation in
several house styles::

    1. P-K4        P-K4          (Ed. Lasker, "Chess Strategy")
    1 R - R 7, K - Kt 1;         (Capablanca, "Chess Fundamentals", inline)
    1. Q. Kt. to Q's 2d.         (Staunton, "The Blue Book of Chess")
    P to KKt3                    (Bird, prose style)

This module:

* normalises all of those to a compact descriptive token (``QKt-Q2``),
* converts descriptive tokens to concrete moves by constraint-matching against
  ``board.legal_moves`` (files are named from White's side, ranks are counted
  from the *mover's* side; captures name the victim, not the square),
* replays games with a strict state machine (move numbers must match the
  board's fullmove counter; any mismatch/ambiguity aborts the game at that
  point -- precision over recall),
* attaches the prose between accepted moves to the previous move, exactly like
  a PGN comment,
* then runs the EXACT existing gates imported from
  ``commentary_cot_pipeline`` -- comment-quality filter, Stockfish
  ``cp_loss <= COMMENTARY_MAX_CP_LOSS`` at ``COMMENTARY_DEPTH``, FEN dedup
  within the harvest AND against the registered base slice. Old-master moves
  that fail the cp gate simply drop out; no gate loosening.

Output: ``commentary_cot_cp{MAX_CP}_v{V}`` = every row of the registered
``v{V-1}`` slice + the book survivors (default V=6 on base v5), pushed to the
dataset registry (Object Storage + git-tracked datasets.json pointer) with
per-book yield stats, plus a quality report at
``artifacts/COMMENTARY_BOOKS_REPORT.md`` comparing survivors against
study-derived rows.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_cot_books

Env (all defaulted): COMMENTARY_MAX_CP_LOSS / COMMENTARY_DEPTH /
COMMENTARY_PROCS / COMMENTARY_SEED (shared with the base pipeline), plus
  COMMENTARY_BOOKS_V   6   build v{V} additively on the registered v{V-1}
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import random
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

import chess

from chess_trainer import chess_core
from chess_trainer import commentary_cot_pipeline as base
from chess_trainer import dataset_registry
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
BOOK_DIR = f"{ART}/pd_books"
STATS_PATH = f"{BOOK_DIR}/book_stats.json"
REPORT_PATH = f"{ART}/COMMENTARY_BOOKS_REPORT.md"

VER = int(os.environ.get("COMMENTARY_BOOKS_V", "8"))
CANDIDATES_PATH = f"{ART}/commentary_cot_candidates_books.jsonl"
GRADED_LOG = f"{ART}/commentary_cot_graded_books.jsonl"
GRADED_LOG_NAME = "commentary_cot_graded_books.jsonl"
GRADED_PUSH_EVERY = int(os.environ.get("COMMENTARY_GRADED_PUSH_EVERY", "2000"))

MAX_CP = base.MAX_CP
BASE_KEY = f"commentary_cot_cp{MAX_CP}_v{VER - 1}"
BASE_PATH = f"{ART}/commentary_cot_slice_v{VER - 1}.jsonl"
OUT_PATH = f"{ART}/commentary_cot_slice_v{VER}.jsonl"
OUT_KEY = f"commentary_cot_cp{MAX_CP}_v{VER}"

# ---------------------------------------------------------------------------
# Source inventory. All Project Gutenberg plain-text ebooks. Licensing basis:
# every title below was published in the United States (or simultaneously)
# before 1930, so its US copyright has expired (public domain); Project
# Gutenberg additionally verified copyright clearance before posting. Authors
# all died before 1956, so these are PD in life+70 jurisdictions too.
# ---------------------------------------------------------------------------
BOOKS = [
    {
        "id": "pg5614", "gutenberg": 5614,
        "title": "Chess Strategy", "author": "Edward Lasker",
        "year": 1915, "died": 1981,  # US pre-1930 publication governs
        "license": "PG #5614; pub. 1915 (<1930) => US public domain",
        "note": "column game scores + rich interleaved commentary",
    },
    {
        "id": "pg33870", "gutenberg": 33870,
        "title": "Chess Fundamentals", "author": "J. R. Capablanca",
        "year": 1921, "died": 1942,
        "license": "PG #33870; pub. 1921 (<1930) => US public domain",
        "note": "inline scores in prose + illustrative games",
    },
    {
        "id": "pg4913", "gutenberg": 4913,
        "title": "Chess and Checkers: The Way to Mastership",
        "author": "Edward Lasker", "year": 1918, "died": 1981,
        "license": "PG #4913; pub. 1918 (<1930) => US public domain",
        "note": "instructional games with notes",
    },
    {
        "id": "pg16377", "gutenberg": 16377,
        "title": "The Blue Book of Chess", "author": "Howard Staunton",
        "year": 1870, "died": 1874,
        "license": "PG #16377; pub. 1870 (<1930) => US public domain",
        "note": "'Q. Kt. to Q's 2d.' style, one move per line",
    },
    {
        "id": "pg34180", "gutenberg": 34180,
        "title": "The Exploits and Triumphs, in Europe, of Paul Morphy",
        "author": "F. M. Edge", "year": 1859, "died": 1882,
        "license": "PG #34180; pub. 1859 (<1930) => US public domain",
        "note": "biography; few full scores",
    },
    {
        "id": "pg4902", "gutenberg": 4902,
        "title": "Chess History and Reminiscences", "author": "H. E. Bird",
        "year": 1893, "died": 1908,
        "license": "PG #4902; pub. 1893 (<1930) => US public domain",
        "note": "'P to KKt3' prose style; sparse scores",
    },
    {
        "id": "pg55278", "gutenberg": 55278,
        "title": "Chess Generalship, Vol. I", "author": "Franklin K. Young",
        "year": 1910, "died": 1931,
        "license": "PG #55278; pub. 1910 (<1930) => US public domain",
        "note": "mostly theory prose; low expected yield",
    },
    # ---- Internet Archive scans with existing OCR text layers (djvu.txt).
    # No fresh OCR performed; light cleanup only (dash/'sq' normalisation).
    {
        "id": "ia_stpb1909", "ia": "internationalche00lask",
        "title": "The International Chess Congress, St. Petersburg, 1909",
        "author": "Emanuel Lasker", "year": 1910, "died": 1941,
        "license": "IA internationalche00lask; pub. 1910 (<1930) => US public domain",
        "note": "tournament book, Lasker's own annotations; OCR text layer",
    },
    {
        "id": "ia_mysystem", "ia": "mysystemchesstre0000aron",
        "title": "My System: A Chess Treatise", "author": "Aron Nimzowitsch",
        "year": 1929, "died": 1935,
        "license": "IA mysystemchesstre0000aron; English ed. pub. 1929/1930 "
                   "=> US public domain as of Jan 1, 2026 (95-year term)",
        "note": "annotated games section; OCR text layer",
    },
    {
        "id": "ia_commonsense", "ia": "commonsenseinche00laskrich",
        "title": "Common Sense in Chess", "author": "Emanuel Lasker",
        "year": 1896, "died": 1941,
        "license": "IA commonsenseinche00laskrich; pub. 1896 (<1930) => US public domain",
        "note": "lecture games; OCR text layer, sparse scores",
    },
    # ---- Task #370: Internet Archive scans whose djvu.txt linearises the
    # two-column layout wrongly (cells interleaved row-by-row). The djvu.xml
    # word coordinates are intact, so we REFLOW columns ourselves
    # ("reflow": True) instead of fresh OCR: per page, rows that respect the
    # centre gutter are emitted left-column-first. No new OCR performed.
    {
        "id": "ia_alekhine1927", "column_score": True,
        "ia": "mybestgamesofche0000alex_k0i2",
        "title": "My Best Games of Chess 1908-1923", "author": "A. Alekhine",
        "year": 1927, "died": 1946,
        "license": "IA mybestgamesofche0000alex_k0i2 (unaltered reprint of the"
                   " 1927 English ed., pub. <1930) => US public domain",
        "note": "dense own annotations; this scan's text layer is clean "
                "single-column (the _f6z2 1927 scan's layer is OCR-mangled)",
    },
    {
        "id": "ia_ny1924", "ia": "bwb_S0-CIH-671", "reflow": True,
        "title": "The Book of the New York International Chess Tournament 1924",
        "author": "A. Alekhine (ed. H. Helms)", "year": 1925, "died": 1946,
        "license": "IA bwb_S0-CIH-671; pub. 1925 (<1930) => US public domain",
        "note": "Alekhine's annotations, lettered footnotes; djvu.xml reflow",
    },
    {
        "id": "ia_stpb1914", "column_score": True, "ia": "grandinternation00unse", "reflow": True,
        "title": "The Grand International Masters' Chess Tournament at "
                 "St. Petersburg, 1914",
        "author": "(tournament book)", "year": 1914, "died": None,
        "license": "IA grandinternation00unse; pub. 1914 (<1930) => US public domain",
        "note": "column scores + lettered footnotes; djvu.xml reflow",
    },
    {
        "id": "ia_hastings1895", "column_score": True, "ia": "cu31924029919820", "reflow": True,
        "title": "The Hastings Chess Tournament 1895",
        "author": "ed. H. F. Cheshire", "year": 1896, "died": 1940,
        "license": "IA cu31924029919820; pub. 1896 (<1930) => US public domain",
        "note": "'P to Q4' style, unnumbered early moves; djvu.xml reflow",
    },
]
# Still skipped after the task #370 OCR-layer evaluation:
# * Tarrasch's tournament books / Dreihundert Schachpartien: GERMAN only --
#   the notation would convert, but German prose cannot pass the English
#   comment-quality gates; translation is out of scope.
# * NY 1889 (booksixthameric00steigoog) and Steinitz "Modern Chess
#   Instructor" (cu31924029919481): word order is scrambled INSIDE note
#   paragraphs (OCR read hanging-indent columns interleaved), so even a
#   coordinate reflow yields word salad -- these need true re-OCR.
# * Loewenthal "Morphy's Games" (bub_gb_yCUCAAAAYAAJ): the text layer holds
#   no game scores at all (moves live in unrecognised table images).
# Alekhine "My Best Games" (1927) IS now unlocked via the
# mybestgamesofche0000alex_f6z2 scan (public text layer, no lending wall).

SOURCE_NOTE = ("Public-domain chess books: Project Gutenberg texts + "
               "Internet Archive OCR text layers (descriptive notation)")

# Books carry no NAGs, so the NAG gate has a textual stand-in: drop comments
# that criticise the *played* move (training "reason -> play it" on a move the
# annotator calls a mistake is poison; same rationale as _BAD_NAGS).
# Comments polluted with raw movetext or PGN headers (SAN sections of the
# Blue Book interleave scores and prose on the same lines) are not prose.
_MOVETEXT_RE = re.compile(r'\[\w+ "|(?:\b\d{1,3}\.\s*[KQRBNOa-h].*){2,}')

# Books reference moves in DESCRIPTIVE notation ("Kt x P", "B—K 2",
# "P-Q 4"), which the base pipeline's square/SAN position-reference test
# cannot see. This regex recognises such references so the *intent* of the
# base gate (comment must talk about the position) applies unchanged; the
# length/ASCII/chatter rules stay identical.
_DESC_REF_RE = re.compile(
    r"\b(?:(?:Q|K)?(?:R|Kt|B)|K|Q|P)\s*"
    r"(?:x\s*(?:(?:Q|K)?(?:R|Kt|B)|K|Q|P)\b"
    r"|[-\u2014\u2013]\s*(?:(?:Q|K)?(?:R|Kt|B)|K|Q)?\s*[1-8]\b)"
    r"|\bCastles\b")


def _book_comment_ok(text: str) -> bool:
    """base._comment_ok, extended to count descriptive-notation move
    references as position references (books never use SAN)."""
    # real prose, not an OCR-mangled score fragment ("6 5 Castles Kt to B 1")
    if len(re.findall(r"\b[a-z]{4,}\b", text)) < 5:
        return False
    if base._comment_ok(text):
        return True
    if not (40 <= len(text) <= 600):
        return False
    if sum(1 for c in text if ord(c) > 127) > len(text) * 0.05:
        return False
    if base._CHATTER_RE.search(text):
        return False
    return bool(_DESC_REF_RE.search(text))


_CRITIQUE_RE = re.compile(
    r"\b(fault(y|s)?|mistake|blunder|weak move|bad move|inferior|premature|"
    r"ill-advised|cannot be commended|better (was|would have been)|"
    r"should have (played|considered|moved)|loses (a|the)|throws away|"
    r"error|not to be recommended|unsound)\b", re.I)

# ------------------------- descriptive notation ---------------------------- #
_FILES = {"QR": 0, "QKT": 1, "QB": 2, "Q": 3, "K": 4, "KB": 5, "KKT": 6, "KR": 7}
_AMBIG_FILES = {"R": (0, 7), "KT": (1, 6), "B": (2, 5)}
_PIECE = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK,
          "B": chess.BISHOP, "KT": chess.KNIGHT, "N": chess.KNIGHT,
          "P": chess.PAWN}

_RANK_WORDS = [
    (re.compile(r"sq(?:uare)?\b", re.I), "1"),
    (re.compile(r"\b(\d)\s*(?:st|nd|rd|th|d)\b", re.I), r"\1"),
]


# OCR homoglyphs: Cyrillic lookalikes appear throughout the 1920s scans
# ("1. РК 4", "(а)"), and long-dash runs like "Kt-—KB3" survive the layer.
_HOMOGLYPHS = str.maketrans("АВЕКМНОРСТХаеорсх", "ABEKMHOPCTXaeopcx")


def normalize_line(line: str) -> str:
    """Normalise one raw book line into compact descriptive tokens."""
    s = line.translate(_HOMOGLYPHS)
    s = s.replace("\u2014", "-").replace("\u2013", "-").replace("\u2019", "'")
    s = re.sub(r"[-\u2014\u2013]{2,}", "-", s)
    # OCR digit confusions in move numbers: "ll.P-Q Kt 3" -> "11.", "I2." -> "12."
    s = re.sub(r"(?<![A-Za-z0-9])[lI]{1,2}(?=\s*[.,]?\s*(?:[KQRBNP]|Kt|O-O|0-0|Castles)\b)",
               lambda m: m.group(0).replace("l", "1").replace("I", "1"), s)
    # O<->Q confusion in file designators: "P-OR3" -> "P-QR3"
    s = re.sub(r"(?<=[-xX])O(?=(?:R|B|Kt|KT|N)\s*[1-8])", "Q", s)
    # OCR text-layer quirks (Internet Archive djvu.txt): zero-castling,
    # O<->Q confusion in destinations, dashes glued after tokens.
    s = re.sub(r"\b0\s*-\s*0\s*-\s*0\b", " O-O-O ", s)
    s = re.sub(r"\b0\s*-\s*0\b", " O-O ", s)
    s = re.sub(r"(?<=[-xX])\s*O(?=[1-8]\b)", "Q", s)
    s = re.sub(r"(?<=[0-9O)])-(?=\s|$)", " ", s)
    # long-word styles: "Pawn to K. Kt's 5th", "K. to his R's sq.",
    # "Queen takes Rook (check)"
    s = re.sub(r"\bpawns?\b", "P", s, flags=re.I)
    s = re.sub(r"\bknights?\b", "Kt", s, flags=re.I)
    s = re.sub(r"\bbishops?\b", "B", s, flags=re.I)
    s = re.sub(r"\brooks?\b", "R", s, flags=re.I)
    s = re.sub(r"\bqueens?\b", "Q", s, flags=re.I)
    s = re.sub(r"\bkings?\b", "K", s, flags=re.I)
    s = re.sub(r"\b(his|her|their)\b", " ", s, flags=re.I)
    s = re.sub(r"\(\s*(?:dis(?:covering|\.)?\s*)?(?:ch(?:eck)?|checkmate|mate)\.?\s*\)",
               " ch ", s, flags=re.I)
    s = re.sub(r"\bcheck(?:mate)?\b", "ch", s, flags=re.I)
    s = re.sub(r"\btakes\b", " x ", s, flags=re.I)
    s = re.sub(r"\beh\b", "ch", s)  # OCR: "ch." read as "eh."
    # glued 'to' ("PtoQ4", "KttoQB3", "P toKs"): only when a piece letter
    # precedes and a destination letter follows
    s = re.sub(r"\b(P|K|Q|B|R|Kt|KKt|QKt|KB|QB|KR|QR)\s*to(?=[KQRBP])",
               r"\1 - ", s)
    s = re.sub(r"\b((?:Q|K)?\s*(?:R|Kt|B)?\s*P)\.?\s+(?:two|2)\s+squares?\b",
               lambda m: m.group(1).replace(" ", "") + "-DBL", s, flags=re.I)
    s = re.sub(r"\bto\b", " - ", s, flags=re.I)
    s = s.replace("'s", " ").replace("(e.p.)", " ep ")
    s = s.replace(".", " ").replace(",", " , ").replace(";", " ; ")
    for rx, sub in _RANK_WORDS:
        s = rx.sub(sub, s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s*[xX]\s*(?=[KQRBNP(]|Kt|[a-h][1-8])", "x", s)
    # join split token parts: "K-Kt 1" -> "K-Kt1", "Q Kt" -> "QKt", "Kt P" -> "KtP"
    for _ in range(3):
        s = re.sub(r"\b(K|Q)\s+(R|Kt|B|N)\b", r"\1\2", s)
        s = re.sub(r"(R|Kt|B|N|K|Q|P)\s+([1-8])\b", r"\1\2", s)
        s = re.sub(r"\b(K|Q|KR|QR|KKt|QKt|KB|QB|R|Kt|B|N)\s+P\b", r"\1P", s)
    s = re.sub(r"\bCastles?\s*(K\s*R|Q\s*R)?", lambda m: "O-O" if not m.group(1)
               else ("O-O" if m.group(1).replace(" ", "").upper() == "KR" else "O-O-O"), s)
    return s


# one compact descriptive move token (already normalised)
_TOK_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"O-O(?:-O)?"
    r"|(?:(?:Q|K)?(?:R|Kt|B)|K|Q|(?:(?:Q|K)?(?:R|Kt|B)|K|Q)?P)"   # mover
    r"(?:\([A-Za-z0-9]{1,4}\))?"                                  # from-hint
    r"(?:"
    r"-(?:(?-i:[a-h][1-8])|(?:Q|K)?(?:R|Kt|B|Q|K)[1-8]|DBL)"      # to square
    r"|x(?:(?-i:[a-h][1-8])|(?:Q|K)?(?:R|Kt|B)|K|Q|P|Kt)"          # capture
    r"(?:\([A-Za-z0-9]{1,4}\))?"
    r")"
    r"|(?-i:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8]"      # plain SAN
    r"|[a-h][1-8])(?:=[QRBN])?[+#]?"
    r"(?:\(?=?(?:Q|R|Kt|B)\)?)?"                                  # promotion
    r")"
    r"(?:\s*(?:ch|dbl\s*ch|dis\s*ch|mate|ep))*"
    r"(?![A-Za-z0-9-])",
    re.I,
)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9-])(\d{1,3})(?![0-9])")
_RESULT_RE = re.compile(
    r"\b(resigns?|drawn|draw agreed|abandoned|and wins|and mate|white wins"
    r"|black wins|stalemate)\b", re.I)


def _square_options(desig: str, white_to_move: bool) -> list[int]:
    """Descriptive square like 'QB3'/'B3'/'K4' -> candidate square indices."""
    if re.fullmatch(r"[a-h][1-8]", desig):  # lowercase = absolute algebraic
        return [chess.parse_square(desig)]
    m = re.match(r"^((?:Q|K)?(?:R|KT|B)|Q|K)([1-8])$", desig.upper())
    if not m:
        return []
    fdes, rank = m.group(1), int(m.group(2))
    r = rank - 1 if white_to_move else 8 - rank
    if fdes in _FILES:
        return [chess.square(_FILES[fdes], r)]
    if fdes in _AMBIG_FILES:
        return [chess.square(f, r) for f in _AMBIG_FILES[fdes]]
    return []


def _mover_options(desig: str) -> tuple[int, set[int] | None, str | None]:
    """'QKt' -> (KNIGHT, {b-file... any}, 'Q'); 'KBP' -> (PAWN, {f}, None)."""
    d = desig.upper().replace("N", "KT") if desig.upper() != "N" else "KT"
    d = desig.upper()
    if d == "N":
        d = "KT"
    side = None
    if d.endswith("P") and d != "P":
        fdes = d[:-1]
        if fdes in _FILES:
            return chess.PAWN, {_FILES[fdes]}, None
        if fdes in _AMBIG_FILES:
            return chess.PAWN, set(_AMBIG_FILES[fdes]), None
        return chess.PAWN, None, None
    if d == "P":
        return chess.PAWN, None, None
    if len(d) > 1 and d[0] in "KQ" and d[1:] in ("R", "KT", "B"):
        side = d[0]
        d = d[1:]
    return _PIECE[d], None, side


def descriptive_to_move(board: chess.Board, token: str) -> chess.Move | None:
    """Convert one normalised descriptive token to a legal move (or None)."""
    t = token.strip()
    suffix = ""
    m = re.search(r"((?:\s*(?:ch|dbl\s*ch|dis\s*ch|mate|ep))+)$", t, re.I)
    if m:
        suffix = m.group(1).lower()
        t = t[: m.start()].strip()
    if re.fullmatch(r"O-O(-O)?", t, re.I):
        want_kingside = t.upper() == "O-O"
        for mv in board.legal_moves:
            if board.is_castling(mv):
                if board.is_kingside_castling(mv) == want_kingside:
                    return mv
        return None

    m = re.match(
        r"^((?:Q|K)?(?:R|Kt|B)|K|Q|(?:(?:Q|K)?(?:R|Kt|B)|K|Q)?P)"
        r"(?:\(([A-Za-z0-9]{1,4})\))?"
        r"(?:-((?-i:[a-h][1-8])|(?:Q|K)?(?:R|Kt|B|Q|K)[1-8]|DBL)"
        r"|x((?-i:[a-h][1-8])|(?:Q|K)?(?:R|Kt|B)|K|Q|P|Kt)(?:\(([A-Za-z0-9]{1,4})\))?)"
        r"(?:\(?=?(Q|R|Kt|B)\)?)?$", t, re.I)
    if not m:
        # plain-SAN fallback (some ASCII editions transcribe games in SAN)
        try:
            return board.parse_san(t.rstrip("+#"))
        except (ValueError, chess.IllegalMoveError, chess.AmbiguousMoveError):
            return None
    mover_d, from_hint, dest_d, victim_d, victim_sq_d, promo_d = m.groups()
    try:
        mover_type, mover_files, mover_side = _mover_options(mover_d)
    except KeyError:
        return None
    wtm = board.turn == chess.WHITE

    double_push = bool(dest_d) and dest_d.upper() == "DBL"
    if double_push:
        dest_d = None
    dest_opts = _square_options(dest_d, wtm) if dest_d else None
    if dest_d and not dest_opts:
        return None
    victim_type = None
    victim_files: set[int] | None = None
    victim_side = None
    capture_dest: int | None = None
    if victim_d and re.fullmatch(r"[a-h][1-8]", victim_d):
        capture_dest = chess.parse_square(victim_d)  # 'Pxd5' style
        victim_d = None
    if victim_d:
        try:
            victim_type, victim_files, victim_side = _mover_options(victim_d)
        except KeyError:
            return None
    victim_sq_opts = (_square_options(victim_sq_d, wtm) if victim_sq_d else None)
    promo = _PIECE[promo_d.upper()] if promo_d else None

    cands = []
    for mv in board.legal_moves:
        pc = board.piece_at(mv.from_square)
        if pc.piece_type != mover_type:
            continue
        if mover_files is not None and chess.square_file(mv.from_square) not in mover_files:
            continue
        if from_hint:
            fh = from_hint.upper()
            if fh.isdigit():
                r = int(fh) - 1 if wtm else 8 - int(fh)
                if chess.square_rank(mv.from_square) != r:
                    continue
            else:
                opts = _square_options(fh, wtm)
                if opts:
                    if mv.from_square not in opts:
                        continue
                else:  # file-only hint like (QB)
                    fdes = fh
                    files = ({_FILES[fdes]} if fdes in _FILES
                             else set(_AMBIG_FILES.get(fdes, ())))
                    if files and chess.square_file(mv.from_square) not in files:
                        continue
        if double_push:
            if (pc.piece_type != chess.PAWN or board.is_capture(mv)
                    or abs(chess.square_rank(mv.to_square)
                           - chess.square_rank(mv.from_square)) != 2):
                continue
        if dest_opts is not None:
            if mv.to_square not in dest_opts:
                continue
            if board.is_capture(mv):
                continue  # '-' means a quiet move; captures are written with x
        if capture_dest is not None:
            if not board.is_capture(mv) or mv.to_square != capture_dest:
                continue
        if victim_type is not None:
            if not board.is_capture(mv):
                continue
            if board.is_en_passant(mv):
                vic = chess.PAWN
                vic_sq = mv.to_square
            else:
                vic = board.piece_at(mv.to_square).piece_type
                vic_sq = mv.to_square
            if vic != victim_type:
                continue
            if victim_sq_opts and vic_sq not in victim_sq_opts:
                continue
            if victim_files is not None and chess.square_file(vic_sq) not in victim_files:
                continue
        if promo is not None and mv.promotion != promo:
            continue
        if promo is None and mv.promotion not in (None, chess.QUEEN):
            continue  # unmarked promotions default to queening
        cands.append(mv)

    if len(cands) > 1 and mover_side:
        keep = [mv for mv in cands
                if (chess.square_file(mv.from_square) <= 3) == (mover_side == "Q")]
        if keep:
            cands = keep
    if len(cands) > 1 and victim_side:
        keep = [mv for mv in cands
                if (chess.square_file(mv.to_square) <= 3) == (victim_side == "Q")]
        if keep:
            cands = keep
    if len(cands) > 1:
        wants_check = ("ch" in suffix) or ("mate" in suffix)
        keep = [mv for mv in cands if board.gives_check(mv) == wants_check]
        if len(keep) == 1:
            cands = keep
    if len(cands) == 1:
        return cands[0]
    return None


# ------------------------------ book replay -------------------------------- #
MIN_GAME_PLIES = 8  # shorter "games" are usually diagram snippets


def _is_score_line(norm: str) -> bool:
    """A line that is mostly move tokens/numbers (a game-score line)."""
    stripped = _TOK_RE.sub(" ", norm)
    stripped = re.sub(r"[\d.,;:()!?\s]|WHITE|BLACK|White|Black|-", "", stripped)
    residue = len(stripped)
    return residue <= max(4, int(len(norm) * 0.2))


class _Replay:
    """Strict state machine: replay one game, attach prose to the last move."""

    def __init__(self, book_id: str):
        self.book = book_id
        self.board = chess.Board()
        self.records: list[dict] = []
        self.plies = 0
        self.dead = False  # stop accepting moves after first failure
        self.ended = False  # game over (result seen); only footnotes may attach
        self.marks: dict[str, int] = {}  # footnote letter -> record index
        self.attach_idx: int | None = None  # active footnote target

    def try_move(self, num: int | None, token: str) -> bool:
        if self.dead or self.ended:
            return False
        fullmove = self.board.fullmove_number
        if num is not None and num != fullmove:
            self.dead = True
            return False
        mv = descriptive_to_move(self.board, token)
        if mv is None:
            self.dead = True
            return False
        self.records.append({
            "fen": self.board.fen(),
            "moves": [m.uci() for m in self.board.move_stack],
            "move": mv.uci(),
            "ply": self.plies,
            "comment": "",
            "src": self.book,
        })
        self.board.push(mv)
        self.plies += 1
        return True

    def mark(self, letter: str) -> None:
        """The last accepted move carried a footnote marker like ``(a)``."""
        if self.records and not self.dead:
            self.marks[letter] = len(self.records) - 1

    def add_prose(self, text: str) -> None:
        """Attach prose: to the active footnote's move if one is open,
        otherwise to the last accepted move (unless the game has ended)."""
        if self.dead or not self.records:
            return
        if self.attach_idx is not None:
            rec = self.records[self.attach_idx]
        elif not self.ended:
            rec = self.records[-1]
        else:
            return
        rec["comment"] = (rec["comment"] + " " + text).strip()

    def finish(self):
        if self.plies >= MIN_GAME_PLIES:
            return self.records
        return []


def _iter_book_candidates(book: dict, text: str):
    """Yield candidate dicts from one book's plain text."""
    # strip the Gutenberg boilerplate
    mstart = re.search(r"\*\*\* ?START OF.*?\*\*\*", text)
    mend = re.search(r"\*\*\* ?END OF.*?\*\*\*", text)
    if mstart:
        text = text[mstart.end():]
    if mend:
        text = text[: mend.start()]

    stats = {"games_started": 0, "games_kept": 0, "plies": 0, "candidates": 0}
    game: _Replay | None = None
    header_start = False  # a "WHITE  BLACK" header allows an unnumbered start

    def flush_game():
        nonlocal game
        if game is not None:
            for rec in game.finish():
                yield rec
        game = None

    def close_game():
        nonlocal game
        if game is None:
            return []
        recs = game.finish()
        if recs:
            stats["games_kept"] += 1
            stats["plies"] += game.plies
        game = None
        return recs

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        norm = normalize_line(line)
        toks = list(_TOK_RE.finditer(norm))
        score_line = bool(toks) and _is_score_line(norm)
        # In column-score books the printed score never separates moves with
        # ','/';' -- those belong to analysis variations quoted in the notes.
        # Without this, a note line like "9. PxP, KtxP; 10. Q-K2" parses as
        # the game score and aborts the replay at the number mismatch.
        if (score_line and book.get("column_score")
                and re.search(r"[,;]", norm.strip().rstrip(";,"))):
            score_line = False

        if not score_line:
            if re.search(r"\bWHITE\b[.,\s]*\bBLACK\b", norm, re.I):
                header_start = True
                continue
            # prose: may still END a game ("Resigns.") and always feeds comments
            if game is not None and not game.dead:
                # footnote paragraph? "(a) ..." attaches to the marked move
                fm = re.match(r"^\(\s*([a-z]{1,2})\s*\)\s*", norm)
                if fm and fm.group(1) in game.marks:
                    game.attach_idx = game.marks[fm.group(1)]
                    body = re.sub(r"^\(\s*\S{1,2}\s*\)\s*", "",
                                  line.strip().translate(_HOMOGLYPHS))
                    game.add_prose(base.clean_comment(body or line.strip()))
                else:
                    if fm:  # unknown marker: don't glue it to the wrong move
                        game.attach_idx = None
                        if game.ended:
                            continue
                    game.add_prose(base.clean_comment(line.strip()))
            if _RESULT_RE.search(norm) and game is not None and not game.ended:
                game.ended = True
                game.attach_idx = None
            continue

        # score line: walk tokens with their preceding move numbers
        if game is not None:
            game.attach_idx = None  # a score line closes any open footnote
        pos = 0
        for tk in toks:
            pre = norm[pos:tk.start()]
            pos = tk.end()
            nums = _NUM_RE.findall(pre)
            num = int(nums[-1]) if nums else None
            token = tk.group(0)

            def _note_mark():
                fm = re.match(r"\s*\(\s*([a-z]{1,2})\s*\)", norm[tk.end():])
                if fm and game is not None:
                    game.mark(fm.group(1))

            # Try to CONTINUE the live game first (books like the Blue Book
            # number Black's reply "1." too -- that is a continuation, not a
            # new game). Only a failed continuation may start a new game.
            if (game is not None and not game.dead
                    and num in (None, game.board.fullmove_number)
                    and game.try_move(num, token)):
                _note_mark()
                continue
            if num == 1 or (num is None and header_start
                            and (game is None or game.dead or game.ended)):
                # candidate new-game start: must parse from the initial board
                probe = _Replay(book["id"])
                if probe.try_move(num or 1, token):
                    for rec in close_game():
                        yield rec
                    game = probe
                    header_start = False
                    stats["games_started"] += 1
                    _note_mark()
                    continue
            if game is not None and game.try_move(num, token):
                _note_mark()
        if game is not None and _RESULT_RE.search(norm) and not game.ended:
            game.ended = True
            game.attach_idx = None

    for rec in close_game():
        yield rec
    # stash per-book parse stats on the function for the caller
    _iter_book_candidates.last_stats = stats  # type: ignore[attr-defined]


# ------------------------ djvu.xml column reflow --------------------------- #
def _rows_from_words(words: list[tuple], tol: float) -> list[list]:
    rows: list[list] = []  # [y_mid, [(x0, x1, text), ...]]
    for x0, y0, x1, y1, txt in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        ymid = (y0 + y1) / 2
        if rows and abs(ymid - rows[-1][0]) <= tol:
            rows[-1][1].append((x0, x1, txt))
            rows[-1][0] = (rows[-1][0] + ymid) / 2
        else:
            rows.append([ymid, [(x0, x1, txt)]])
    return rows


def _reflow_page(words: list[tuple], width: int) -> list[str]:
    """Emit page text lines with two-column bands in reading order.

    Rows whose words all stay on one side of the centre gutter are buffered
    into a band; when a full-width row (or page end) flushes the band, the
    left column's rows are emitted before the right column's. Full-width rows
    pass through in place.
    """
    if not words:
        return []
    heights = sorted(y1 - y0 for _, y0, _, y1, _ in words)
    tol = max(10.0, heights[len(heights) // 2] * 0.7)
    rows = _rows_from_words(words, tol)
    mid = width / 2
    out: list[str] = []
    band: list[list] = []

    def flush_band():
        for side in (0, 1):
            for _, cells in band:
                keep = [c for c in cells if (((c[0] + c[1]) / 2) >= mid) == side]
                if keep:
                    out.append(" ".join(t for _, _, t in sorted(keep)))
        band.clear()

    for row in rows:
        cells = row[1]
        if any(x0 < mid - 40 and x1 > mid + 40 for x0, x1, _ in cells):
            flush_band()
            out.append(" ".join(t for _, _, t in sorted(cells)))
        else:
            band.append(row)
    flush_band()
    return out


def reflow_djvu_xml(xml_path: str) -> str:
    """Convert an Internet Archive djvu.xml layer to column-ordered text."""
    lines: list[str] = []
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag != "OBJECT":
            continue
        width = int(el.get("width", "0") or 0)
        words = []
        for w in el.iter("WORD"):
            c = (w.get("coords") or "").split(",")
            if len(c) < 4 or not w.text or not w.text.strip():
                continue
            x0, ya, x1, yb = (int(float(v)) for v in c[:4])
            words.append((min(x0, x1), min(ya, yb), max(x0, x1), max(ya, yb),
                          w.text.strip()))
        if not width and words:
            width = max(w[2] for w in words)
        lines.extend(_reflow_page(words, width or 1))
        lines.append("")
        el.clear()
    return "\n".join(lines)


def _download_books() -> dict[str, str]:
    os.makedirs(BOOK_DIR, exist_ok=True)
    texts = {}
    for book in BOOKS:
        path = os.path.join(BOOK_DIR, f"{book['id']}.txt")
        if not os.path.exists(path) or os.path.getsize(path) < 10_000:
            if book.get("reflow"):
                url = (f"https://archive.org/download/{book['ia']}/"
                       f"{book['ia']}_djvu.xml")
            elif "ia" in book:
                url = (f"https://archive.org/download/{book['ia']}/"
                       f"{book['ia']}_djvu.txt")
            else:
                url = (f"https://www.gutenberg.org/cache/epub/{book['gutenberg']}/"
                       f"pg{book['gutenberg']}.txt")
            print(f"downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "chess-trainer research"})
            tmp = path + ".tmp"
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if book.get("reflow"):
                text = reflow_djvu_xml(tmp)
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(text)
            os.replace(tmp, path)
            time.sleep(1.0)
        texts[book["id"]] = open(path, encoding="utf-8", errors="replace").read()
        print(f"  book ready: {book['title']} ({os.path.getsize(path)/1e3:.0f} kB)")
    return texts


def build_candidates(base_fens: set[str]) -> int:
    """Phase 1: parse books + comment gates + dedup (in-harvest AND vs base)."""
    if os.path.exists(CANDIDATES_PATH):
        n = sum(1 for line in open(CANDIDATES_PATH) if line.strip())
        print(f"[1/4] candidates already built: {n:,} rows in {CANDIDATES_PATH}")
        return n
    texts = _download_books()
    seen: set[str] = set()
    n = n_dup_base = 0
    per_book: dict[str, dict] = {}
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for book in BOOKS:
            bstats = {"candidates": 0, "commented": 0, "kept_quality": 0,
                      "dup_base": 0, "new": 0}
            for rec in _iter_book_candidates(book, texts[book["id"]]):
                bstats["candidates"] += 1
                comment = base.clean_comment(rec["comment"])
                if not comment:
                    continue
                bstats["commented"] += 1
                if _CRITIQUE_RE.search(comment):
                    continue  # annotator says the played move was bad
                if _MOVETEXT_RE.search(comment):
                    continue  # raw movetext/PGN leaked into the prose
                if _is_score_line(normalize_line(comment)):
                    continue  # a stray score line masquerading as prose
                if not _book_comment_ok(comment):
                    continue
                bstats["kept_quality"] += 1
                if rec["fen"] in seen:
                    continue
                seen.add(rec["fen"])
                if rec["fen"] in base_fens:
                    n_dup_base += 1
                    bstats["dup_base"] += 1
                    continue
                rec["comment"] = comment
                out.write(json.dumps(rec) + "\n")
                n += 1
                bstats["new"] += 1
            parse = getattr(_iter_book_candidates, "last_stats", {})
            per_book[book["id"]] = {**parse, **bstats, "title": book["title"]}
            print(f"  {book['id']} ({book['title'][:40]}): "
                  f"games {parse.get('games_kept', 0)}/{parse.get('games_started', 0)}"
                  f" replayed, {bstats['new']} new candidates")
    os.replace(tmp, CANDIDATES_PATH)
    write_json_atomic(STATS_PATH, per_book)
    print(f"[1/4] candidates: {n:,} new unique-FEN rows -> {CANDIDATES_PATH} "
          f"({n_dup_base:,} dropped as already in {BASE_KEY})")
    return n


# --------------------------- grading (shared) ------------------------------ #
def _load_graded_log() -> dict[str, int | None]:
    done: dict[str, int | None] = {}
    if os.path.exists(GRADED_LOG):
        with open(GRADED_LOG) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["fen"]] = rec.get("cp_loss")
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def grade_candidates() -> list[dict]:
    rows = []
    with open(CANDIDATES_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(base.SEED).shuffle(rows)

    dataset_registry.pull_log(GRADED_LOG_NAME, GRADED_LOG)
    done = _load_graded_log()
    # Union rule (task #503): consult every OTHER lane's graded log too before
    # scheduling anything for Stockfish -- any lane may already have paid to
    # grade a FEN (rejects included), and the gate is frozen, so a prior
    # verdict is this run's verdict.
    from chess_trainer import commentary_cot_merge as merge_mod
    prior = merge_mod.prior_graded(exclude=GRADED_LOG_NAME)
    todo = [r for r in rows
            if r["fen"] not in done and r["fen"] not in prior]
    n_prior_skip = sum(1 for r in rows
                       if r["fen"] not in done and r["fen"] in prior)
    if done:
        print(f"  resume: {len(done):,} already graded this lane")
    if prior:
        print(f"  {n_prior_skip:,} candidates already graded by other lanes' "
              f"logs (skipped)")
    print(f"  {len(todo):,} to grade")

    kept: list[dict] = []
    for r in rows:  # replay survivors already on a log, in shuffle order
        rec = done if r["fen"] in done else (
            prior if r["fen"] in prior else None)
        if rec is not None:
            loss = rec[r["fen"]]
            if loss is not None and loss <= MAX_CP:
                r["cp_loss"] = loss
                kept.append(r)
    graded = len(rows) - len(todo)
    if todo:
        with open(GRADED_LOG, "a") as log, \
                mp.Pool(base.PROCS, initializer=base._worker_init) as pool:
            for row, res in zip(todo, pool.imap(base._grade_one, todo, chunksize=8)):
                graded += 1
                loss = None
                if res is not None:
                    _, loss = res
                    if loss <= MAX_CP:
                        row["cp_loss"] = loss
                        kept.append(row)
                log.write(json.dumps({"fen": row["fen"], "cp_loss": loss}) + "\n")
                if graded % 200 == 0:
                    log.flush()
                if GRADED_PUSH_EVERY > 0 and graded % GRADED_PUSH_EVERY == 0:
                    log.flush()
                    dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
                if graded % 500 == 0:
                    print(f"  ... graded {graded:,}/{len(rows):,}  kept {len(kept):,}"
                          f" ({len(kept)/max(graded,1):.0%})", flush=True)
        dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
    print(f"[2/4] graded {graded:,} candidates; kept {len(kept):,} at cp<={MAX_CP}")
    if not kept:
        raise SystemExit("Books kept 0 rows -- something is wrong.")
    return kept


def format_new_rows(kept: list[dict]) -> list[dict]:
    out = []
    for row in kept:
        board = chess.Board(row["fen"])
        try:
            b2 = chess_core.board_from_uci_moves(row["moves"])
            if b2.fen() == row["fen"]:
                board = b2
        except ValueError:
            pass
        move = chess.Move.from_uci(row["move"])
        out.append({
            "prompt": chess_core.render_prompt(board, cot=True),
            "completion": chess_core.render_cot_completion(row["comment"], move),
            "best_move": row["move"],
            "fen": row["fen"],
            "ply": row["ply"],
        })
    return out


# ----------------------------- quality report ------------------------------ #
def _text_metrics(comments: list[str]) -> dict:
    sq = sum(1 for c in comments if base._SQUARE_RE.search(c)
             or base._SAN_RE.search(c) or _DESC_REF_RE.search(c))
    terms = []
    for c in comments:
        low = c.lower()
        terms.append(sum(1 for t in base._PLAN_TERMS if t in low))
    return {
        "n": len(comments),
        "mean_len": round(sum(map(len, comments)) / max(len(comments), 1), 1),
        "square_or_san_rate": round(sq / max(len(comments), 1), 3),
        "mean_plan_terms": round(sum(terms) / max(len(terms), 1), 2),
    }


def _extract_reason(completion: str) -> str:
    return completion.split("<move>")[0].strip()


def write_report(kept: list[dict], base_rows: list[dict], per_book_kept: dict) -> None:
    book_comments = [r["comment"] for r in kept]
    rng = random.Random(0)
    study_sample = rng.sample(base_rows, min(2000, len(base_rows)))
    study_comments = [_extract_reason(r["completion"]) for r in study_sample]
    bm = _text_metrics(book_comments)
    sm = _text_metrics(study_comments)
    losses = [r["cp_loss"] for r in kept]
    zero = sum(1 for x in losses if x == 0)
    stats = json.load(open(STATS_PATH)) if os.path.exists(STATS_PATH) else {}

    sample = rng.sample(kept, min(10, len(kept)))
    lines = [
        "# Public-domain book commentary slice -- quality report",
        "",
        f"Registered as part of `{OUT_KEY}` (additive on `{BASE_KEY}`).",
        "",
        "## Sources (all Project Gutenberg, published < 1930 => US public domain)",
        "",
        "| Book | Author (year) | License basis | Games replayed | New candidates | Survivors |",
        "|---|---|---|---|---|---|",
    ]
    for b in BOOKS:
        s = stats.get(b["id"], {})
        lines.append(
            f"| {b['title'][:45]} | {b['author']} ({b['year']}) | {b['license']} | "
            f"{s.get('games_kept', 0)}/{s.get('games_started', 0)} | "
            f"{s.get('new', 0)} | {per_book_kept.get(b['id'], 0)} |")
    lines += [
        "",
        "Task #370 unlocked the Internet Archive scans whose djvu.txt scrambled",
        "the column layout by re-flowing columns from the djvu.xml word",
        "coordinates (Alekhine 1927, NY 1924, St. Petersburg 1914, Hastings",
        "1895). Still skipped: Tarrasch (German prose fails the English quality",
        "gates), NY 1889 / Steinitz Modern Chess Instructor (word order",
        "scrambled inside note paragraphs -- needs true re-OCR), Loewenthal",
        "Morphy (no game scores in the text layer).",
        "",
        "## Gate results",
        "",
        f"- Stockfish gate: cp_loss <= {MAX_CP} at depth {base.DEPTH} "
        f"(identical to all prior commentary slices; no loosening)",
        f"- Survivors: {len(kept):,}; cp-loss mean {sum(losses)/max(len(losses),1):.1f}, "
        f"cp=0 share {zero/max(len(losses),1):.0%}",
        "",
        "## Graded-sample comparison vs study-derived rows",
        "",
        "| Metric | Book rows | Study-derived (2k sample of base) |",
        "|---|---|---|",
        f"| mean comment length (chars) | {bm['mean_len']} | {sm['mean_len']} |",
        f"| square/SAN reference rate | {bm['square_or_san_rate']} | {sm['square_or_san_rate']} |",
        f"| mean plan-term count | {bm['mean_plan_terms']} | {sm['mean_plan_terms']} |",
        "",
        "## Sample survivors",
        "",
    ]
    for r in sample:
        lines.append(f"- `{r['src']}` ply {r['ply']} cp {r['cp_loss']} — "
                     f"move `{r['move']}`: {r['comment'][:220]}")
    lines += ["", "## Verdict", ""]
    ok = (len(kept) >= 200 and bm["square_or_san_rate"] >= sm["square_or_san_rate"] * 0.5
          and bm["mean_plan_terms"] >= 1.0)
    if ok:
        lines.append(
            f"**GO** — {len(kept):,} survivors pass the identical gates with "
            "groundedness metrics comparable to study-derived rows; the slice is "
            "blend-eligible (fixed-budget A/B before any production corpus use, "
            "per the standard process).")
    else:
        lines.append(
            f"**NO-GO** — yield ({len(kept):,}) or groundedness below par vs "
            "study-derived rows; keep the slice registered for reference but do "
            "not blend.")
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[report] {'GO' if ok else 'NO-GO'} -> {REPORT_PATH}")


# ---------------------------------- main ----------------------------------- #
def _pull_base() -> list[dict]:
    meta = BASE_PATH.replace(".jsonl", ".meta.json")
    if not os.path.exists(BASE_PATH):
        dataset_registry.pull(BASE_KEY, BASE_PATH, meta)
    if not os.path.exists(BASE_PATH):
        raise SystemExit(
            f"Base slice {BASE_KEY!r} not found locally or in the dataset "
            "registry; refusing to build without the proven base.")
    rows = []
    with open(BASE_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"base slice {BASE_KEY}: {len(rows):,} rows")
    return rows


def main() -> None:
    base_rows = _pull_base()
    base_fens = {r["fen"] for r in base_rows}

    n_candidates = build_candidates(base_fens)
    if n_candidates == 0:
        raise SystemExit("No new candidates survived filtering/dedup.")
    kept = grade_candidates()
    per_book_kept: dict[str, int] = {}
    for r in kept:
        per_book_kept[r["src"]] = per_book_kept.get(r["src"], 0) + 1

    if os.path.exists(OUT_PATH):
        n_total = sum(1 for line in open(OUT_PATH) if line.strip())
        n_new = n_total - len(base_rows)
        print(f"v{VER} slice already built: {n_total:,} rows in {OUT_PATH}")
    else:
        new_rows = format_new_rows(kept)
        n_new = len(new_rows)
        n_total = len(base_rows) + n_new
        tmp = OUT_PATH + ".tmp"
        with open(tmp, "w") as f:
            for r in base_rows + new_rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, OUT_PATH)
        print(f"[3/4] wrote {n_total:,} rows ({len(base_rows):,} base + "
              f"{n_new:,} new) -> {OUT_PATH}")

    stats = json.load(open(STATS_PATH)) if os.path.exists(STATS_PATH) else {}
    params = {
        "base_key": BASE_KEY,
        "base_rows": len(base_rows),
        "new_source": SOURCE_NOTE,
        "new_rows": n_new,
        "max_cp_loss": MAX_CP,
        "depth": base.DEPTH,
        "seed": base.SEED,
        "format": "cot reason-then-move (human commentary)",
        "books": [{"id": b["id"], "title": b["title"], "author": b["author"],
                   "year": b["year"], "license": b["license"],
                   "survivors": per_book_kept.get(b["id"], 0),
                   **{k: stats.get(b["id"], {}).get(k) for k in
                      ("games_started", "games_kept", "candidates", "new")}}
                  for b in BOOKS],
    }
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": n_total, "exhausted": True, "params": params})
    dataset_registry.push(OUT_KEY, OUT_PATH, meta_path,
                          rows=n_total, exhausted=True, params=params)
    print(f"[4/4] registered dataset key: {OUT_KEY} ({n_total:,} rows)")

    write_report(kept, base_rows, per_book_kept)


if __name__ == "__main__":
    main()
