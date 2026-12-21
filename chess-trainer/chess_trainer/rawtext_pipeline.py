"""
rawtext_pipeline.py -- raw chess PROSE chunks: the *unstructured* blend slice
=============================================================================

Task #434. Production terse corpora ship with a ~8% grounded commentary-CoT
slice (:mod:`chess_trainer.cot_blend`). That slice earns its place purely as a
terse-strength regulariser -- the fixed-budget A/B in
``docs/research/COT_AB_VERDICT.md`` bought +0.16 sampled match and +24pp
completion with it -- and nobody actually wants the CoT interface. What the
record has never tested is *why* it works:

* **Structure hypothesis** -- the value is in the move-aligned, NAG-filtered,
  cp<=15-gated, FEN-grounded row format (reason -> ``<move>``): the slice
  teaches the model to tie prose to a concrete legal move in a concrete
  position.
* **Text hypothesis** -- the value is in the chess *prose* itself: an English
  chess-knowledge prior that happens to be delivered as CoT rows.

This module builds the slice that isolates the second hypothesis: the SAME
sources that feed the commentary slice (annotated-PGN comments, public-domain
books, CC YouTube transcripts), chunked as raw completion-only language-model
text. No alignment to moves, no Stockfish gate, no NAG filter, no FENs -- the
only filtering is "is this line prose or a move table / diagram / running
head", which is not a quality gate but a de-junking step.

Why it matters commercially: the alignment pipeline throws away most of every
source (a book yields ~10 usable rows after FEN dedup -- see
``docs/research/*OCR*`` and the books report), and any transcript whose video
cannot be matched to a game is discarded entirely. If raw text regularises as
well, supply stops being the binding constraint.

Row format (completion-only LM rows)
------------------------------------
``{"prompt": "Chess text:\\n", "completion": "<chunk>\\n", "source": ..., "docs": [...]}``

The trainer masks loss to the completion (``tinker_io.build_sft_datum_from_ids``
zeroes the prompt region), so the loss lands on the prose and nothing else. The
prompt is deliberately trivial rather than empty: the datum builder's weight
vector is ``[0.0] * (len(prompt) - 1) + [1.0] * len(completion)``, which only
lines up with the shifted targets when the prompt has at least one token.

Chunking
--------
Sentence-boundary packing to ``[RAWTEXT_MIN_TOKENS, RAWTEXT_MAX_TOKENS]``
(256..768 by default, target 512) measured with the *model's own* tokenizer.
Documents are packed end-to-end within a source (separated by a blank line) so
that short documents -- most annotated games carry only a few hundred tokens of
comments -- are not thrown away for being under the minimum. Chunks are
deduplicated within the slice only: overlap with the structured commentary
slice is inherent (same sources) and intended, since the A/B swaps one
representation of the same text for another.

Build (~20M tokens by default, roughly 2x what a 400k-row A/B arm needs)::

    PYTHONPATH=chess-trainer python -m chess_trainer.rawtext_pipeline

Env (all defaulted):
  RAWTEXT_VERSION        v1        dataset key suffix
  RAWTEXT_TOKEN_BUDGET   20000000  total tokens to build (0 = every source, no cap)
  RAWTEXT_MIN_TOKENS     256       chunk floor
  RAWTEXT_TARGET_TOKENS  512       chunk target
  RAWTEXT_MAX_TOKENS     768       chunk ceiling
  RAWTEXT_SOURCES        video,pgn,web_*   which sources to mine (see
                                           SOURCE_ORDER; "books" is opt-in)
  RAWTEXT_PRIOR          rawtext_chunks_v4 prior slice, for freshness counts
  MODEL_NAME             Qwen/Qwen3-8B     tokenizer used for the token counts
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import re
import time
import urllib.request

from chess_trainer import dataset_registry

ART = "chess-trainer/artifacts"

VERSION = os.environ.get("RAWTEXT_VERSION", "v1")
# 0 = mine every source dry. The slice is built once and *selected from* by the
# A/B, so building it whole also gives the verdict's supply-economics table a
# real number for "how much raw text do these sources actually hold".
TOKEN_BUDGET = int(os.environ.get("RAWTEXT_TOKEN_BUDGET", "0"))
MIN_TOKENS = int(os.environ.get("RAWTEXT_MIN_TOKENS", "256"))
TARGET_TOKENS = int(os.environ.get("RAWTEXT_TARGET_TOKENS", "512"))
MAX_TOKENS = int(os.environ.get("RAWTEXT_MAX_TOKENS", "768"))
SOURCES = tuple(s.strip() for s in
                os.environ.get(
                    "RAWTEXT_SOURCES",
                    "video,pgn,web_stackexchange,web_wikipedia,"
                    "web_chessable,web_reddit").split(",")
                if s.strip())
# Previous slice version, used only to *count* how much of a new build is
# genuinely new text (never to filter -- the slice stays a superset).
PRIOR_KEY = os.environ.get("RAWTEXT_PRIOR", "rawtext_chunks_v4")

OUT_PATH = f"{ART}/rawtext_chunks_{VERSION}.jsonl"
META_PATH = f"{ART}/rawtext_chunks_{VERSION}.meta.json"
DATASET_KEY = f"rawtext_chunks_{VERSION}"

# The trivial prompt every raw row carries. One line, no position, no task --
# its only job is to give the completion-only mask a token to hang off.
RAW_PROMPT = "Chess text:\n"


# --------------------------------------------------------------------------- #
# tokenizer (the model's own -- token counts only mean something to it)
# --------------------------------------------------------------------------- #
_TOKENIZER = None


def get_tokenizer():
    """The base model's HF tokenizer, loaded once.

    ``sft_train`` gets this object from the Tinker training client; a pure data
    build has no client, so we load the same tokenizer from the hub directly.
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        name = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B")
        _TOKENIZER = AutoTokenizer.from_pretrained(name)
    return _TOKENIZER


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False))


# --------------------------------------------------------------------------- #
# "is this prose?" -- de-junking, NOT a quality gate
# --------------------------------------------------------------------------- #
_MOVE_NUM_RE = re.compile(r"^\d{1,3}[.)]?$")
_SAN_RE = re.compile(
    r"^(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?|"
    r"[a-h](?:x[a-h])?[1-8](?:=[QRBN])?|O-O(?:-O)?)[+#!?]*$")
# Descriptive notation as printed in pre-war books: P-K4, KtxP, Q-B3, R-K1,
# 0-0, P-QKt4, KxR ...
_DESC_RE = re.compile(
    r"^(?:P|Kt|N|K|Q|R|B)[-x](?:[KQ]?(?:R|Kt|N|B|P))?[1-8]?[+#!?]*$")
_RESULT_RE = re.compile(r"^(?:1-0|0-1|1/2-1/2|\u00bd-\u00bd|\*)$")
_ELLIPSIS_RE = re.compile(r"^\.{2,}$")
_DIAGRAM_RE = re.compile(r"^[\s|+_\-.=*#/\\]+$")
# Transcriber notes, licence blurbs, scan credits: prose, but not chess prose.
_BOILERPLATE_RE = re.compile(
    r"project gutenberg|gutenberg-tm|e-?text|transcriber|proofread|"
    r"public domain|copyright|all rights reserved|archive\.org|"
    r"digitized by|scanned by|ascii (?:line )?drawing", re.I)
_TAG_RE = re.compile(r"\[%[^\]]*\]")
_URL_RE = re.compile(r"https?://\S+")
_PGN_HEADER_RE = re.compile(r"^\[[A-Za-z]+\s+\"")


def _digit_density(s: str) -> float:
    return sum(c.isdigit() for c in s) / max(1, len(s))


def _nonascii_density(s: str) -> float:
    return sum(1 for c in s if ord(c) > 127) / max(1, len(s))


def looks_like_movetext(s: str) -> bool:
    """True for game scores / move tables in either SAN or descriptive form."""
    toks = s.split()
    if len(toks) < 3:
        return False
    moveish = 0
    for t in toks:
        t = t.strip(",;:")
        if (_MOVE_NUM_RE.match(t) or _SAN_RE.match(t) or _DESC_RE.match(t)
                or _RESULT_RE.match(t) or _ELLIPSIS_RE.match(t)
                or t in ("x", "-", "ch", "ch.", "dis", "e.p.")):
            moveish += 1
    return moveish / len(toks) >= 0.5


def is_prose_line(s: str) -> bool:
    """Line-level de-junking for OCR'd / hard-wrapped book text."""
    s = s.strip()
    if len(s) < 12:
        return False
    if _DIAGRAM_RE.match(s) or _PGN_HEADER_RE.match(s):
        return False
    if s.isupper():                       # running heads, chapter banners
        return False
    if _digit_density(s) > 0.2:           # page numbers, tabulated scores
        return False
    if _nonascii_density(s) > 0.05:       # glyph soup
        return False
    if looks_like_movetext(s):
        return False
    # Real sentences have real words.
    return len(re.findall(r"[a-z]{3,}", s)) >= 3


def paragraphs_from_text(text: str, *, min_chars: int = 120) -> list[str]:
    """Split raw book/article text into prose paragraphs.

    Non-prose lines (move tables, diagrams, running heads) act as paragraph
    breaks and are dropped; the surviving lines are re-joined into paragraphs.
    """
    out: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        para = " ".join(" ".join(buf).split())
        buf.clear()
        if len(para) < min_chars:
            return
        if len(re.findall(r"[a-z]{3,}", para)) < 12:
            return
        if _digit_density(para) > 0.15:
            return
        if _BOILERPLATE_RE.search(para):
            return
        out.append(para)

    for line in text.splitlines():
        if not line.strip() or not is_prose_line(line):
            flush()
            continue
        buf.append(line.strip())
    flush()
    return out


def clean_prose(text: str) -> str:
    """Light cleaning shared by every source: strip annotation tags, URLs and
    brace/bracket residue, collapse whitespace."""
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.replace("{", " ").replace("}", " ")
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Source 1: annotated-PGN comment prose (the structured slice's main source)
# --------------------------------------------------------------------------- #
_COMMENT_RE = re.compile(r"\{([^{}]*)\}")


def iter_pgn_docs(max_docs: int = 0):
    """Yield ``(doc_id, prose)`` -- one document per annotated game.

    The comments are lifted straight out of the PGN text with a regex: no board
    replay, no move alignment, no NAG filter, no Stockfish. That IS the
    experiment -- the structured pipeline's alignment is exactly what this arm
    is testing the value of.
    """
    from chess_trainer import commentary_cot_pipeline as base

    shards = base._download_shards()
    n_docs = 0
    for path in shards:
        with open(path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError):
                    continue
                parts: list[str] = []
                for raw in _COMMENT_RE.findall(text):
                    c = clean_prose(raw)
                    if len(c) < 20:
                        continue
                    if _nonascii_density(c) > 0.05:
                        continue
                    if looks_like_movetext(c):
                        continue
                    if len(re.findall(r"[a-z]{3,}", c)) < 4:
                        continue
                    parts.append(c)
                if not parts:
                    continue
                n_docs += 1
                yield (f"{os.path.basename(path)[-5:]}:{i}", " ".join(parts))
                if max_docs and n_docs >= max_docs:
                    return


# --------------------------------------------------------------------------- #
# Source 2: public-domain books (Gutenberg + Internet Archive OCR)
# --------------------------------------------------------------------------- #
def iter_book_docs():
    """Yield ``(book_id, prose)`` for every book in the commentary inventory.

    Uses the same downloader (and therefore the same reflowed djvu text) the
    structured book pipeline uses, then keeps the prose the alignment step
    throws away.
    """
    from chess_trainer import commentary_cot_books as books

    texts = books._download_books()
    for book in books.BOOKS:
        text = texts.get(book["id"], "")
        if not text:
            continue
        mstart = re.search(r"\*\*\* ?START OF.*?\*\*\*", text)
        mend = re.search(r"\*\*\* ?END OF.*?\*\*\*", text)
        if mstart:
            text = text[mstart.end():]
        if mend:
            text = text[: mend.start()]
        paras = paragraphs_from_text(text)
        if paras:
            yield (book["id"], "\n\n".join(paras))


# --------------------------------------------------------------------------- #
# Source 3: CC YouTube transcripts (full retained transcripts + span fallback)
# --------------------------------------------------------------------------- #
def iter_video_docs():
    """Yield ``(video_id, prose)`` from the video harvest.

    Primary supply: the transcripts log the harvester keeps since the
    retention change (``commentary_cot_video.TRANSCRIPTS_LOG``) -- the full
    cleaned transcript of every CC video whose transcript was fetched,
    including videos that failed game alignment. Fallback: for videos
    processed *before* retention existed (whole transcripts were thrown
    away), the aligned spans in the processed log are all that survives, so
    those are still mined for any video absent from the transcripts log.
    """
    tdir = f"{ART}/video_harvest"
    os.makedirs(tdir, exist_ok=True)
    tpath = f"{tdir}/transcripts.jsonl"
    if not os.path.exists(tpath):
        dataset_registry.pull_log("video_harvest_transcripts.jsonl", tpath)
    seen_full: set[str] = set()
    if os.path.exists(tpath):
        with open(tpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                vid = rec.get("video", "?")
                if vid in seen_full:
                    continue
                text = clean_prose(rec.get("text") or "")
                if len(text) >= 200 and not looks_like_movetext(text):
                    seen_full.add(vid)
                    yield (vid, text)
    else:
        print("  video: no transcripts log available; spans-only fallback.")

    path = f"{tdir}/videos_processed.jsonl"
    if not os.path.exists(path):
        dataset_registry.pull_log("video_harvest_processed.jsonl", path)
    if not os.path.exists(path):
        print("  video: no processed log available; skipping span fallback.")
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = rec.get("video", "?")
            if vid in seen_full:
                continue  # whole transcript already yielded above
            parts = []
            for row in rec.get("rows") or []:
                c = clean_prose(row.get("comment") or "")
                if len(c) >= 20 and not looks_like_movetext(c):
                    parts.append(c)
            if parts:
                yield (vid, " ".join(parts))


# --------------------------------------------------------------------------- #
# Source 4: chess prose from the web (StackExchange, Wikipedia, forums)
# --------------------------------------------------------------------------- #
# Task #482 measured the *structured* commentary lane dry at 163k rows, which
# caps a repeat-free 8% blend at a ~2.04M-row corpus. The unstructured lane is
# where the remaining supply lives, and it turns out most of it is sitting in
# subsets of the same HuggingFace repo the annotated-PGN shards come from --
# no crawl, no API spend.
WEB_BASE = "https://huggingface.co/datasets/Waterhorse/chess_data/resolve/main/"
WEB_DIR = f"{ART}/rawtext_web"

# Only subsets that are genuinely human chess *prose*. Every exclusion below
# was made after reading samples, not from the directory name:
#
# * ``chess_modeling`` -- templated "given this FEN and UCI move, what is the
#   SAN" drills. Synthetic, and not commentary.
# * ``pro_player`` -- raw PGN movetext from pgnmentor, which is what the terse
#   slice already is.
# * ``ccrl`` / ``lichess_db_37`` / ``chess_puzzle`` -- game records, no prose.
# * ``redpajama`` / ``c4`` / ``oscar`` / ``pile`` (10.5 GB, by far the largest
#   subsets) -- chess-*filtered* general web crawl, and the filter has a high
#   false-positive rate: a 3-document sample held one chess blog post, one
#   review of *The Queen's Gambit*, and one Ukrainian tax story with no chess
#   in it at all. The raw lane earns its keep as an English chess-knowledge
#   prior, so admitting general web text would dilute the one thing it is
#   for. Left on the table deliberately -- this is a quality call, not an
#   unexamined source.
WEB_SUBSETS = {
    "web_stackexchange": {
        "path": "chessgpt_data/stackexchange/data.jsonl",
        "schema": "text",
        "note": "chess.stackexchange Q&A prose",
    },
    "web_wikipedia": {
        "path": "chessgpt_data/wikipedia/wikipedia-data.jsonl-00000-of-00001",
        "schema": "text",
        "note": "chess-related Wikipedia articles",
    },
    "web_chessable": {
        "path": "chessgpt_sft_data/"
                "chessable_forum_conversation_filtered.jsonl.zst",
        "schema": "conversations",
        "note": "Chessable forum threads",
    },
    "web_reddit": {
        "path": "chessgpt_sft_data/reddit_conversation.jsonl.zst",
        "schema": "conversations",
        "note": "r/chess and related subreddit threads",
    },
}


def web_path(name: str) -> str:
    """Local cache path for a web subset (no download)."""
    return os.path.join(WEB_DIR, WEB_SUBSETS[name]["path"].rsplit("/", 1)[-1])


def _download_web(name: str) -> str:
    path = web_path(name)
    os.makedirs(WEB_DIR, exist_ok=True)
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        url = WEB_BASE + WEB_SUBSETS[name]["path"]
        print(f"[rawtext] downloading {name}: {url}", flush=True)
        tmp = path + ".tmp"
        with urllib.request.urlopen(url, timeout=900) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, path)
    return path


def _iter_jsonl_lines(path: str):
    """Yield text lines from a .jsonl or .jsonl.zst file."""
    if path.endswith(".zst"):
        import zstandard

        with open(path, "rb") as fh:
            reader = zstandard.ZstdDecompressor().stream_reader(fh)
            yield from io.TextIOWrapper(reader, encoding="utf-8")
    else:
        with open(path) as f:
            yield from f


def iter_web_docs(name: str):
    """Yield ``(doc_id, prose)`` for one web prose subset.

    These sources store a whole post/article as a single whitespace-collapsed
    line, so the runs of 2+ spaces that used to be newlines are restored first
    -- otherwise ``paragraphs_from_text`` sees one enormous line and the
    movetext filter throws away a whole document because one clause in it
    happened to quote a variation.
    """
    spec = WEB_SUBSETS[name]
    path = _download_web(name)
    for i, line in enumerate(_iter_jsonl_lines(path)):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if spec["schema"] == "text":
            text = d.get("text") or ""
            meta = d.get("metadata") or {}
            doc_id = str(meta.get("id") or meta.get("url") or i)
        else:
            turns = d.get("conversations") or []
            text = "\n\n".join(t.get("text") or "" for t in turns)
            doc_id = str(i)
        if not text.strip():
            continue
        paras = paragraphs_from_text(re.sub(r"[ \t]{2,}", "\n", text))
        if paras:
            yield (f"{name}:{doc_id}", "\n\n".join(paras))


def source_bytes(source: str) -> int:
    """On-disk bytes a source was mined from (0 when not a cached file)."""
    if source in WEB_SUBSETS:
        p = web_path(source)
        return os.path.getsize(p) if os.path.exists(p) else 0
    return 0


SOURCE_ITERS = {
    "pgn": iter_pgn_docs,
    "books": iter_book_docs,
    "video": iter_video_docs,
}
SOURCE_ITERS.update(
    {name: functools.partial(iter_web_docs, name) for name in WEB_SUBSETS}
)

# Mining order: the finite, highest-signal sources first so a token budget is
# never eaten by the one abundant source before the others are seen. Reddit is
# last precisely because it is the bulk fill.
SOURCE_ORDER = ("books", "video", "pgn", "web_stackexchange", "web_wikipedia",
                "web_chessable", "web_reddit")


# --------------------------------------------------------------------------- #
# Chunking: sentence-boundary packing with cross-document packing
# --------------------------------------------------------------------------- #
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        for s in _SENT_RE.split(block):
            s = s.strip()
            if s:
                out.append(s)
    return out


def chunk_documents(docs, *, min_tokens: int = MIN_TOKENS,
                    target_tokens: int = TARGET_TOKENS,
                    max_tokens: int = MAX_TOKENS, token_budget: int = 0,
                    tokenizer=None):
    """Pack ``(doc_id, text)`` documents into chunks of [min, max] tokens.

    Yields ``(chunk_text, n_tokens, doc_ids)``. Sentences are the atomic unit;
    a sentence longer than ``max_tokens`` (OCR text often runs on without
    punctuation) is hard split on token boundaries. Documents are packed
    back-to-back with a blank line between them, so short documents survive
    instead of being dropped for missing the floor.
    """
    if min_tokens * 2 > max_tokens:
        raise SystemExit(
            f"[rawtext] need max_tokens ({max_tokens}) >= 2 * min_tokens "
            f"({min_tokens}) so no prose is ever dropped between the floor "
            "and the ceiling.")
    tok = tokenizer or get_tokenizer()
    buf: list[str] = []
    buf_tokens = 0
    buf_docs: list[str] = []
    emitted_tokens = 0

    def flush():
        nonlocal buf, buf_tokens, buf_docs
        text = " ".join(buf).strip()
        n = buf_tokens
        docs_ = list(dict.fromkeys(buf_docs))
        buf, buf_tokens, buf_docs = [], 0, []
        return text, n, docs_

    for doc_id, text in docs:
        sentences = split_sentences(text)
        if not sentences:
            continue
        enc = tok(sentences, add_special_tokens=False)["input_ids"]
        for sent, ids in zip(sentences, enc):
            n = len(ids)
            if n > max_tokens:
                # Hard split an over-long "sentence" into max-sized pieces.
                for start in range(0, n, max_tokens):
                    piece_ids = ids[start:start + max_tokens]
                    if len(piece_ids) < min_tokens and buf_tokens == 0:
                        # tail too small to stand alone: fall through to the
                        # normal accumulate path
                        sent_piece = tok.decode(piece_ids)
                        buf.append(sent_piece)
                        buf_tokens += len(piece_ids)
                        buf_docs.append(doc_id)
                        continue
                    if buf_tokens:
                        text_out, n_out, docs_out = flush()
                        if n_out >= min_tokens:
                            emitted_tokens += n_out
                            yield text_out, n_out, docs_out
                            if token_budget and emitted_tokens >= token_budget:
                                return
                    yield_text = tok.decode(piece_ids)
                    emitted_tokens += len(piece_ids)
                    yield yield_text, len(piece_ids), [doc_id]
                    if token_budget and emitted_tokens >= token_budget:
                        return
                continue
            if buf_tokens + n > max_tokens:
                if buf_tokens >= min_tokens:
                    text_out, n_out, docs_out = flush()
                    emitted_tokens += n_out
                    yield text_out, n_out, docs_out
                    if token_budget and emitted_tokens >= token_budget:
                        return
                else:
                    # Buffer too small to stand alone but the sentence would
                    # overflow it: emit the sentence on its own (it must clear
                    # the floor, since buf + sent > max >= 2 * min) and keep
                    # the buffer for the next sentences. Nothing is dropped.
                    emitted_tokens += n
                    yield sent, n, [doc_id]
                    if token_budget and emitted_tokens >= token_budget:
                        return
                    continue
            buf.append(sent)
            buf_tokens += n
            buf_docs.append(doc_id)
            if buf_tokens >= target_tokens:
                text_out, n_out, docs_out = flush()
                emitted_tokens += n_out
                yield text_out, n_out, docs_out
                if token_budget and emitted_tokens >= token_budget:
                    return
        # Document boundary: keep packing, with a visible paragraph break.
        if buf:
            buf.append("\n\n")
    if buf_tokens >= min_tokens:
        text_out, n_out, docs_out = flush()
        yield text_out, n_out, docs_out


def _norm_key(text: str) -> str:
    return hashlib.sha1(
        " ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _prior_keys(prior_key: str) -> set[str]:
    """Chunk keys of the previous slice version, for a freshness count.

    Growth only means something if the rows are new text, so every row is
    checked against the prior version and the surviving count is reported per
    source. This is a *report*, not a filter: the slice stays a superset of its
    predecessor so a blend can draw the whole supply from one dataset key.
    """
    if not prior_key:
        return set()
    path = f"{ART}/{prior_key}.jsonl"
    meta = f"{ART}/{prior_key}.meta.json"
    if not os.path.exists(path):
        try:
            if not dataset_registry.pull(prior_key, path, meta):
                return set()
        except Exception as exc:  # a missing prior must not fail a build
            print(f"[rawtext] prior slice {prior_key} unavailable ({exc}); "
                  "freshness counts omitted")
            return set()
    keys = set()
    with open(path) as f:
        for line in f:
            try:
                keys.add(_norm_key(json.loads(line).get("completion", "")))
            except json.JSONDecodeError:
                continue
    print(f"[rawtext] prior slice {prior_key}: {len(keys):,} chunk keys")
    return keys


def make_row(text: str, source: str, docs: list[str]) -> dict:
    return {
        "prompt": RAW_PROMPT,
        "completion": text.strip() + "\n",
        "source": source,
        "docs": docs[:4],
    }


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(out_path: str = OUT_PATH, *, token_budget: int = TOKEN_BUDGET,
          sources: tuple = SOURCES, prior_key: str = PRIOR_KEY) -> dict:
    """Build the raw-text slice and register it with per-source provenance."""
    t0 = time.time()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok = get_tokenizer()
    prompt_tokens = len(tok.encode(RAW_PROMPT, add_special_tokens=False))

    seen: set[str] = set()
    prior_keys = _prior_keys(prior_key)
    per_source: dict[str, dict] = {}
    total_tokens = 0
    n_rows = 0
    fresh_rows = 0
    tmp = out_path + ".tmp"

    # Finite, highest-signal sources first, so a token budget is never eaten by
    # the one abundant source before the others have been seen at all.
    order = [s for s in SOURCE_ORDER if s in sources]
    with open(tmp, "w") as out:
        for source in order:
            remaining = max(0, token_budget - total_tokens) if token_budget else 0
            if token_budget and remaining <= 0:
                per_source[source] = {"rows": 0, "tokens": 0, "docs": 0,
                                      "skipped": "token budget already met"}
                continue
            stats = {"rows": 0, "tokens": 0, "docs": 0, "duplicate_rows": 0,
                     "fresh_rows": 0}
            docs_seen: set[str] = set()
            t_src = time.time()

            def _counting(iterator):
                for doc_id, text in iterator:
                    docs_seen.add(doc_id)
                    yield doc_id, text

            print(f"[rawtext] mining {source} "
                  f"(budget left: {remaining:,} tokens)" if token_budget
                  else f"[rawtext] mining {source}")
            for text, n_tok, docs in chunk_documents(
                _counting(SOURCE_ITERS[source]()), token_budget=remaining
            ):
                key = _norm_key(text)
                if key in seen:
                    stats["duplicate_rows"] += 1
                    continue
                seen.add(key)
                row = make_row(text, source, docs)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                stats["rows"] += 1
                stats["tokens"] += n_tok + prompt_tokens
                total_tokens += n_tok + prompt_tokens
                n_rows += 1
                if key not in prior_keys:
                    stats["fresh_rows"] += 1
                    fresh_rows += 1
                if stats["rows"] % 5000 == 0:
                    print(f"  {source}: {stats['rows']:,} chunks, "
                          f"{stats['tokens']:,} tokens "
                          f"({time.time()-t0:.0f}s)", flush=True)
            stats["docs"] = len(docs_seen)
            stats["seconds"] = round(time.time() - t_src, 1)
            stats["mb"] = round(source_bytes(source) / 1e6, 1)
            stats["tokens_per_hour"] = (
                int(stats["tokens"] / stats["seconds"] * 3600)
                if stats["seconds"] > 0 else 0)
            per_source[source] = stats
            print(f"  {source}: {stats['rows']:,} chunks from "
                  f"{stats['docs']:,} documents, {stats['tokens']:,} tokens "
                  f"({stats['duplicate_rows']:,} duplicates dropped, "
                  f"{stats['fresh_rows']:,} new vs {prior_key or 'n/a'}, "
                  f"{stats['seconds']:.0f}s)", flush=True)
    os.replace(tmp, out_path)

    params = {
        "version": VERSION,
        "sources": list(order),
        "min_tokens": MIN_TOKENS,
        "target_tokens": TARGET_TOKENS,
        "max_tokens": MAX_TOKENS,
        "token_budget": token_budget,
        "prompt": RAW_PROMPT,
        "tokenizer": os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B"),
        "per_source": per_source,
        "total_tokens": total_tokens,
        "mean_tokens_per_row": round(total_tokens / n_rows, 1) if n_rows else 0,
        "prior_key": prior_key,
        "fresh_rows": fresh_rows,
        "fresh_tokens": sum(s.get("tokens", 0) for name, s in per_source.items()
                            if name in WEB_SUBSETS),
    }
    meta = {"rows": n_rows, "params": params,
            "build_minutes": round((time.time() - t0) / 60, 1)}
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    dataset_registry.push(DATASET_KEY, out_path, META_PATH,
                          rows=n_rows, exhausted=False, params=params)
    print(f"[rawtext] {n_rows:,} chunks / {total_tokens:,} tokens -> "
          f"{out_path} (key {DATASET_KEY}, "
          f"{meta['build_minutes']:.1f} min)")
    return meta


def ensure_slice(path: str = OUT_PATH, *, token_budget: int = TOKEN_BUDGET) -> dict:
    """Local file -> object storage -> build. Returns the meta dict."""
    if os.path.exists(path) and os.path.exists(META_PATH):
        with open(META_PATH) as f:
            return json.load(f)
    if dataset_registry.pull(DATASET_KEY, path, META_PATH):
        with open(META_PATH) as f:
            return json.load(f)
    return build(path, token_budget=token_budget)


def main() -> None:
    build()


if __name__ == "__main__":
    main()
