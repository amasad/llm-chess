"""
commentary_cot_pipeline -- human annotated-game commentary as a CoT slice
=========================================================================

Task #263. The fixed-budget A/B (task #242) proved a ~8% grounded CoT slice
lifts TERSE strength. Existing slices are engine-templated (prose derived from
Stockfish analysis) or frontier-generated (closed lane). This module builds a
third variant from *human* annotations: public annotated PGNs (the ChessGPT
corpus ``Waterhorse/chess_data`` on HuggingFace, itself sourced from Lichess
studies and public PGN libraries, Apache-2.0) are replayed with python-chess,
and every mainline move that carries a real comment becomes a candidate row::

    FEN before the move  +  the human's comment (cleaned)  +  <move>uci</move>

in exactly the reason-then-move shape ``cot_data_pipeline`` emits, so the
existing A/B harness consumes the slice unchanged.

Quality gates (the frontier-mix lesson: prose must stay grounded and the move
labels must stay strong):

* **Position-referencing filter** -- keep a comment only if it names concrete
  squares/SAN moves or uses at least two distinct chess-plan terms; drop empty
  chatter, URLs, greetings, and ``[%...]`` annotation tags (clock/eval glyphs).
* **NAG gate** -- drop moves the annotator themselves flagged as dubious/bad
  (``?``, ``??``, ``?!`` NAGs): the comment explains a *mistake* there.
* **Stockfish gate** -- grade the annotated move's centipawn loss vs best at
  ``COMMENTARY_DEPTH`` and keep only ``cp_loss <= COMMENTARY_MAX_CP_LOSS``
  (default 15, matching the strictest frontier gate).
* **Dedup by FEN** across the whole corpus.

Candidates are shuffled with a fixed seed before grading, so the expensive
Stockfish pass stops as soon as ``COMMENTARY_TARGET_ROWS`` survivors exist and
the kept set is an unbiased sample of the filtered pool.

Run (workspace root, ``PYTHONPATH=chess-trainer``)::

    python -u -m chess_trainer.commentary_cot_pipeline

Env (all defaulted):
  COMMENTARY_TARGET_ROWS   12273   match the task-242 slice size exactly;
                                   **0 = ALL-SURVIVORS mode** (task #279):
                                   grade every candidate, keep every survivor,
                                   restart-proof via an append-only graded log
  COMMENTARY_MAX_CP_LOSS   15      Stockfish gate on the annotated move
  COMMENTARY_DEPTH         12      grading depth
  COMMENTARY_PROCS         cpu-1   parallel Stockfish workers
  COMMENTARY_MAX_PLY       0       optional ply cap (0 = no cap)
  COMMENTARY_SEED          0       shuffle seed for the grading order
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import random
import re
import urllib.request

import chess
import chess.pgn

from chess_trainer import chess_core
from chess_trainer import dataset_registry
from chess_trainer import harvest_stop
from chess_trainer import stockfish_engine as sf
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
SHARD_DIR = f"{ART}/annotated_pgn"
SHARD_URLS = [
    "https://huggingface.co/datasets/Waterhorse/chess_data/resolve/main/"
    "chessgpt_data/annotated_pgn/annotated_pgn-data.jsonl-0000%d-of-00002" % i
    for i in (0, 1)
]
CANDIDATES_PATH = f"{ART}/commentary_cot_candidates.jsonl"

TARGET = int(os.environ.get("COMMENTARY_TARGET_ROWS", "12273"))
ALL_MODE = TARGET <= 0  # grade everything, keep every survivor
MAX_CP = int(os.environ.get("COMMENTARY_MAX_CP_LOSS", "15"))
DEPTH = int(os.environ.get("COMMENTARY_DEPTH", "12"))
PROCS = int(os.environ.get("COMMENTARY_PROCS", str(max(1, (os.cpu_count() or 2) - 1))))
MAX_PLY = int(os.environ.get("COMMENTARY_MAX_PLY", "0"))
SEED = int(os.environ.get("COMMENTARY_SEED", "0"))

OUT_PATH = (f"{ART}/commentary_cot_slice_all.jsonl" if ALL_MODE
            else f"{ART}/commentary_cot_slice.jsonl")
# ALL mode appends every graded (fen, cp_loss|null) here, so a workflow
# restart resumes grading instead of redoing hours of Stockfish work.
GRADED_LOG = f"{ART}/commentary_cot_graded_all.jsonl"
# The graded log is gitignored, so a task merge wipes it; mirror it to object
# storage (pull-on-start, push at grading boundaries) so a fresh environment
# resumes grading instead of re-running Stockfish on already-graded FENs.
GRADED_LOG_NAME = "commentary_cot_graded_all.jsonl"
# Push the graded log every N graded candidates (0 disables periodic pushes).
GRADED_PUSH_EVERY = int(os.environ.get("COMMENTARY_GRADED_PUSH_EVERY", "2000"))

DATASET_KEY = (f"commentary_cot_cp{MAX_CP}_all" if ALL_MODE
               else f"commentary_cot_cp{MAX_CP}_s{TARGET}")

# NAGs that mark the *played* move as a mistake -- the comment there explains
# what went wrong, so training "reason -> play it" on it would be poison.
_BAD_NAGS = {2, 4, 6, 9}  # ?, ??, ?!, worst move

_TAG_RE = re.compile(r"\[%[^\]]*\]")            # [%clk ...], [%eval ...], [%csl ...]
_URL_RE = re.compile(r"https?://\S+")
_SQUARE_RE = re.compile(r"\b[a-h][1-8]\b")
_SAN_RE = re.compile(r"\b(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8][+#]?|O-O(?:-O)?)\b")
_CHATTER_RE = re.compile(
    r"(subscribe|click|my channel|thanks for|please like|check out my|"
    r"lichess\.org/@|this study|next chapter)", re.IGNORECASE)

_PLAN_TERMS = (
    "pawn", "knight", "bishop", "rook", "queen", "king", "castl", "attack",
    "defend", "defense", "defence", "pin", "fork", "skewer", "sacrifice",
    "center", "centre", "file", "rank", "diagonal", "endgame", "middlegame",
    "opening", "develop", "mate", "check", "exchange", "capture", "threat",
    "outpost", "weakness", "space", "initiative", "tempo", "passed pawn",
    "structure", "blockade", "zugzwang", "promotion", "counterplay",
)


def _download_shards() -> list[str]:
    os.makedirs(SHARD_DIR, exist_ok=True)
    paths = []
    for url in SHARD_URLS:
        # Arm-file abort boundary (task #504): shards download atomically.
        harvest_stop.check("annotated shard downloads")
        path = os.path.join(SHARD_DIR, url.rsplit("/", 1)[-1])
        if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
            print(f"downloading {url} ...")
            tmp = path + ".tmp"
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
        print(f"  shard ready: {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        paths.append(path)
    return paths


def clean_comment(raw: str) -> str:
    """Strip annotation tags/URLs and normalise whitespace."""
    text = _TAG_RE.sub(" ", raw)
    text = _URL_RE.sub(" ", text)
    text = text.replace("{", " ").replace("}", " ")
    return " ".join(text.split())


def comment_references_position(text: str) -> bool:
    """True when the comment talks about *this position* rather than chatter."""
    return classify_comment(text) not in ("chatter", "no_position_ref")


def classify_comment(text: str) -> str | None:
    """``None`` when the comment passes the gate, else the rejection reason.

    The single implementation of the frozen comment gate, shared by every
    commentary lane so their rejection counts are comparable and so no lane
    can drift away from the thresholds the slice A/B was run under
    (docs/research/COT_AB_VERDICT.md). Reasons match the ``reject_*`` funnel
    stages in ``commentary_funnel.STAGES``.

    THRESHOLDS ARE FROZEN. Task #482 added the counting, not the criteria:
    loosening the gate would confound every comparison against an existing
    slice version.
    """
    if not (40 <= len(text) <= 600):
        return "length"
    # mostly-ASCII prose (drops non-English and glyph soup)
    if sum(1 for c in text if ord(c) > 127) > len(text) * 0.05:
        return "nonascii"
    if _CHATTER_RE.search(text):
        return "chatter"
    if _SQUARE_RE.search(text) or _SAN_RE.search(text):
        return None
    low = text.lower()
    if sum(1 for t in _PLAN_TERMS if t in low) >= 2:
        return None
    return "no_position_ref"


def _comment_ok(text: str) -> bool:
    return classify_comment(text) is None


def iter_game_candidates(game, funnel=None, src: str | None = None,
                         max_ply: int | None = None):
    """Yield gated (fen, moves_uci, move_uci, ply, comment) rows from a game.

    The shared mainline walk used by every structured commentary lane, with
    each rejection counted into ``funnel`` when one is supplied. Yields
    nothing (and counts ``games_illegal``) for a game whose mainline does not
    replay legally.
    """
    if max_ply is None:
        max_ply = MAX_PLY
    if game.headers.get("Variant", "Standard") not in ("Standard", "From Position"):
        if funnel:
            funnel.bump("games_variant", src=src)
        return
    board = game.board()
    ply = 0
    node = game
    rows = []
    annotated = False
    while node.variations:
        node = node.variation(0)  # mainline only
        move = node.move
        if move is None or move not in board.legal_moves:
            if funnel:
                funnel.bump("games_illegal", src=src)
            return
        if funnel:
            funnel.bump("moves_seen", src=src)
        comment = clean_comment(node.comment or "")
        if comment:
            annotated = True
            if funnel:
                funnel.bump("comments_seen", src=src)
            if node.nags & _BAD_NAGS:
                if funnel:
                    funnel.bump("reject_nag", src=src)
            elif max_ply > 0 and ply >= max_ply:
                if funnel:
                    funnel.bump("reject_ply_cap", src=src)
            else:
                reason = classify_comment(comment)
                if reason is not None:
                    if funnel:
                        funnel.bump(f"reject_{reason}", src=src)
                else:
                    if funnel:
                        funnel.bump("candidates", src=src)
                    rows.append((board.fen(),
                                 [m.uci() for m in board.move_stack],
                                 move.uci(), ply, comment))
        board.push(move)
        ply += 1
    if funnel:
        funnel.bump("games_parsed", src=src)
        if annotated:
            funnel.bump("games_annotated", src=src)
    yield from rows


def _iter_candidate_rows(shards: list[str], funnel=None, src: str = "chessgpt_annotated"):
    """Yield (fen, moves_uci, move_uci, ply, comment) for every kept comment."""
    n_games = n_bad = 0
    for path in shards:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if funnel:
                    funnel.bump("docs_seen", src=src)
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError):
                    if funnel:
                        funnel.bump("docs_empty", src=src)
                    continue
                try:
                    game = chess.pgn.read_game(io.StringIO(text))
                except Exception:
                    n_bad += 1
                    if funnel:
                        funnel.bump("games_corrupt", src=src)
                    continue
                if game is None:
                    n_bad += 1
                    if funnel:
                        funnel.bump("games_corrupt", src=src)
                    continue
                if funnel:
                    funnel.bump("games_seen", src=src)
                if game.headers.get("Variant", "Standard") not in ("Standard", "From Position"):
                    if funnel:
                        funnel.bump("games_variant", src=src)
                    continue
                n_games += 1
                if n_games % 20000 == 0:
                    print(f"  ... {n_games:,} games parsed")
                board = game.board()
                ply = 0
                node = game
                ok = True
                annotated = False
                while node.variations:
                    node = node.variation(0)  # mainline only
                    move = node.move
                    if move not in board.legal_moves:
                        ok = False
                        break
                    if funnel:
                        funnel.bump("moves_seen", src=src)
                    comment = clean_comment(node.comment or "")
                    if comment:
                        annotated = True
                        if funnel:
                            funnel.bump("comments_seen", src=src)
                    reason = None
                    if comment:
                        if node.nags & _BAD_NAGS:
                            reason = "nag"
                        elif MAX_PLY > 0 and ply >= MAX_PLY:
                            reason = "ply_cap"
                        else:
                            reason = classify_comment(comment)
                    if comment and reason is None:
                        if funnel:
                            funnel.bump("candidates", src=src)
                        yield (
                            board.fen(),
                            [m.uci() for m in board.move_stack],
                            move.uci(),
                            ply,
                            comment,
                        )
                    elif comment and funnel:
                        funnel.bump(f"reject_{reason}", src=src)
                    board.push(move)
                    ply += 1
                if not ok:
                    n_bad += 1
                    if funnel:
                        funnel.bump("games_illegal", src=src)
                elif funnel:
                    funnel.bump("games_parsed", src=src)
                    if annotated:
                        funnel.bump("games_annotated", src=src)
    print(f"parsed {n_games:,} games ({n_bad:,} skipped/corrupt)")


def build_candidates(shards: list[str], funnel=None) -> int:
    """Phase 1: parse + filter + dedup-by-FEN into CANDIDATES_PATH."""
    if os.path.exists(CANDIDATES_PATH):
        n = sum(1 for line in open(CANDIDATES_PATH) if line.strip())
        print(f"[1/3] candidates already built: {n:,} rows in {CANDIDATES_PATH}")
        return n
    seen: set[str] = set()
    n = 0
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for fen, moves, move, ply, comment in _iter_candidate_rows(shards, funnel):
            if fen in seen:
                if funnel:
                    funnel.bump("dedup_within_run", src="chessgpt_annotated")
                continue
            seen.add(fen)
            if funnel:
                funnel.bump("unique_candidates", src="chessgpt_annotated")
            out.write(json.dumps({
                "fen": fen, "moves": moves, "move": move,
                "ply": ply, "comment": comment,
            }) + "\n")
            n += 1
    os.replace(tmp, CANDIDATES_PATH)
    print(f"[1/3] candidates: {n:,} unique-FEN rows -> {CANDIDATES_PATH}")
    return n


# ----------------------------- grading workers ----------------------------- #
_worker_engine = None


def _worker_init():
    global _worker_engine
    import chess.engine as ce
    from chess_trainer.config import CONFIG
    _worker_engine = ce.SimpleEngine.popen_uci(CONFIG.stockfish_path)


def _grade_one(row: dict) -> tuple[dict, int] | None:
    """Return (row, cp_loss) or None if the move is bad (illegal/unparseable).

    Engine failures (e.g. a Stockfish crash killing this worker's engine) are
    NOT graded as None: the engine is restarted and the position retried, so a
    dead engine can't silently reject the rest of the run.
    """
    global _worker_engine
    try:
        board = chess.Board(row["fen"])
        move = chess.Move.from_uci(row["move"])
        if move not in board.legal_moves:
            return None
    except (ValueError, KeyError):
        return None
    for attempt in range(3):
        try:
            loss = sf.move_cp_loss(_worker_engine, board, move, depth=DEPTH)
            return row, loss
        except Exception:
            try:
                _worker_engine.close()
            except Exception:
                pass
            _worker_init()  # fresh engine, then retry
    return None


def _load_graded_log() -> dict[str, int | None]:
    """fen -> cp_loss (None = grading error/illegal) from the append-only log."""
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
                    continue  # torn tail line from a mid-write reboot
    return done


def grade_candidates(n_candidates: int) -> tuple[list[dict], int]:
    """Phase 2: seeded shuffle, then Stockfish-gate.

    TARGET > 0: stop at TARGET survivors (the original unbiased-sample mode).
    ALL mode (TARGET=0): grade EVERY candidate and keep every survivor;
    progress persists to GRADED_LOG so a restart resumes where it left off.
    """
    rows = []
    with open(CANDIDATES_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(SEED).shuffle(rows)

    if ALL_MODE:
        # Restore restart-proof resume state lost to task merges.
        dataset_registry.pull_log(GRADED_LOG_NAME, GRADED_LOG)
    done = _load_graded_log() if ALL_MODE else {}
    # Union rule (task #503): in ALL mode, consult every OTHER lane's graded
    # log too before scheduling anything for Stockfish -- any lane may already
    # have paid to grade a FEN (rejects included), and the gate is frozen, so
    # a prior verdict is this run's verdict. TARGET mode predates the graded
    # log and keeps its legacy unbiased-sample semantics untouched.
    prior: dict = {}
    if ALL_MODE:
        from chess_trainer import commentary_cot_merge as merge_mod
        prior = merge_mod.prior_graded(exclude=GRADED_LOG_NAME)
    todo = [r for r in rows
            if r["fen"] not in done and r["fen"] not in prior]
    n_prior_skip = sum(1 for r in rows
                       if r["fen"] not in done and r["fen"] in prior)
    if done:
        print(f"  resume: {len(done):,} candidates already graded this lane; "
              f"{len(todo):,} to go")
    if prior:
        print(f"  {n_prior_skip:,} candidates already graded by other lanes' "
              f"logs (skipped)")

    kept: list[dict] = []
    if ALL_MODE:  # replay survivors already on a log, in shuffle order
        for r in rows:
            rec = done if r["fen"] in done else (
                prior if r["fen"] in prior else None)
            if rec is not None:
                loss = rec[r["fen"]]
                if loss is not None and loss <= MAX_CP:
                    r["cp_loss"] = loss
                    kept.append(r)
    graded = len(rows) - len(todo)
    log = open(GRADED_LOG, "a") if ALL_MODE else None
    try:
        if todo:
            with mp.Pool(PROCS, initializer=_worker_init) as pool:
                for row, res in zip(todo, pool.imap(_grade_one, todo, chunksize=8)):
                    graded += 1
                    loss = None
                    if res is not None:
                        _, loss = res
                        if loss <= MAX_CP:
                            row["cp_loss"] = loss
                            kept.append(row)
                    if log is not None:
                        log.write(json.dumps({"fen": row["fen"], "cp_loss": loss}) + "\n")
                        if graded % 200 == 0:
                            log.flush()
                        if GRADED_PUSH_EVERY > 0 and graded % GRADED_PUSH_EVERY == 0:
                            log.flush()
                            dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
                    if graded % 500 == 0:
                        print(f"  ... graded {graded:,}/{len(rows):,}  kept {len(kept):,}"
                              f" ({len(kept)/max(graded,1):.0%})", flush=True)
                    if not ALL_MODE and len(kept) >= TARGET:
                        pool.terminate()
                        break
    finally:
        if log is not None:
            log.close()
    if ALL_MODE and todo:
        dataset_registry.push_log(GRADED_LOG_NAME, GRADED_LOG)
    print(f"[2/3] graded {graded:,} candidates; kept {len(kept):,} at cp<={MAX_CP}")
    if ALL_MODE:
        if not kept:
            raise SystemExit("ALL mode kept 0 rows -- something is wrong.")
        return kept, graded
    if len(kept) < TARGET:
        raise SystemExit(
            f"Only {len(kept):,} rows survived the Stockfish gate "
            f"(target {TARGET:,}); relax COMMENTARY_MAX_CP_LOSS or add sources."
        )
    return kept[:TARGET], graded


def format_rows(kept: list[dict]) -> None:
    """Phase 3: render exact CoT-format rows (same schema as cot_data_pipeline)."""
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        for row in kept:
            board = chess.Board(row["fen"])
            # Rebuild move history so the prompt's "Moves so far" is real.
            try:
                b2 = chess_core.board_from_uci_moves(row["moves"])
                if b2.fen() == row["fen"]:
                    board = b2
            except ValueError:
                pass  # FEN-setup studies: history unavailable, prompt says (none)
            move = chess.Move.from_uci(row["move"])
            f.write(json.dumps({
                "prompt": chess_core.render_prompt(board, cot=True),
                "completion": chess_core.render_cot_completion(row["comment"], move),
                "best_move": row["move"],
                "fen": row["fen"],
                "ply": row["ply"],
            }) + "\n")
    os.replace(tmp, OUT_PATH)
    print(f"[3/3] wrote {len(kept):,} rows -> {OUT_PATH}")


def main() -> None:
    shards = _download_shards()
    n_candidates = build_candidates(shards)
    if os.path.exists(OUT_PATH):
        n_rows = sum(1 for line in open(OUT_PATH) if line.strip())
        if ALL_MODE or n_rows == TARGET:
            print(f"slice already built: {n_rows:,} rows in {OUT_PATH}")
        else:
            raise SystemExit(f"{OUT_PATH} exists with {n_rows:,} rows != {TARGET:,}")
    else:
        kept, graded = grade_candidates(n_candidates)
        format_rows(kept)
        n_rows = len(kept)

    # Register: Object Storage + datasets.json (git-tracked pointer).
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    params = {
        "source": "hf:Waterhorse/chess_data chessgpt_data/annotated_pgn (Apache-2.0)",
        "target_rows": TARGET,
        "all_survivors": ALL_MODE,
        "max_cp_loss": MAX_CP,
        "depth": DEPTH,
        "seed": SEED,
        "candidates": n_candidates,
        "format": "cot reason-then-move (human commentary)",
    }
    write_json_atomic(meta_path, {"rows": n_rows, "exhausted": True, "params": params})
    dataset_registry.push(DATASET_KEY, OUT_PATH, meta_path,
                          rows=n_rows, exhausted=True, params=params)
    print(f"registered dataset key: {DATASET_KEY} ({n_rows:,} rows)")


if __name__ == "__main__":
    main()
