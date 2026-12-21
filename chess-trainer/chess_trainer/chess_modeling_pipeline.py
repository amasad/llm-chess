"""
chess_modeling_pipeline -- the ChessGPT "chess modeling" subset (task #492)
===========================================================================

Legality is the documented wall (unassisted greedy completion 0%), and every
indirect lane has closed: cp-loss RL, legal-action RL, dense traces,
perception-in-the-prompt, raw data scale. The ChessGPT paper (arXiv:2306.09200
section 3.1) describes a subset we already host but never mined --
``chessgpt_data/chess_modeling``: 1.9M *synthetic* samples generated with
python-chess (PGN->FEN, UCI->FEN, legal-move prediction, board drawing, move
format conversion), from a Lichess month disjoint from their main dump.
``rawtext_pipeline`` skipped it deliberately (it is not prose). This module
mines it as *task data*: training-side only, zero serving cost, aimed at the
state-tracking weakness the paper measures in baseline LLMs (<10%).

Measured task mix (all 8 shards, 1,901,546 rows -- the paper's "etc." made
this worth measuring rather than assuming):

    293,146  15.4%  Generate FEN given PGN
    286,832  15.1%  Generate FEN given UCI-format move list
    148,308   7.8%  Generate all legal moves in UCI format given the board PGN
    148,301   7.8%  Generate all legal moves in SAN format given the board PGN
    147,654   7.8%  Generate SAN move given UCI-format move and FEN
    147,649   7.8%  Generate UCI move given SAN-format move and FEN
    147,629   7.8%  Generate next FEN given FEN and SAN format move
    147,589   7.8%  Generate next FEN given FEN and UCI format move
    146,980   7.7%  Draw chess board given FEN
    143,764   7.6%  Generate all legal moves in SAN format given the board FEN
    143,694   7.6%  Generate all legal moves given a board FEN   (UCI output)

Why rows are REGENERATED, not sliced verbatim
---------------------------------------------
The corpus wraps every sample in one of many paraphrased English templates
("The derived move is X." / "The answer is X." / "The obtained move is X."),
and some templates mislabel their own fields (rows whose text says "a move in
SAN format g3c7" -- that is a UCI string). Splitting prompt from answer by
template regex would be fragile and would train on the corpus's template
noise. Instead the parser extracts the *structured fields* (FEN, moves, PGN),
recomputes the answer with python-chess, and **verifies the stated answer in
the row's text matches the recomputed one** -- rows that fail verification are
counted and dropped, never guessed at. What we keep from the corpus is exactly
what it contributes: the position/task distribution from a Lichess month
disjoint from anything we train on. The emitted rows use one terse canonical
prompt per task type in this project's plain prompt->completion shape
(completion-only loss, like every SFT row here).

These rows are NOT a serving interface. Like raw-overflow rows they must
never widen ``SFT_MODES`` -- the engine is never prompted with these tasks in
play; they exist to make the model *compute* the board.

Outputs (dataset registry keys):

* ``chess_modeling_v1``          -- the training slice (default 120k rows,
                                    corpus-proportional task mix).
* ``chess_modeling_holdout_v1``  -- the held-out diagnostic (default 150 rows
                                    per task type), FEN-disjoint from the
                                    training slice by construction (disjoint
                                    hash ranges of ``pipeline_key`` plus an
                                    explicit final-FEN dedup check).

Inventory + parse/verify funnel land in ``artifacts/chess_modeling/inventory.json``.

Run (idempotent; pulls from the registry when already built)::

    PYTHONPATH=chess-trainer python -m chess_trainer.chess_modeling_pipeline

Env:
  CHESS_MODELING_TRAIN_ROWS   120000   training slice size
  CHESS_MODELING_HOLDOUT_PER  150      holdout rows per task type
  CHESS_MODELING_WORKERS      0        parse workers (0 = os.cpu_count())
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter

import chess
import chess.pgn  # noqa: F401  (kept: contract that python-chess is present)

from chess_trainer import dataset_registry

ART = "chess-trainer/artifacts"
SHARD_DIR = f"{ART}/chess_modeling"
SHARD_URL = ("https://huggingface.co/datasets/Waterhorse/chess_data/resolve/"
             "main/chessgpt_data/chess_modeling/"
             "chess_modeling-data.jsonl-%05d-of-00008")
N_SHARDS = 8

TRAIN_KEY = "chess_modeling_v1"
HOLDOUT_KEY = "chess_modeling_holdout_v1"
TRAIN_PATH = f"{ART}/{TRAIN_KEY}.jsonl"
HOLDOUT_PATH = f"{ART}/{HOLDOUT_KEY}.jsonl"
INVENTORY_PATH = f"{SHARD_DIR}/inventory.json"

TRAIN_ROWS = int(os.environ.get("CHESS_MODELING_TRAIN_ROWS", "120000"))
HOLDOUT_PER_TYPE = int(os.environ.get("CHESS_MODELING_HOLDOUT_PER", "150"))

# Short stable ids for the corpus's 11 measured task descriptions.
TASKS = {
    "Generate FEN given PGN": "pgn2fen",
    "Generate FEN given UCI-format move list": "ucilist2fen",
    "Generate all legal moves in UCI format given the board PGN": "legal_uci_pgn",
    "Generate all legal moves in SAN format given the board PGN": "legal_san_pgn",
    "Generate SAN move given UCI-format move and FEN": "uci2san",
    "Generate UCI move given SAN-format move and FEN": "san2uci",
    "Generate next FEN given FEN and SAN format move": "nextfen_san",
    "Generate next FEN given FEN and UCI format move": "nextfen_uci",
    "Draw chess board given FEN": "board_draw",
    "Generate all legal moves in SAN format given the board FEN": "legal_san_fen",
    "Generate all legal moves given a board FEN": "legal_uci_fen",
}
# The diagnostic groups tasks by what competence they measure.
STATE_TRACKING = ("pgn2fen", "ucilist2fen", "nextfen_san", "nextfen_uci",
                  "board_draw")
LEGAL_SET = ("legal_uci_pgn", "legal_san_pgn", "legal_san_fen", "legal_uci_fen")
CONVERSION = ("uci2san", "san2uci")

_FEN_RE = re.compile(
    r"([1-8pnbrqkPNBRQK]+(?:/[1-8pnbrqkPNBRQK]+){7}\s+[wb]\s+"
    r"(?:[KQkqA-Ha-h]+|-)\s+(?:[a-h][36]|-)\s+\d+\s+\d+)")
_UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][nbrqNBRQ]?)\b")
_SAN_TOKEN_RE = re.compile(
    r"\b(O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?"
    r"|[a-h][1-8][+#]?)\b")


# --------------------------------------------------------------------------- #
# Canonical prompts (one terse template per task; completion-only loss)
# --------------------------------------------------------------------------- #
def _row(task: str, prompt: str, answer: str, final_fen: str) -> dict:
    return {"prompt": prompt, "completion": f" {answer}\n",
            "task": task, "final_fen": final_fen}


def _prompt_fen(task_line: str, fen: str, cue: str) -> str:
    return f"Position (FEN): {fen}\n{task_line}\n{cue}:"


# --------------------------------------------------------------------------- #
# Parsing: extract fields, recompute the answer, verify against the text
# --------------------------------------------------------------------------- #
def _fens(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", m) for m in _FEN_RE.findall(text)]


_PAIR_RE = re.compile(r"\b\d+\.\s+(\S+)(?:\s+(\S+))?")


def _replay_san(movetext: str) -> chess.Board | None:
    """Replay a numbered PGN movetext from the standard start.

    Only tokens anchored to a move number ("12. e4 e5") are replayed --
    python-chess's ``parse_san`` also accepts UCI strings, so a naive
    token-by-token replay happily consumes the *answer* move list of the
    legal-moves-from-PGN tasks and desyncs. The answer sentences carry no move
    numbers, so anchoring excludes them; replay stops cleanly at the first
    anchored token that is not a legal move (prose after the game).
    """
    board = chess.Board()
    played = 0
    for white, black in _PAIR_RE.findall(movetext):
        for tok in (white, black):
            if not tok:
                continue
            try:
                board.push_san(tok.strip(".,"))
                played += 1
            except ValueError:
                return board if played >= 2 else None
    return board if played >= 2 else None


def _replay_uci(tokens: list[str]) -> chess.Board | None:
    board = chess.Board()
    played = 0
    for tok in tokens:
        try:
            mv = chess.Move.from_uci(tok.lower())
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
        played += 1
    return board if played >= 2 else None


def _movetext(text: str) -> str | None:
    i = text.find("1.")
    return text[i:] if i >= 0 else None


def _legal_answer(board: chess.Board, fmt: str) -> str:
    if fmt == "uci":
        return " ".join(m.uci() for m in board.legal_moves)
    return " ".join(board.san(m) for m in board.legal_moves)


def parse_row(obj: dict) -> tuple[str, dict] | tuple[str, str]:
    """Return ``(task_id, row)`` or ``(task_id, reason)`` on a drop."""
    desc = (obj.get("metadata") or {}).get("description", "")
    task = TASKS.get(desc)
    text = obj.get("text", "")
    if task is None:
        return ("?", "unknown_task")
    try:
        return _parse_task(task, text)
    except Exception:
        return (task, "parse_error")


def _parse_task(task: str, text: str) -> tuple[str, dict] | tuple[str, str]:
    fens = _fens(text)

    if task in ("uci2san", "san2uci"):
        if not fens:
            return (task, "no_fen")
        board = chess.Board(fens[0])
        after = text[text.find(fens[0]) + len(fens[0]):]
        ucis = [u for u in _UCI_RE.findall(after)]
        mv = None
        for u in ucis:
            try:
                cand = chess.Move.from_uci(u.lower())
            except ValueError:
                continue
            if cand in board.legal_moves:
                mv = cand
                break
        if mv is None:
            return (task, "no_legal_move_token")
        san = board.san(mv)
        if task == "uci2san":
            if san not in text:
                return (task, "answer_mismatch")
            return (task, _row(task, _prompt_fen(
                f"Convert the UCI move {mv.uci()} to SAN.", board.fen(), "SAN"),
                san, board.fen()))
        # san2uci: the SAN we computed is the given side; the UCI is the answer.
        return (task, _row(task, _prompt_fen(
            f"Convert the SAN move {san} to UCI.", board.fen(), "UCI"),
            mv.uci(), board.fen()))

    if task in ("nextfen_uci", "nextfen_san"):
        if len(fens) < 2:
            return (task, "missing_fen_pair")
        board = chess.Board(fens[0])
        answer_fen = fens[1]
        mv = None
        if task == "nextfen_uci":
            after = text[text.find(fens[0]) + len(fens[0]):]
            for u in _UCI_RE.findall(after):
                try:
                    cand = chess.Move.from_uci(u.lower())
                except ValueError:
                    continue
                if cand in board.legal_moves:
                    mv = cand
                    break
        else:
            for cand in board.legal_moves:
                b2 = board.copy(stack=False)
                b2.push(cand)
                if b2.fen() == answer_fen:
                    mv = cand
                    break
        if mv is None:
            return (task, "no_legal_move_token")
        b2 = board.copy(stack=False)
        b2.push(mv)
        if b2.fen() != answer_fen:
            return (task, "answer_mismatch")
        move_str = mv.uci() if task == "nextfen_uci" else board.san(mv)
        kind = "UCI" if task == "nextfen_uci" else "SAN"
        return (task, _row(task, _prompt_fen(
            f"Apply the {kind} move {move_str}. Give the resulting FEN.",
            board.fen(), "FEN"), b2.fen(), b2.fen()))

    if task == "pgn2fen":
        mt = _movetext(text)
        if not mt:
            return (task, "no_movetext")
        board = _replay_san(mt)
        if board is None:
            return (task, "replay_failed")
        if not fens or board.fen() != fens[-1]:
            return (task, "answer_mismatch")
        moves = " ".join(
            chess.Board().variation_san(board.move_stack).split())
        return (task, _row(
            task,
            f"Game (PGN): {moves}\nGive the FEN after the last move.\nFEN:",
            board.fen(), board.fen()))

    if task == "ucilist2fen":
        if not fens:
            return (task, "no_fen")
        head = text[:text.find(fens[-1])]
        tokens = _UCI_RE.findall(head)
        board = _replay_uci(tokens)
        if board is None:
            return (task, "replay_failed")
        if board.fen() != fens[-1]:
            return (task, "answer_mismatch")
        moves = " ".join(m.uci() for m in board.move_stack)
        return (task, _row(
            task,
            f"Game (UCI moves): {moves}\nGive the FEN after the last move.\nFEN:",
            board.fen(), board.fen()))

    if task in ("legal_san_fen", "legal_uci_fen"):
        if not fens:
            return (task, "no_fen")
        board = chess.Board(fens[0])
        fmt = "san" if task == "legal_san_fen" else "uci"
        answer = _legal_answer(board, fmt)
        if not answer:
            return (task, "empty_answer")
        # Verify against the stated set (order-insensitive), requiring most of
        # the recomputed set to appear in the text after the FEN.
        tail = text[text.find(fens[0]) + len(fens[0]):]
        stated = set(_UCI_RE.findall(tail) if fmt == "uci"
                     else _SAN_TOKEN_RE.findall(tail))
        ans_set = set(answer.split())
        if stated and len(ans_set & stated) < 0.9 * len(ans_set):
            return (task, "answer_mismatch")
        kind = "SAN" if fmt == "san" else "UCI"
        return (task, _row(task, _prompt_fen(
            f"List all legal moves in {kind}.", board.fen(), "Legal moves"),
            answer, board.fen()))

    if task in ("legal_san_pgn", "legal_uci_pgn"):
        mt = _movetext(text)
        if not mt:
            return (task, "no_movetext")
        board = _replay_san(mt)
        if board is None:
            return (task, "replay_failed")
        fmt = "san" if task == "legal_san_pgn" else "uci"
        stated = set(_UCI_RE.findall(text) if fmt == "uci"
                     else _SAN_TOKEN_RE.findall(text))

        def _match(b: chess.Board) -> str | None:
            ans = _legal_answer(b, fmt)
            s = set(ans.split())
            if ans and stated and len(s & stated) >= 0.9 * len(s):
                return ans
            return None

        # The corpus's stated answer is usually for the position ONE PLY
        # BEFORE the end of the question's movetext (their generator appends
        # one extra move). The answer set is verifiable, so accept whichever
        # of {final, final-minus-one} matches and truncate the prompt's PGN
        # to that position.
        answer = _match(board)
        if answer is None and board.move_stack:
            board.pop()
            answer = _match(board)
        if answer is None:
            return (task, "answer_mismatch")
        moves = " ".join(chess.Board().variation_san(board.move_stack).split())
        kind = "SAN" if fmt == "san" else "UCI"
        return (task, _row(
            task,
            f"Game (PGN): {moves}\nList all legal moves in {kind} for the "
            f"position after the last move.\nLegal moves:",
            answer, board.fen()))

    if task == "board_draw":
        if not fens:
            return (task, "no_fen")
        board = chess.Board(fens[0])
        answer = str(board)
        return (task, {
            "prompt": (f"Position (FEN): {board.fen()}\nDraw the board as "
                       "text, ranks 8 to 1, '.' for empty squares.\nBoard:\n"),
            "completion": answer + "\n",
            "task": task, "final_fen": board.fen()})

    return (task, "unhandled")


# --------------------------------------------------------------------------- #
# Selection: deterministic hash split (holdout range disjoint from training)
# --------------------------------------------------------------------------- #
def _bucket(pipeline_key: str) -> int:
    return int(hashlib.sha256(pipeline_key.encode()).hexdigest()[:8], 16) % 1000


def _iter_shards():
    for i in range(N_SHARDS):
        path = f"{SHARD_DIR}/shard{i}.jsonl"
        if not os.path.exists(path):
            raise SystemExit(
                f"missing shard {path}; download with:\n"
                f"  curl -sL -o {path} '{SHARD_URL % i}'")
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _parse_worker(args):
    return parse_row(args)


def build(train_rows: int = TRAIN_ROWS,
          holdout_per_type: int = HOLDOUT_PER_TYPE) -> dict:
    """Parse/verify a sampled subset and write the train slice + holdout."""
    import multiprocessing as mp

    inventory: Counter = Counter()
    drops: Counter = Counter()
    kept_train: dict[str, list[dict]] = {t: [] for t in TASKS.values()}
    kept_hold: dict[str, list[dict]] = {t: [] for t in TASKS.values()}

    # How many parsed rows per type the train slice needs (proportional mix).
    # First pass cheap inventory of descriptions only.
    per_type_total: Counter = Counter()
    rows_meta = []
    for obj in _iter_shards():
        desc = (obj.get("metadata") or {}).get("description", "")
        t = TASKS.get(desc, "?")
        per_type_total[t] += 1
        rows_meta.append(None)  # placeholder to keep memory flat
    total = sum(per_type_total.values())
    del rows_meta
    want_train = {t: int(round(train_rows * n / total)) + 1
                  for t, n in per_type_total.items() if t != "?"}
    # Parse ~25% headroom over the want to cover drops.
    parse_budget = {t: int(want_train[t] * 1.25) + 2 * holdout_per_type
                    for t in want_train}
    # bucket < HOLD_BUCKETS -> holdout candidates; else training candidates.
    HOLD_BUCKETS = 10

    todo = []
    seen_budget: Counter = Counter()
    for obj in _iter_shards():
        desc = (obj.get("metadata") or {}).get("description", "")
        t = TASKS.get(desc)
        if t is None:
            continue
        inventory[t] += 1
        if seen_budget[t] >= parse_budget[t]:
            continue
        b = _bucket(obj.get("pipeline_key", ""))
        hold = b < HOLD_BUCKETS
        if hold and len(kept_hold[t]) is not None and \
                seen_budget[f"h:{t}"] >= 3 * holdout_per_type:
            continue
        seen_budget[t] += 1
        if hold:
            seen_budget[f"h:{t}"] += 1
        todo.append((hold, obj))

    workers = int(os.environ.get("CHESS_MODELING_WORKERS", "0")) or os.cpu_count()
    with mp.Pool(workers) as pool:
        results = pool.map(_parse_worker, [o for _, o in todo], chunksize=256)

    hold_fens: set[str] = set()
    for (hold, _), (task, res) in zip(todo, results):
        if isinstance(res, str):
            drops[f"{task}:{res}"] += 1
            continue
        if hold:
            if len(kept_hold[task]) < holdout_per_type:
                kept_hold[task].append(res)
                hold_fens.add(res["final_fen"])
        else:
            kept_train[task].append(res)

    # Explicit disjointness: drop any training row sharing a holdout final FEN.
    fen_dropped = 0
    train_out: list[dict] = []
    for t, want in want_train.items():
        pool_rows = [r for r in kept_train[t] if r["final_fen"] not in hold_fens]
        fen_dropped += len(kept_train[t]) - len(pool_rows)
        train_out.extend(pool_rows[:want])
    hold_out = [r for t in TASKS.values() for r in kept_hold[t]]

    import random
    random.Random(492).shuffle(train_out)

    for path, rows in ((TRAIN_PATH, train_out), (HOLDOUT_PATH, hold_out)):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(
                    {k: r[k] for k in ("prompt", "completion", "task")},
                    allow_nan=False) + "\n")
        os.replace(tmp, path)

    report = {
        "corpus_rows_total": total,
        "task_mix": {t: per_type_total[t] for t in TASKS.values()},
        "train_rows": len(train_out),
        "train_mix": dict(Counter(r["task"] for r in train_out)),
        "holdout_rows": len(hold_out),
        "holdout_per_type": holdout_per_type,
        "drops": dict(drops),
        "fen_disjoint_dropped": fen_dropped,
        "source": "Waterhorse/chess_data chessgpt_data/chess_modeling (8 shards)",
        "provenance": ("synthetic python-chess tasks from a Lichess month "
                       "disjoint from the ChessGPT main dump (paper 3.1); "
                       "answers recomputed+verified locally, canonical prompts"),
    }
    tmp = INVENTORY_PATH + ".tmp"
    os.makedirs(SHARD_DIR, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, INVENTORY_PATH)

    for key, path, rows in ((TRAIN_KEY, TRAIN_PATH, len(train_out)),
                            (HOLDOUT_KEY, HOLDOUT_PATH, len(hold_out))):
        meta = path.replace(".jsonl", ".meta.json")
        with open(meta, "w") as f:
            json.dump({"rows": rows, "params": report}, f, indent=2)
        dataset_registry.push(key, path, meta, rows=rows, exhausted=False,
                              params=report)
    return report


def ensure_slices() -> tuple[int, int]:
    """Pull both slices from the registry, or build them; returns row counts."""
    for key, path in ((TRAIN_KEY, TRAIN_PATH), (HOLDOUT_KEY, HOLDOUT_PATH)):
        if not os.path.exists(path):
            dataset_registry.pull(key, path, path.replace(".jsonl", ".meta.json"))
    if not (os.path.exists(TRAIN_PATH) and os.path.exists(HOLDOUT_PATH)):
        build()
    def _n(p):
        with open(p) as f:
            return sum(1 for ln in f if ln.strip())
    return _n(TRAIN_PATH), _n(HOLDOUT_PATH)


def main() -> None:
    tr, ho = ensure_slices()
    print(f"train slice {TRAIN_KEY}: {tr:,} rows -> {TRAIN_PATH}")
    print(f"holdout {HOLDOUT_KEY}: {ho:,} rows -> {HOLDOUT_PATH}")
    if os.path.exists(INVENTORY_PATH):
        with open(INVENTORY_PATH) as f:
            rep = json.load(f)
        print(json.dumps({k: rep[k] for k in
                          ("corpus_rows_total", "task_mix", "train_mix",
                           "drops", "fen_disjoint_dropped")}, indent=2))


if __name__ == "__main__":
    main()
