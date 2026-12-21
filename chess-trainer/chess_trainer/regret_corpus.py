"""
regret_corpus -- stratified independent-position pool for R1-Zero v2
====================================================================

Design doc: ``docs/research/R1ZERO_V2_DESIGN.md`` section 5. The v2 campaign
trains mostly on *independent* positions with **precomputed regret labels**:
every legal move of a position carries a win% score, so a candidate's regret
is a dictionary lookup at training time instead of a Stockfish call -- and
positions are **pre-filtered by quality spread** before any sampling spend
(a position whose legal moves all score the same would only produce a
skipped GRPO group).

Position source & labels: ChessBench action-value shards are *shuffled* (one
record per (fen, move) -- per-position grouping is impossible from the
stream; established by the value-distillation lane), so we use the stream as
a **real-game FEN source** (realistic move counters/history fields) and
self-label all legal moves locally with a single Stockfish ``multipv``
search per position. That is a one-time local CPU cost at build time; the
training loop then never pays an engine call for corpus lanes.

Strata (shares from the design doc):

* ``midgame``   (50%) -- real-game positions, any phase, spreadful labels.
* ``tactics``   (20%) -- a forced win is on the board (max win% >= 0.99);
  the mate-in-1 subset is verified with python-chess alone.
* ``endgame``   (15%) -- <= 10 men on the board.
* ``defensive`` (15%) -- the side to move is losing (max win% < 0.35) in a
  developed game (fullmove >= 20): the "grind out a defence" distribution
  the completion wall lives in.

Rows are JSONL: ``{"fen", "stratum", "q": {uci: win_prob}, "depth"}``. The
built slice is mirrored to object storage through :mod:`dataset_registry`
(git-tracked pointer manifest ``datasets.json``).

Run standalone::

    R1Z2_CORPUS_ROWS=3000 PYTHONPATH=chess-trainer python -m chess_trainer.regret_corpus
"""

from __future__ import annotations

import json
import math
import os
import queue
import statistics
from concurrent.futures import ThreadPoolExecutor

import chess

from chess_trainer import stockfish_engine as sf
from chess_trainer.value_data_pipeline import stream_chessbench_records, DEFAULT_CHESSBENCH_URL

CORPUS_VERSION = "r1z2_corpus_v1"
DEFAULT_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", f"{CORPUS_VERSION}.jsonl")
)

# Supplement for the wide eval pack (task #459): the v1 shard exhausted at 913
# rows, short of the >=1000-position pack the ensemble verdict's re-open
# condition asks for. Shards are i.i.d., so a different shard is a disjoint
# extension of the same distribution.
SUPPLEMENT_VERSION = "r1z2_corpus_v2"
SUPPLEMENT_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", f"{SUPPLEMENT_VERSION}.jsonl")
)

# Labeling + pre-filter thresholds (design doc section 5).
CORPUS_DEPTH = int(os.environ.get("R1Z2_CORPUS_DEPTH", "10"))
MIN_LEGAL_MOVES = 6
MIN_Q_SPREAD = 0.08
STRATA_SHARES = {"midgame": 0.50, "tactics": 0.20, "endgame": 0.15, "defensive": 0.15}
TACTICS_MIN_Q = 0.99
DEFENSIVE_MAX_Q = 0.35
DEFENSIVE_MIN_FULLMOVE = 20
ENDGAME_MAX_PIECES = 10
FEN_STRIDE = int(os.environ.get("R1Z2_CORPUS_STRIDE", "3"))


def winprob_from_cp(cp: int) -> float:
    """Standard logistic used across the trainer: cp -> win probability."""
    return 1.0 / (1.0 + 10.0 ** (-cp / 400.0))


def cp_from_winprob(p: float) -> int:
    """Inverse logistic: win% -> centipawns (clamped away from 0/1)."""
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return int(round(400.0 * math.log10(p / (1.0 - p))))


def q_regret_cp(qmap: dict[str, float], uci: str) -> int:
    """A move's regret in centipawns from a per-move win% map (free lookup)."""
    best = max(qmap.values())
    return max(0, cp_from_winprob(best) - cp_from_winprob(qmap[uci]))


def classify_stratum(board: chess.Board, qmap: dict[str, float]) -> str | None:
    """Assign a position to its (single) stratum, or None if it fits nowhere."""
    qs = list(qmap.values())
    if len(qs) < MIN_LEGAL_MOVES or statistics.pstdev(qs) < MIN_Q_SPREAD:
        return None  # pre-filter: flat/tiny positions would be skipped groups
    top = max(qs)
    n_pieces = len(board.piece_map())
    if top >= TACTICS_MIN_Q:
        return "tactics"
    if n_pieces <= ENDGAME_MAX_PIECES:
        return "endgame"
    if top < DEFENSIVE_MAX_Q and board.fullmove_number >= DEFENSIVE_MIN_FULLMOVE:
        return "defensive"
    return "midgame"


def is_mate_in_one(board: chess.Board) -> bool:
    """python-chess-only verification for the mate subset of ``tactics``."""
    for mv in board.legal_moves:
        board.push(mv)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


class QLabeler:
    """Parallel multipv labeler: one search per position scores every legal
    move (deterministic: Threads=1, fixed depth, fresh ``game`` sentinel per
    analyse -- the reproducibility rule for reused engines)."""

    def __init__(self, workers: int | None = None, depth: int = CORPUS_DEPTH):
        self.depth = depth
        self.workers = workers or max(4, (os.cpu_count() or 4) - 1)
        self._engines: "queue.Queue" = queue.Queue()
        self._all = []
        for _ in range(self.workers):
            eng = chess.engine.SimpleEngine.popen_uci(sf.CONFIG.stockfish_path)
            eng.configure({"Threads": 1})
            self._all.append(eng)
            self._engines.put(eng)
        self._executor = ThreadPoolExecutor(max_workers=self.workers)

    def _label_one(self, board: chess.Board) -> dict[str, float]:
        eng = self._engines.get()
        try:
            scored = sf.top_moves_with_pv(
                eng, board, k=board.legal_moves.count(), depth=self.depth, pv_len=1
            )
        finally:
            self._engines.put(eng)
        return {sm.move.uci(): winprob_from_cp(sm.cp) for sm in scored}

    def label_many(self, boards: list[chess.Board]) -> list[dict[str, float]]:
        return list(self._executor.map(self._label_one, boards))

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for eng in self._all:
            eng.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _candidate_boards(url: str, skip: int = 0):
    """Stream ChessBench as a deduped real-game FEN source, keeping only
    positions that pass the free pre-screens (enough legal moves). ``skip``
    fast-forwards past candidates already consumed by a resumed build."""
    seen: set[str] = set()
    i = 0
    yielded = 0
    for fen, _move, _wp in stream_chessbench_records(url):
        i += 1
        if i % FEN_STRIDE:
            continue  # stride decorrelates neighboring stream entries
        key = fen.split(" ")[0] + fen.split(" ")[1]
        if key in seen:
            continue
        seen.add(key)
        try:
            board = chess.Board(fen)
        except ValueError:
            continue
        if board.legal_moves.count() < MIN_LEGAL_MOVES or board.is_game_over():
            continue
        yielded += 1
        if yielded <= skip:
            continue
        yield board


def build(
    target_rows: int | None = None,
    url: str = DEFAULT_CHESSBENCH_URL,
    path: str = DEFAULT_PATH,
    version: str = CORPUS_VERSION,
) -> str:
    """Stream FENs, label with multipv, stratify + pre-filter, write the
    corpus JSONL, and mirror it via dataset_registry. Idempotent."""
    from chess_trainer import dataset_registry

    target_rows = target_rows or int(os.environ.get("R1Z2_CORPUS_ROWS", "1000"))
    max_labeled = int(os.environ.get("R1Z2_CORPUS_MAX_LABELED", "20000"))
    meta_path = path + ".meta.json"
    params = {"url": url, "target_rows": target_rows, "version": version,
              "depth": CORPUS_DEPTH}

    # Any completed build (quotas may have stopped short at the labeled cap)
    # is reusable -- only .partial files are incomplete.
    if os.path.exists(path) and sum(1 for _ in open(path)) > 0:
        print(f"[regret_corpus] reusing existing {path}")
        dataset_registry.ensure_pushed(version, path, meta_path, params=params)
        return path
    # A fresh workspace pulls the mirrored slice instead of rebuilding.
    if dataset_registry.pull(version, path, meta_path):
        print(f"[regret_corpus] pulled {version} from object storage")
        return path

    want = {s: int(target_rows * share) for s, share in STRATA_SHARES.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Resumable partial build: rows land in .partial (append), progress in
    # .progress; a fresh call fast-skips the already-consumed stream prefix.
    partial, progress_path = path + ".partial", path + ".progress"
    got = {s: 0 for s in want}
    n = labeled = consumed = 0
    if os.path.exists(progress_path) and os.path.exists(partial):
        prog = json.load(open(progress_path))
        got, n, labeled, consumed = prog["got"], prog["n"], prog["labeled"], prog["consumed"]
        print(f"[regret_corpus] resuming: kept {n}, labeled {labeled}")
    budget_s = float(os.environ.get("R1Z2_CORPUS_BUDGET_S", "0")) or None
    import time
    t0 = time.time()
    gen = _candidate_boards(url, skip=consumed)
    done = False
    with open(partial, "a") as f, QLabeler() as labeler:
        while not done:
            if all(got[s] >= want[s] for s in want) or labeled >= max_labeled:
                done = True
                break
            if budget_s and time.time() - t0 > budget_s:
                break
            chunk = []
            try:
                while len(chunk) < labeler.workers * 8:
                    chunk.append(next(gen))
            except StopIteration:
                done = True
                if not chunk:
                    break
            qmaps = labeler.label_many(chunk)
            labeled += len(chunk)
            consumed += len(chunk)
            for board, qmap in zip(chunk, qmaps):
                stratum = classify_stratum(board, qmap)
                if stratum is None or got[stratum] >= want[stratum]:
                    continue
                row = {"fen": board.fen(), "stratum": stratum, "q": qmap,
                       "depth": CORPUS_DEPTH}
                if stratum == "tactics" and is_mate_in_one(board):
                    row["mate_in_one"] = True
                f.write(json.dumps(row) + "\n")
                got[stratum] += 1
                n += 1
            f.flush()
            with open(progress_path + ".tmp", "w") as pf:
                json.dump({"got": got, "n": n, "labeled": labeled, "consumed": consumed}, pf)
            os.replace(progress_path + ".tmp", progress_path)
            if labeled % 500 < labeler.workers * 8:
                print(f"[regret_corpus] labeled {labeled}, kept {n}/{target_rows} {got}")
    if not done:
        print(f"[regret_corpus] budget pause: kept {n}, labeled {labeled} (re-run to continue)")
        return ""
    os.replace(partial, path)
    for p in (progress_path,):
        if os.path.exists(p):
            os.remove(p)
    with open(meta_path, "w") as f:
        json.dump({**params, "rows": n, "labeled": labeled, "strata": got}, f, indent=2)
    print(f"[regret_corpus] built {n} rows from {labeled} labeled: {got} -> {path}")
    dataset_registry.push(version, path, meta_path, rows=n, exhausted=True,
                          params=params)
    return path


def build_supplement(target_rows: int | None = None) -> str:
    """Build (or pull) the v2 supplement slice from the *next* ChessBench
    shard -- same strata philosophy, disjoint stream. Returns "" while a
    budget-paused build is incomplete (re-run to continue)."""
    target_rows = target_rows or int(os.environ.get("R1Z2_CORPUS_V2_ROWS", "400"))
    url = DEFAULT_CHESSBENCH_URL.replace("00000-of-", "00001-of-")
    return build(target_rows=target_rows, url=url, path=SUPPLEMENT_PATH,
                 version=SUPPLEMENT_VERSION)


def load(path: str = DEFAULT_PATH) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    if os.environ.get("R1Z2_CORPUS_SUPPLEMENT") == "1":
        build_supplement()
    else:
        build()
