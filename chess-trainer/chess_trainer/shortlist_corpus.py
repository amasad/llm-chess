"""
shortlist_corpus -- top-K candidate-pick corpus + frozen pack (task #187)
=========================================================================

Design doc: ``docs/research/SHORTLIST_PICK_DESIGN.md`` section 5. The
shortlist-pick campaign trains on *independent* positions where a Stockfish
``multipv=K`` search has shortlisted the top-K candidates, each carrying its
mover-view centipawn label. A pick's reward is then a dictionary lookup at
training time -- **zero engine calls during RL** -- and positions are
pre-filtered so the shortlist has real reward spread *by construction* (the
saturation failure that killed the old full-enumeration pick lane is
filtered out before any sampling spend).

Pre-filter (pre-registered): keep a position iff, within its shortlist,

* ``max regret among candidates >= 60cp`` (a wrong pick costs something
  real: > flat zone + depth noise), and
* not all candidates sit inside the 20cp flat zone.

Strata: ``midgame`` 60% / ``endgame`` 20% (<=10 men) / ``tactics`` 20%
(best candidate is mate-sized or >= +800cp). The defensive stratum is
dropped -- it existed for the completion wall, which the harness removes.

Rows are JSONL: ``{"fen", "stratum", "cands": {uci: cp}, "depth"}``. The
build writes TWO slices from one deterministic pass -- every 8th kept row
goes to the frozen eval pack until it holds ``PACK_ROWS`` -- and mirrors
both through :mod:`dataset_registry` (git-tracked ``datasets.json``):

* ``slp_corpus_v1``   -- training rows (target ``SLP_CORPUS_ROWS``, 1500)
* ``slp_evalpack_v1`` -- held-out frozen pack (200 rows), disjoint by
  construction.

Run standalone::

    PYTHONPATH=chess-trainer python -m chess_trainer.shortlist_corpus
"""

from __future__ import annotations

import json
import os
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import chess

from chess_trainer.config import CONFIG
from chess_trainer import stockfish_engine as sf
from chess_trainer.regret_corpus import _candidate_boards
from chess_trainer.value_data_pipeline import DEFAULT_CHESSBENCH_URL

CORPUS_VERSION = "slp_corpus_v1"
PACK_VERSION = "slp_evalpack_v1"
_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
DEFAULT_PATH = os.path.join(_ART, f"{CORPUS_VERSION}.jsonl")
DEFAULT_PACK_PATH = os.path.join(_ART, f"{PACK_VERSION}.jsonl")

# Pre-registered thresholds (design doc section 5).
MIN_CANDIDATES = 2
MIN_MAX_REGRET_CP = 60
FLAT_ZONE_CP = 20            # == rl_regret_flat_cp
TACTICS_MIN_CP = 800
ENDGAME_MAX_PIECES = 10
STRATA_SHARES = {"midgame": 0.60, "endgame": 0.20, "tactics": 0.20}
PACK_ROWS = int(os.environ.get("SLP_PACK_ROWS", "200"))
PACK_EVERY = 8               # every 8th kept row -> pack, until PACK_ROWS


def shortlist_regrets(cands: dict[str, int]) -> dict[str, int]:
    """Each candidate's regret (cp) versus the best candidate."""
    best = max(cands.values())
    return {u: max(0, best - cp) for u, cp in cands.items()}


def passes_spread_filter(cands: dict[str, int]) -> bool:
    """The pre-registered saturation defense: real spread by construction."""
    if len(cands) < MIN_CANDIDATES:
        return False
    regrets = shortlist_regrets(cands)
    if max(regrets.values()) < MIN_MAX_REGRET_CP:
        return False
    if all(r <= FLAT_ZONE_CP for r in regrets.values()):
        return False  # unreachable given the max-regret gate, kept explicit
    return True


def classify_stratum(board: chess.Board, cands: dict[str, int]) -> str:
    if max(cands.values()) >= TACTICS_MIN_CP:
        return "tactics"
    if len(board.piece_map()) <= ENDGAME_MAX_PIECES:
        return "endgame"
    return "midgame"


class ShortlistLabeler:
    """Parallel multipv-K labeler (Threads=1, fixed depth, fresh ``game``
    sentinel per analyse -- the reproducibility rule for reused engines)."""

    def __init__(self, workers: int | None = None, k: int | None = None,
                 depth: int | None = None):
        self.k = k or CONFIG.shortlist_k
        self.depth = depth or CONFIG.shortlist_depth
        self.workers = workers or max(4, (os.cpu_count() or 4) - 1)
        self._engines: "queue.Queue" = queue.Queue()
        self._all = []
        for _ in range(self.workers):
            eng = chess.engine.SimpleEngine.popen_uci(sf.CONFIG.stockfish_path)
            eng.configure({"Threads": 1})
            self._all.append(eng)
            self._engines.put(eng)
        self._executor = ThreadPoolExecutor(max_workers=self.workers)

    def _label_one(self, board: chess.Board) -> dict[str, int]:
        eng = self._engines.get()
        try:
            scored = sf.top_moves_with_pv(eng, board, k=self.k, depth=self.depth,
                                          pv_len=1)
        finally:
            self._engines.put(eng)
        return {sm.move.uci(): sm.cp for sm in scored}

    def label_many(self, boards: list[chess.Board]) -> list[dict[str, int]]:
        return list(self._executor.map(self._label_one, boards))

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for eng in self._all:
            eng.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build(
    target_rows: int | None = None,
    url: str = DEFAULT_CHESSBENCH_URL,
    path: str = DEFAULT_PATH,
    pack_path: str = DEFAULT_PACK_PATH,
) -> tuple[str, str]:
    """Stream FENs, shortlist-label, pre-filter, split train/pack, mirror.
    Idempotent; resumable via ``.partial`` + ``.progress``."""
    from chess_trainer import dataset_registry

    target_rows = target_rows or int(os.environ.get("SLP_CORPUS_ROWS", "1500"))
    k, depth = CONFIG.shortlist_k, CONFIG.shortlist_depth
    params = {"url": url, "target_rows": target_rows, "pack_rows": PACK_ROWS,
              "version": CORPUS_VERSION, "k": k, "depth": depth,
              "min_max_regret_cp": MIN_MAX_REGRET_CP}
    meta, pack_meta = path + ".meta.json", pack_path + ".meta.json"

    def _rows(p: str) -> int:
        return sum(1 for _ in open(p)) if os.path.exists(p) else 0

    if _rows(path) > 0 and _rows(pack_path) > 0:
        print(f"[shortlist_corpus] reusing existing {path} / {pack_path}")
        dataset_registry.ensure_pushed(CORPUS_VERSION, path, meta, params=params)
        dataset_registry.ensure_pushed(PACK_VERSION, pack_path, pack_meta,
                                       params=params)
        return path, pack_path
    if dataset_registry.pull(CORPUS_VERSION, path, meta) and \
            dataset_registry.pull(PACK_VERSION, pack_path, pack_meta):
        print("[shortlist_corpus] pulled corpus + pack from object storage")
        return path, pack_path

    total = target_rows + PACK_ROWS
    want = {s: int(total * share) for s, share in STRATA_SHARES.items()}
    max_labeled = int(os.environ.get("SLP_CORPUS_MAX_LABELED", "40000"))
    budget_s = float(os.environ.get("SLP_CORPUS_BUDGET_S", "0")) or None
    os.makedirs(_ART, exist_ok=True)
    partial, progress_path = path + ".partial", path + ".progress"
    got = {s: 0 for s in want}
    n = labeled = consumed = pack_n = 0
    if os.path.exists(progress_path) and os.path.exists(partial):
        prog = json.load(open(progress_path))
        got, n, labeled, consumed, pack_n = (prog["got"], prog["n"], prog["labeled"],
                                             prog["consumed"], prog["pack_n"])
        print(f"[shortlist_corpus] resuming: kept {n}, labeled {labeled}")
    t0 = time.time()
    gen = _candidate_boards(url, skip=consumed)
    done = False
    with open(partial, "a") as f, ShortlistLabeler(k=k, depth=depth) as labeler:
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
            cands_list = labeler.label_many(chunk)
            labeled += len(chunk)
            consumed += len(chunk)
            for board, cands in zip(chunk, cands_list):
                if not passes_spread_filter(cands):
                    continue
                stratum = classify_stratum(board, cands)
                if got[stratum] >= want[stratum]:
                    continue
                split = "pack" if (n % PACK_EVERY == 0 and pack_n < PACK_ROWS) \
                    else "train"
                if split == "pack":
                    pack_n += 1
                row = {"fen": board.fen(), "stratum": stratum, "cands": cands,
                       "depth": depth, "split": split}
                f.write(json.dumps(row) + "\n")
                got[stratum] += 1
                n += 1
            f.flush()
            with open(progress_path + ".tmp", "w") as pf:
                json.dump({"got": got, "n": n, "labeled": labeled,
                           "consumed": consumed, "pack_n": pack_n}, pf)
            os.replace(progress_path + ".tmp", progress_path)
            if labeled % 500 < labeler.workers * 8:
                print(f"[shortlist_corpus] labeled {labeled}, kept {n}/{total} "
                      f"{got} (pack {pack_n})")
    if not done:
        print(f"[shortlist_corpus] budget pause: kept {n}, labeled {labeled} "
              "(re-run to continue)")
        return "", ""

    # Split the partial into the two final slices (deterministic).
    train_rows, pack_rows = [], []
    for line in open(partial):
        row = json.loads(line)
        (pack_rows if row.pop("split") == "pack" else train_rows).append(row)
    with open(path + ".tmp", "w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)
    with open(pack_path + ".tmp", "w") as f:
        for r in pack_rows:
            f.write(json.dumps(r) + "\n")
    os.replace(pack_path + ".tmp", pack_path)
    os.remove(partial)
    if os.path.exists(progress_path):
        os.remove(progress_path)
    build_reject_rate = 1.0 - n / max(1, labeled)
    for p, m, rows_n in ((path, meta, len(train_rows)), (pack_path, pack_meta, len(pack_rows))):
        with open(m, "w") as f:
            json.dump({**params, "rows": rows_n, "labeled": labeled,
                       "strata": got, "build_reject_rate": round(build_reject_rate, 4)},
                      f, indent=2)
    print(f"[shortlist_corpus] built {len(train_rows)} train + {len(pack_rows)} pack "
          f"rows from {labeled} labeled (reject {build_reject_rate:.0%}) {got}")
    dataset_registry.push(CORPUS_VERSION, path, meta, rows=len(train_rows),
                          exhausted=True, params=params)
    dataset_registry.push(PACK_VERSION, pack_path, pack_meta, rows=len(pack_rows),
                          exhausted=True, params=params)
    return path, pack_path


def load(path: str = DEFAULT_PATH) -> list[dict]:
    return [json.loads(l) for l in open(path)]


if __name__ == "__main__":
    build()
