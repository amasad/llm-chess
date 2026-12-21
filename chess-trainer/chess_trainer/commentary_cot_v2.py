"""
commentary_cot_v2 -- grow the human-commentary CoT slice with a new free source
===============================================================================

Task #301. The ChessGPT annotated-PGN corpus is fully consumed (203k candidates
-> 100,927 survivors in ``commentary_cot_cp15_all``) and the blend is proven at
production scale. This module harvests a NEW free, license-compatible source
through the exact same gates and merges the survivors into a v2 slice:

* Source: HuggingFace ``Icannos/chess_studies`` (CC0-1.0) -- annotated chess
  studies/games scraped from top Lichess studies plus other public archives,
  two CSV files with a ``text`` column holding one annotated PGN per row.
* Gates: identical to ``commentary_cot_pipeline`` (imported, not copied) --
  position-referencing comment filter, NAG gate, Stockfish
  ``cp_loss <= COMMENTARY_MAX_CP_LOSS`` at ``COMMENTARY_DEPTH``, FEN dedup.
* Dedup is also applied AGAINST the base slice: only positions the ChessGPT
  harvest didn't already cover become new candidates (the ChessGPT corpus was
  itself partly sourced from Lichess studies, so overlap is expected).

Output: ``commentary_cot_cp{MAX_CP}_v2`` = every row of the registered base
slice ``commentary_cot_cp{MAX_CP}_all`` + the new-source survivors, plus a
deterministic seed-0 12,273-row subsample
``commentary_cot_cp{MAX_CP}_v2_sub12273_seed0`` for the fixed-budget A/B
(matches the s12273 geometry every prior CoT arm used). Both are pushed to the
dataset registry (Object Storage + git-tracked datasets.json pointer).

Restart-proof: grading appends to an append-only graded log (fen + cp_loss),
so a workflow reboot resumes instead of redoing Stockfish work.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.commentary_cot_v2

Env: same knobs as commentary_cot_pipeline (COMMENTARY_MAX_CP_LOSS,
COMMENTARY_DEPTH, COMMENTARY_PROCS, COMMENTARY_SEED); plus
COMMENTARY_V2_SUB_ROWS (default 12273, 0 = skip the subsample).
"""

from __future__ import annotations

import csv
import io
import json
import multiprocessing as mp
import os
import random
import urllib.request

import chess
import chess.pgn

from chess_trainer import chess_core
from chess_trainer import commentary_cot_pipeline as base
from chess_trainer import dataset_registry
from chess_trainer.pointer_file import write_json_atomic

ART = "chess-trainer/artifacts"
SRC_DIR = f"{ART}/annotated_pgn_studies"
SRC_FILES = {
    "lichess_studies": "https://huggingface.co/datasets/Icannos/chess_studies/"
                       "resolve/main/lichess_studies.csv",
    "others": "https://huggingface.co/datasets/Icannos/chess_studies/"
              "resolve/main/others.csv",
}
SOURCE_NOTE = "hf:Icannos/chess_studies (CC0-1.0; lichess studies + smartbridge archive)"

CANDIDATES_PATH = f"{ART}/commentary_cot_candidates_studies.jsonl"
GRADED_LOG = f"{ART}/commentary_cot_graded_studies.jsonl"
# Mirror the append-only graded log to object storage like every other lane,
# so a task merge can't wipe the verdicts and the merge's prior-graded union
# (commentary_cot_merge.prior_graded) can consult the rejects.
GRADED_LOG_NAME = "commentary_cot_graded_studies.jsonl"
GRADED_PUSH_EVERY = int(os.environ.get("COMMENTARY_GRADED_PUSH_EVERY", "2000"))

MAX_CP = base.MAX_CP
BASE_KEY = f"commentary_cot_cp{MAX_CP}_all"
BASE_PATH = f"{ART}/commentary_cot_slice_all.jsonl"
OUT_PATH = f"{ART}/commentary_cot_slice_v2.jsonl"
OUT_KEY = f"commentary_cot_cp{MAX_CP}_v2"
SUB_ROWS = int(os.environ.get("COMMENTARY_V2_SUB_ROWS", "12273"))
SUB_PATH = f"{ART}/commentary_cot_slice_v2_sub.jsonl"
SUB_KEY = f"{OUT_KEY}_sub{SUB_ROWS}_seed0"


def _count_rows(path: str) -> int:
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def _download_sources() -> dict[str, str]:
    os.makedirs(SRC_DIR, exist_ok=True)
    paths = {}
    for name, url in SRC_FILES.items():
        path = os.path.join(SRC_DIR, f"{name}.csv")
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
        print(f"  source ready: {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        paths[name] = path
    return paths


def _pull_base() -> list[dict]:
    """Pull the proven base slice; hard-fail if unavailable (never rebuild blind)."""
    meta = BASE_PATH.replace(".jsonl", ".meta.json")
    if not os.path.exists(BASE_PATH):
        dataset_registry.pull(BASE_KEY, BASE_PATH, meta)
    if not os.path.exists(BASE_PATH):
        raise SystemExit(
            f"Base slice {BASE_KEY!r} not found locally or in the dataset "
            "registry; refusing to build v2 without the proven base."
        )
    rows = []
    with open(BASE_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"base slice {BASE_KEY}: {len(rows):,} rows")
    return rows


def _iter_source_games(paths: dict[str, str]):
    csv.field_size_limit(1 << 27)
    for name, path in paths.items():
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for rec in csv.DictReader(f):
                text = rec.get("text") or ""
                if text.strip():
                    yield name, text


def _iter_candidate_rows(paths: dict[str, str]):
    """Yield (fen, moves, move, ply, comment, src) via the SAME gates as the
    base pipeline (mainline only, NAG gate, comment quality filter)."""
    n_games = n_bad = 0
    for src, text in _iter_source_games(paths):
        stream = io.StringIO(text)
        while True:
            try:
                game = chess.pgn.read_game(stream)
            except Exception:
                n_bad += 1
                break
            if game is None:
                break
            if game.headers.get("Variant", "Standard") not in ("Standard", "From Position"):
                continue
            n_games += 1
            if n_games % 2000 == 0:
                print(f"  ... {n_games:,} games parsed")
            board = game.board()
            ply = 0
            node = game
            while node.variations:
                node = node.variation(0)  # mainline only
                move = node.move
                if move not in board.legal_moves:
                    n_bad += 1
                    break
                comment = base.clean_comment(node.comment or "")
                if (
                    comment
                    and not (node.nags & base._BAD_NAGS)
                    and (base.MAX_PLY <= 0 or ply < base.MAX_PLY)
                    and base._comment_ok(comment)
                ):
                    yield (
                        board.fen(),
                        [m.uci() for m in board.move_stack],
                        move.uci(),
                        ply,
                        comment,
                        src,
                    )
                board.push(move)
                ply += 1
    print(f"parsed {n_games:,} games ({n_bad:,} skipped/corrupt)")


def build_candidates(paths: dict[str, str], base_fens: set[str]) -> int:
    """Phase 1: parse + filter + dedup (within source AND vs the base slice)."""
    if os.path.exists(CANDIDATES_PATH):
        n = _count_rows(CANDIDATES_PATH)
        print(f"[1/4] candidates already built: {n:,} rows in {CANDIDATES_PATH}")
        return n
    seen: set[str] = set()
    n = n_dup_base = 0
    tmp = CANDIDATES_PATH + ".tmp"
    with open(tmp, "w") as out:
        for fen, moves, move, ply, comment, src in _iter_candidate_rows(paths):
            if fen in seen:
                continue
            seen.add(fen)
            if fen in base_fens:
                n_dup_base += 1
                continue
            out.write(json.dumps({
                "fen": fen, "moves": moves, "move": move,
                "ply": ply, "comment": comment, "src": src,
            }) + "\n")
            n += 1
    os.replace(tmp, CANDIDATES_PATH)
    print(f"[1/4] candidates: {n:,} new unique-FEN rows -> {CANDIDATES_PATH} "
          f"({n_dup_base:,} dropped as already covered by {BASE_KEY})")
    return n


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
                    continue  # torn tail line from a mid-write reboot
    return done


def grade_candidates() -> list[dict]:
    """Phase 2: Stockfish-gate every new candidate (resume via graded log)."""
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
    print(f"[2/4] graded {graded:,} new candidates; kept {len(kept):,} at cp<={MAX_CP}")
    if not kept:
        raise SystemExit("New source kept 0 rows -- something is wrong.")
    return kept


def format_new_rows(kept: list[dict]) -> list[dict]:
    """Phase 3: render exact CoT-format rows (same schema as the base slice)."""
    out = []
    for row in kept:
        board = chess.Board(row["fen"])
        try:
            b2 = chess_core.board_from_uci_moves(row["moves"])
            if b2.fen() == row["fen"]:
                board = b2
        except ValueError:
            pass  # FEN-setup studies: history unavailable, prompt says (none)
        move = chess.Move.from_uci(row["move"])
        out.append({
            "prompt": chess_core.render_prompt(board, cot=True),
            "completion": chess_core.render_cot_completion(row["comment"], move),
            "best_move": row["move"],
            "fen": row["fen"],
            "ply": row["ply"],
        })
    return out


def main() -> None:
    base_rows = _pull_base()
    base_fens = {r["fen"] for r in base_rows}

    if os.path.exists(OUT_PATH):
        n_total = _count_rows(OUT_PATH)
        n_new = n_total - len(base_rows)
        print(f"v2 slice already built: {n_total:,} rows in {OUT_PATH}")
    else:
        paths = _download_sources()
        n_candidates = build_candidates(paths, base_fens)
        if n_candidates == 0:
            raise SystemExit("No new candidates survived filtering/dedup.")
        kept = grade_candidates()
        new_rows = format_new_rows(kept)
        n_new = len(new_rows)
        n_total = len(base_rows) + n_new
        tmp = OUT_PATH + ".tmp"
        with open(tmp, "w") as f:
            for r in base_rows + new_rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, OUT_PATH)
        print(f"[4/4] wrote {n_total:,} rows ({len(base_rows):,} base + "
              f"{n_new:,} new) -> {OUT_PATH}")

    params = {
        "base_key": BASE_KEY,
        "base_rows": len(base_rows),
        "new_source": SOURCE_NOTE,
        "new_rows": n_new,
        "max_cp_loss": MAX_CP,
        "depth": base.DEPTH,
        "seed": base.SEED,
        "format": "cot reason-then-move (human commentary)",
    }
    meta_path = OUT_PATH.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": n_total, "exhausted": True, "params": params})
    dataset_registry.push(OUT_KEY, OUT_PATH, meta_path,
                          rows=n_total, exhausted=True, params=params)
    print(f"registered dataset key: {OUT_KEY} ({n_total:,} rows)")

    if SUB_ROWS > 0:
        lines = [ln.strip() for ln in open(OUT_PATH) if ln.strip()]
        if len(lines) < SUB_ROWS:
            raise SystemExit(f"v2 slice has {len(lines):,} rows < {SUB_ROWS:,}.")
        idx = sorted(random.Random(0).sample(range(len(lines)), SUB_ROWS))
        tmp = SUB_PATH + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines[i] for i in idx) + "\n")
        os.replace(tmp, SUB_PATH)
        sub_meta = SUB_PATH.replace(".jsonl", ".meta.json")
        sub_params = {"source_key": OUT_KEY, "seed": 0,
                      "order": "source order preserved"}
        write_json_atomic(sub_meta, {"rows": SUB_ROWS, **sub_params})
        dataset_registry.push(SUB_KEY, SUB_PATH, sub_meta, rows=SUB_ROWS,
                              exhausted=False, params=sub_params)
        print(f"registered dataset key: {SUB_KEY} ({SUB_ROWS:,} rows)")


if __name__ == "__main__":
    main()
