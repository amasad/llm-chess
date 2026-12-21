"""Targeted before/after for the finishing guards (task #386).

The wide-bench arms answer "did strength change". This script answers "did the
*guards* change the moves we care about", on the exact positions the guarded
engine actually reached -- no new games, no Stockfish.

It replays archived per-game bench records (``<cache>.games.archive.jsonl``,
written by every finished wide bench since task #380) and, for the plies where
a finishing guard could have mattered, re-asks the picker with **every guard
off** -- same checkpoint, same prompt, same scoring path, so the only
difference is the guard:

* **mate delivery** -- plies where the side to move had a mate in one. The
  guarded run's played move is in the archive; the unguarded picker is asked
  what it would have played. Difference = the mate-delivery lift.
* **mate avoidance** -- a seeded sample of plies where at least one legal move
  allows the opponent mate in one *and* a safe alternative exists. Counts how
  often each picker walked in.

Usage (tinker checkpoints; costs one echo-scoring pass per replayed ply)::

    PYTHONPATH=chess-trainer python -m scripts.finishing_guard_replay \
        chess-trainer/artifacts/runs/<bench>.greedy.json.games.archive.jsonl

Env knobs: ``FG_REPLAY_SAMPLE`` (mate-avoidance sample size, default 60),
``FG_REPLAY_LIMIT`` (plies per chunk; the tool is resumable -- rerun until it
prints the summary), ``FG_REPLAY_OUT`` (per-ply JSONL),
``FG_REPLAY_SEED`` (default 386), ``FG_REPLAY_JSON`` (write the summary here).
"""

from __future__ import annotations

import json
import os
import random
import sys

import chess

from chess_trainer import checkpoints
from chess_trainer.bench_forensics import load_records
from chess_trainer.evaluate import (
    _move_allows_mate,
    _move_is_mate,
    constrained_terse_argmax,
    find_mate_in_one,
)

GUARDS_OFF = {
    "ENGINE_MATE_GUARD": "0",
    "ENGINE_DRAW_GUARD": "0",
    "ENGINE_HANG_GUARD": "0",
}


def _positions(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(mate-available plies, mate-avoidable plies) across every replayable
    game, each as ``{"moves": <history up to the ply>, "played": <uci>}``."""
    mate_plies: list[dict] = []
    avoid_plies: list[dict] = []
    for i, rec in enumerate(recs):
        moves = rec.get("moves")
        if not moves:
            continue
        model_is_white = rec.get("model_is_white")
        if model_is_white is None:
            model_is_white = i % 2 == 0
        colour = chess.WHITE if model_is_white else chess.BLACK
        board = chess.Board()
        for ply, uci in enumerate(moves):
            move = chess.Move.from_uci(uci)
            if board.turn == colour:
                if find_mate_in_one(board) is not None:
                    mate_plies.append({"moves": moves[:ply], "played": uci,
                                       "game": i + 1, "ply": ply})
                else:
                    risky = [m for m in board.legal_moves
                             if _move_allows_mate(board, m)]
                    if risky and len(risky) < board.legal_moves.count():
                        avoid_plies.append({"moves": moves[:ply], "played": uci,
                                            "game": i + 1, "ply": ply})
            board.push(move)
    return mate_plies, avoid_plies


def _board(history: list[str]) -> chess.Board:
    """A board carrying the full history (repetition/50-move claims need it)."""
    board = chess.Board()
    for uci in history:
        board.push_uci(uci)
    return board


def main() -> None:
    paths = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not paths:
        raise SystemExit(
            "usage: python -m scripts.finishing_guard_replay <...games.archive.jsonl>")

    recs: list[dict] = []
    ckpt = ""
    for path in paths:
        header, rows = load_records(path)
        ckpt = ckpt or header
        recs.extend(rows)
    if not ckpt:
        raise SystemExit("archives carry no checkpoint header")

    default_id = checkpoints.get_default_id()
    entry = checkpoints.get_checkpoint(default_id) or {}
    if entry.get("sampler_path") != ckpt:
        print(f"NOTE: archive checkpoint {ckpt} is not the registry default "
              f"({default_id}); replaying against the archive's checkpoint.")

    mate_plies, avoid_plies = _positions(recs)
    sample_n = int(os.environ.get("FG_REPLAY_SAMPLE", "60"))
    rng = random.Random(int(os.environ.get("FG_REPLAY_SEED", "386")))
    if len(avoid_plies) > sample_n:
        avoid_plies = rng.sample(avoid_plies, sample_n)
        avoid_plies.sort(key=lambda p: (p["game"], p["ply"]))

    print(f"games replayed        : {sum(1 for r in recs if r.get('moves'))}")
    print(f"mate-in-one plies     : {len(mate_plies)}")
    print(f"mate-avoidable plies  : {len(avoid_plies)} (sampled, seed "
          f"{os.environ.get('FG_REPLAY_SEED', '386')})")
    if not mate_plies and not avoid_plies:
        return

    # Chunked + resumable: every replayed ply is appended to a JSONL, and a
    # relaunch skips the plies already in it. Long-running background jobs get
    # reaped in this environment, so the tool has to survive being run as a
    # sequence of short foreground chunks (``FG_REPLAY_LIMIT`` plies each).
    todo = ([dict(p, kind="mate") for p in mate_plies]
            + [dict(p, kind="risky") for p in avoid_plies])
    out_path = os.environ.get(
        "FG_REPLAY_OUT",
        "chess-trainer/artifacts/runs/fg_replay_"
        + os.path.basename(paths[0]).split(".")[0] + ".jsonl")
    done: dict[tuple[int, int], dict] = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[(row["game"], row["ply"])] = row
    pending = [p for p in todo if (p["game"], p["ply"]) not in done]
    limit = int(os.environ.get("FG_REPLAY_LIMIT", "0")) or len(pending)
    chunk = pending[:limit]
    print(f"already replayed      : {len(done)}/{len(todo)}   "
          f"this chunk: {len(chunk)}   -> {out_path}")

    if chunk:
        _replay_chunk(chunk, ckpt, out_path)
        done = {}
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[(row["game"], row["ply"])] = row

    rows = [done[(p["game"], p["ply"])] for p in todo
            if (p["game"], p["ply"]) in done]
    remaining = len(todo) - len(rows)
    if remaining:
        print(f"\n{remaining} ply(s) still to replay -- rerun to continue.")
        return
    _summarize(rows, ckpt, sum(1 for r in recs if r.get("moves")))


def _replay_chunk(chunk: list[dict], ckpt: str, out_path: str) -> None:
    """Replay ``chunk`` through the unguarded picker, appending one JSON line
    per ply so an interrupted run never repeats work."""
    from chess_trainer.tinker_io import ResilientSamplingClient

    client = ResilientSamplingClient(model_path=ckpt)
    tokenizer = client.get_tokenizer()

    def unguarded(board: chess.Board) -> chess.Move:
        saved = {k: os.environ.get(k) for k in GUARDS_OFF}
        os.environ.update(GUARDS_OFF)
        try:
            return constrained_terse_argmax(client, board, tokenizer)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    with open(out_path, "a") as out:
        for i, pos in enumerate(chunk, 1):
            board = _board(pos["moves"])
            played = chess.Move.from_uci(pos["played"])
            raw = unguarded(board)
            test = _move_is_mate if pos["kind"] == "mate" else _move_allows_mate
            row = {
                "kind": pos["kind"],
                "game": pos["game"],
                "ply": pos["ply"],
                "guarded": played.uci(),
                "unguarded": raw.uci(),
                "guarded_hit": test(board, played),
                "unguarded_hit": test(board, raw),
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            mark = "#" if pos["kind"] == "mate" else "!!"
            print(f"  {pos['kind']:5s} {i:3d}/{len(chunk)} (game {pos['game']}, "
                  f"ply {pos['ply']}): guarded {row['guarded']}"
                  f"{' ' + mark if row['guarded_hit'] else ''}  "
                  f"unguarded {row['unguarded']}"
                  f"{' ' + mark if row['unguarded_hit'] else ''}", flush=True)


def _summarize(rows: list[dict], ckpt: str, games: int) -> None:
    """Print (and optionally write) the before/after tally once every ply of
    both phases has been replayed."""
    mate = [r for r in rows if r["kind"] == "mate"]
    risky = [r for r in rows if r["kind"] == "risky"]
    guarded_mates = sum(1 for r in mate if r["guarded_hit"])
    unguarded_mates = sum(1 for r in mate if r["unguarded_hit"])
    summary = {
        "checkpoint": ckpt,
        "games": games,
        "mate_plies": len(mate),
        "mate_played_guarded": guarded_mates,
        "mate_played_unguarded": unguarded_mates,
        "mate_rate_guarded": (round(guarded_mates / len(mate), 4)
                              if mate else None),
        "mate_rate_unguarded": (round(unguarded_mates / len(mate), 4)
                                if mate else None),
        "risky_plies": len(risky),
        "walked_into_mate_guarded": sum(1 for r in risky if r["guarded_hit"]),
        "walked_into_mate_unguarded": sum(1 for r in risky if r["unguarded_hit"]),
    }
    print("\n== finishing-guard replay ==")
    print(json.dumps(summary, indent=2))
    out = os.environ.get("FG_REPLAY_JSON")
    if out:
        with open(out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
